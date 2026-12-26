from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Type

import numpy as np

from tools.generate_research_site_data import save_data, stage_example, v2_v3_data, v4_v5_data, v6_data
from tools.cue_protocols import partial_mapping_cue
from tools.feature_metrics import aligned_cosine_similarity, expected_target_ranking
from spiking_multimodal_memory import DelayedSynapse, DentateGyrus, GraphEncoder, MultiModalMemory, SQLEncoder


RUN_ROOT = Path("outputs/eval_runs")
SITE_JSON = Path("research_site/data.json")
SITE_JS = Path("research_site/data.js")

# Only metrics with explicit, reviewable criteria receive PASS/FAIL labels.
SPEC_THRESHOLDS: Dict[str, Dict[str, Any]] = {
    "architecture_purity": {"allowed_pathways": ("dg", "ec_sql", "ec_graph", "ec_text", "ec_context")},
    "stdp_causality": {
        "minimum_real_minus_shuffled": 0.0,
        "minimum_absolute_real_vs_zero_delay": 1e-9,
        "required_modes": ("eligibility_traces", "arrival_time_pairwise"),
    },
}

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _iter_corpus(size: int, seed: int = 42, use_text: bool = True) -> Iterable[Any]:
    rng = np.random.RandomState(seed)
    relations = ("WORKS_AT", "FRIENDS_WITH", "MANAGES", "REPORTS_TO")
    names = ("Alice", "Bob", "Carol", "Dave", "Erin", "Frank", "Grace", "Hana")
    cities = ("NYC", "Seattle", "Austin", "Boston", "Denver")
    role_values = ("Engineer", "Analyst", "Manager", "Lead")
    department_values = ("AI", "Research", "Ops", "Cloud")
    for index in range(size):
        relation = str(rng.choice(relations))
        name = str(rng.choice(names))
        partner = str(rng.choice(names))
        src = int(rng.randint(0, 4))
        tgt_offset = int(rng.randint(1, 4))
        tgt = (src + tgt_offset) % 4
        sql_row = {
            "age": int(22 + ((index * 7) + rng.randint(0, 9)) % 45),
            "salary": int(rng.randint(45_000, 220_000)),
            "city": cities[(index + int(rng.randint(0, len(cities)))) % len(cities)],
            # Attributes are sampled independently so relation labels do not
            # deterministically reveal the structured fields.
            "role": str(rng.choice(role_values)),
            "dept": str(rng.choice(department_values)),
        }
        text = f"{name} {relation.lower().replace('_', ' ')} {partner}" if use_text else None
        yield type("EpisodeSpec", (), {"sql_row": sql_row, "graph_edge": (src, relation, tgt), "text": text, "episode_id": f"seed{seed}_ep_{index}"})()


def _tokenize(text: Optional[str]) -> List[str]:
    if not text:
        return []
    return re.findall(r"[A-Za-z0-9]+", text.lower())


def _field(value: Any, key: str, default: Any = None) -> Any:
    """Read a field from either an episode dataclass or a dataset record."""
    if isinstance(value, Mapping):
        if key == "sql_row" and key not in value:
            return value.get("structured", default)
        if key == "graph_edge" and key not in value:
            triples = value.get("graph_triples") or []
            return triples[0] if triples else default
        return value.get(key, default)
    return getattr(value, key, default)


def _episode_text(episode: Any) -> str:
    pieces: List[str] = []
    sql_row = _field(episode, "sql_row") or {}
    for key, value in sorted(sql_row.items()):
        pieces.append(f"{key} {value}")
    graph_edge = _field(episode, "graph_edge")
    if graph_edge is not None:
        src, rel, dst = graph_edge
        pieces.append(f"{src} {rel} {dst}")
    text = _field(episode, "text")
    if text:
        pieces.append(text)
    return " ".join(pieces)


def _feature_vector(episode: Any, vocab: Mapping[str, int]) -> np.ndarray:
    tokens = _tokenize(_episode_text(episode))
    vec = np.zeros(len(vocab), dtype=float)
    counts = Counter(tokens)
    for term, count in counts.items():
        idx = vocab.get(term)
        if idx is not None:
            vec[idx] = count
    graph_edge = _field(episode, "graph_edge")
    if graph_edge is not None:
        relation = str(graph_edge[1])
        if relation:
            relation_idx = vocab.get(relation.lower())
            if relation_idx is not None:
                vec[relation_idx] += 1.0
    return vec


def _partial_sql_row(sql_row: Mapping[str, Any], keep_fraction: float = 0.4) -> Dict[str, Any]:
    return partial_mapping_cue(sql_row, keep_fraction)


WEAK_REPRODUCTION_STATUSES = {
    "lexical_control",
    "local_method",
    "prototype_not_paper_reproduction",
    "algorithmic_reproduction_fixed_representation",
    "algorithmic_adaptation_fixed_representation",
    "algorithmic_reproduction_lexical_entity_extraction",
    "approximate_control",
    "partial_reproduction",
    "heuristic_control",
    "weak_control",
}

WEAK_APPROXIMATION_STATUSES = {
    "unigram_cosine_not_neural_dense_retrieval",
    "approximate_control",
    "partial_reproduction",
    "heuristic_control",
    "weak_control",
    "prototype",
    "local_proxy",
}


class BaselineAdapter:
    name = "baseline"
    baseline_metadata: Mapping[str, Any] = {
        "reproduction_status": "local_method",
        "approximation_status": "approximate_control",
        "reference": None,
        "protocol": "",
        "evidence_grade": "weak",
    }

    def __init__(self, seed: int = 0):
        self.seed = int(seed)

    def fit(self, episodes: Sequence[Any]) -> "BaselineAdapter":
        return self

    def prepare_candidates(self, episodes: Sequence[Any]) -> "BaselineAdapter":
        """Prepare candidate-side state once when a runner shares candidates."""
        return self

    def prepare_queries(self, queries: Sequence[Mapping[str, Any]]) -> "BaselineAdapter":
        """Prepare query-side state in batches when an adapter supports it."""
        return self

    def query_diagnostics(self) -> Mapping[str, Any]:
        """Return optional diagnostics produced by the most recent query."""
        return {}

    def score(self, query: Mapping[str, Any], candidate: Any, candidate_index: int) -> float:
        raise NotImplementedError

    def rank_with_scores(self, query: Mapping[str, Any], candidates: Sequence[Any]) -> List[Tuple[int, float]]:
        scored = [(idx, float(self.score(query, candidate, idx))) for idx, candidate in enumerate(candidates)]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored

    def rank(self, query: Mapping[str, Any], candidates: Sequence[Any]) -> List[int]:
        return [idx for idx, _ in self.rank_with_scores(query, candidates)]


class BM25Baseline(BaselineAdapter):
    name = "bm25"
    baseline_metadata = {
        "reproduction_status": "standard_baseline",
        "approximation_status": "paper_standard",
        "reference": "https://doi.org/10.1561/1500000019",
        "protocol": "Okapi BM25 over the shared candidate text; k1=1.5, b=0.75, Robertson-Sparck Jones IDF",
        "evidence_grade": "strong_standard_baseline",
    }

    def __init__(self, seed: int = 0, k1: float = 1.5, b: float = 0.75):
        super().__init__(seed)
        if float(k1) <= 0.0 or not 0.0 <= float(b) <= 1.0:
            raise ValueError("BM25 requires k1 > 0 and b in [0, 1]")
        self.k1 = float(k1)
        self.b = float(b)

    def fit(self, episodes: Sequence[Any]) -> "BM25Baseline":
        episode_rows = list(episodes)
        self.doc_terms = [Counter(_tokenize(_episode_text(ep))) for ep in episode_rows]
        # BM25 document length is the number of tokens, including repeats, not
        # the vocabulary size of the document.
        self.doc_lengths = [int(sum(doc.values())) for doc in self.doc_terms]
        self.avgdl = float(np.mean(self.doc_lengths)) if self.doc_lengths else 1.0
        N = len(self.doc_terms)
        document_frequency: Counter[str] = Counter()
        for doc in self.doc_terms:
            document_frequency.update(doc.keys())
        self.idf: Dict[str, float] = {}
        for term, df in document_frequency.items():
            self.idf[term] = float(np.log((N - df + 0.5) / (df + 0.5) + 1.0))
        self.episodes = []
        return self

    @staticmethod
    def _query_terms(query: Mapping[str, Any]) -> Counter[str]:
        query_terms = Counter(_tokenize(query.get("text_cue") or ""))
        query_terms.update(_tokenize(str(query.get("graph_cue") or "")))
        query_terms.update(_tokenize(str(query.get("sql_cue") or "")))
        return query_terms

    def score(self, query: Mapping[str, Any], candidate: Any, candidate_index: int) -> float:
        query_terms = self._query_terms(query)
        if not query_terms:
            return 0.0
        doc = self.doc_terms[candidate_index]
        doc_len = self.doc_lengths[candidate_index]
        score = 0.0
        for term, _ in query_terms.items():
            tf = doc.get(term, 0)
            if tf <= 0:
                continue
            idf = self.idf.get(term, 0.0)
            length_norm = 1.0 - self.b + self.b * doc_len / max(1.0, self.avgdl)
            score += idf * (tf * (self.k1 + 1.0) / (tf + self.k1 * length_norm))
        return score

    def rank_with_scores(self, query: Mapping[str, Any], candidates: Sequence[Any]) -> List[Tuple[int, float]]:
        terms = self._query_terms(query)
        if not terms:
            return [(index, 0.0) for index in range(len(candidates))]
        scores = np.zeros(len(candidates), dtype=float)
        for candidate_index, doc in enumerate(self.doc_terms[:len(candidates)]):
            document_length = self.doc_lengths[candidate_index]
            length_norm = 1.0 - self.b + self.b * document_length / max(1.0, self.avgdl)
            score = 0.0
            for term in terms:
                tf = doc.get(term, 0)
                if tf:
                    idf = self.idf.get(term, 0.0)
                    score += idf * (tf * (self.k1 + 1.0) / (tf + self.k1 * length_norm))
            scores[candidate_index] = score
        order = np.argsort(-scores, kind="stable")
        return [(int(index), float(scores[index])) for index in order]


class DenseVectorBaseline(BaselineAdapter):
    name = "dense_vector_rag"
    baseline_metadata = {
        "reproduction_status": "lexical_control",
        "approximation_status": "unigram_cosine_not_neural_dense_retrieval",
        "reference": None,
        "protocol": "exact cosine over unigram-count vectors; no learned dense encoder, ANN index, or RAG generation",
        "evidence_grade": "weak_control",
    }

    def fit(self, episodes: Sequence[Any]) -> "DenseVectorBaseline":
        self.episodes = list(episodes)
        self.vocab: Dict[str, int] = {}
        for ep in self.episodes:
            for term in _tokenize(_episode_text(ep)):
                if term not in self.vocab:
                    self.vocab[term] = len(self.vocab)
        self.vectors = np.vstack([_feature_vector(ep, self.vocab) for ep in self.episodes]) if self.episodes else np.zeros((0, 0))
        if self.vectors.size:
            norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
            self.normalized_vectors = self.vectors / np.maximum(norms, 1e-12)
        else:
            self.normalized_vectors = self.vectors
        return self

    def score(self, query: Mapping[str, Any], candidate: Any, candidate_index: int) -> float:
        if self.vectors.size == 0:
            return 0.0
        query_episode = type("Episode", (), {
            "sql_row": query.get("sql_cue") or {},
            "graph_edge": query.get("graph_cue"),
            "text": query.get("text_cue") or "",
        })()
        query_vector = _feature_vector(query_episode, self.vocab)
        norm_q = np.linalg.norm(query_vector)
        norm_c = np.linalg.norm(self.vectors[candidate_index])
        if norm_q <= 0.0 or norm_c <= 0.0:
            return 0.0
        return float(np.dot(query_vector, self.vectors[candidate_index]) / (norm_q * norm_c))

    def rank_with_scores(self, query: Mapping[str, Any], candidates: Sequence[Any]) -> List[Tuple[int, float]]:
        if not candidates or self.normalized_vectors.size == 0:
            return [(index, 0.0) for index in range(len(candidates))]
        query_episode = type("Episode", (), {
            "sql_row": query.get("sql_cue") or {},
            "graph_edge": query.get("graph_cue"),
            "text": query.get("text_cue") or "",
        })()
        query_vector = _feature_vector(query_episode, self.vocab)
        norm = float(np.linalg.norm(query_vector))
        if norm <= 1e-12:
            return [(index, 0.0) for index in range(len(candidates))]
        scores = self.normalized_vectors[:len(candidates)] @ (query_vector / norm)
        order = np.argsort(-scores, kind="stable")
        return [(int(index), float(scores[index])) for index in order]


class SemanticVectorBaseline(BaselineAdapter):
    """Frozen MiniLM sentence embeddings with exact cosine ranking.

    Transformers and PyTorch are loaded lazily so lexical and synthetic runs do
    not acquire a heavyweight dependency or download a model. The model revision
    is pinned to keep public benchmark reruns reproducible.
    """

    name = "semantic_vector_rag"
    baseline_metadata = {
        "reproduction_status": "public_backbone_retrieval",
        "approximation_status": "backbone_match",
        "reference": "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2",
        "protocol": "exact cosine retrieval over frozen MiniLM sentence embeddings with pinned revision",
        "evidence_grade": "review_usable_public_backbone",
    }
    model_id = "sentence-transformers/all-MiniLM-L6-v2"
    model_revision = "c21050a7ef692090620a6d037dd736908f9c7cf6"
    _model_cache: Dict[Tuple[str, str], Tuple[Any, Any, Any, str]] = {}
    _embedding_cache: Dict[str, np.ndarray] = {}

    @classmethod
    def _load_model(cls):
        key = (cls.model_id, cls.model_revision)
        if key in cls._model_cache:
            return cls._model_cache[key]
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as error:
            raise RuntimeError(
                "semantic_vector_rag requires PyTorch and Transformers; install them with "
                "`pip install torch transformers`."
            ) from error
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tokenizer = AutoTokenizer.from_pretrained(cls.model_id, revision=cls.model_revision)
        model = AutoModel.from_pretrained(cls.model_id, revision=cls.model_revision)
        model.to(device)
        model.eval()
        cls._model_cache[key] = (torch, tokenizer, model, device)
        return cls._model_cache[key]

    @classmethod
    def _embed_texts(cls, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        torch, tokenizer, model, device = cls._load_model()
        if not texts:
            return np.zeros((0, int(model.config.hidden_size)), dtype=np.float32)
        batches: List[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                encoded = tokenizer(
                    list(texts[start:start + batch_size]),
                    padding=True,
                    truncation=True,
                    max_length=256,
                    return_tensors="pt",
                )
                encoded = {key: value.to(device) for key, value in encoded.items()}
                hidden = model(**encoded).last_hidden_state
                mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
                batches.append(pooled.cpu().numpy().astype(np.float32, copy=False))
        return np.concatenate(batches, axis=0)

    def fit(self, episodes: Sequence[Any]) -> "SemanticVectorBaseline":
        episode_rows = list(episodes)
        self.prepare_candidates(episode_rows)
        texts = [_episode_text(episode) for episode in episode_rows]
        if texts:
            self.vectors = np.vstack([self._embedding_cache[text] for text in texts])
        else:
            self.vectors = np.zeros((0, 0), dtype=np.float32)
        self.episodes = []
        return self

    def prepare_candidates(self, episodes: Sequence[Any]) -> "SemanticVectorBaseline":
        texts = [_episode_text(episode) for episode in episodes]
        missing = list(dict.fromkeys(text for text in texts if text not in self._embedding_cache))
        if missing:
            embeddings = self._embed_texts(missing)
            self._embedding_cache.update({text: embeddings[index] for index, text in enumerate(missing)})
        return self

    def prepare_queries(self, queries: Sequence[Mapping[str, Any]]) -> "SemanticVectorBaseline":
        texts = list(dict.fromkeys(self._query_text(_query_payload(query)) for query in queries))
        missing = [text for text in texts if text not in self._embedding_cache]
        if missing:
            embeddings = self._embed_texts(missing, batch_size=64)
            self._embedding_cache.update({text: embeddings[index] for index, text in enumerate(missing)})
        return self

    @staticmethod
    def _query_text(query: Mapping[str, Any]) -> str:
        pieces = [str(query.get("text_cue") or "")]
        structured = query.get("sql_cue") or {}
        if structured:
            pieces.append(" ".join(f"{key} {value}" for key, value in sorted(structured.items())))
        graph = query.get("graph_cue")
        if graph:
            pieces.append(" ".join(str(value) for value in graph))
        return " ".join(piece for piece in pieces if piece)

    def rank_with_scores(self, query: Mapping[str, Any], candidates: Sequence[Any]) -> List[Tuple[int, float]]:
        if not candidates:
            return []
        query_text = self._query_text(query)
        if query_text not in self._embedding_cache:
            self._embedding_cache[query_text] = self._embed_texts([query_text])[0]
        query_vector = self._embedding_cache[query_text]
        scores = self.vectors[:len(candidates)] @ query_vector
        order = np.argsort(-scores, kind="stable")
        return [(int(index), float(scores[index])) for index in order]


class GraphRAGBaseline(BaselineAdapter):
    name = "graph_rag"
    baseline_metadata = {
        "reproduction_status": "prototype_not_paper_reproduction",
        "approximation_status": "approximate_control",
        "reference": "https://arxiv.org/abs/2404.16130",
        "protocol": "token overlap plus relation/entity bonuses; does not reproduce GraphRAG community reports or map-reduce generation",
        "evidence_grade": "weak_control",
    }

    def fit(self, episodes: Sequence[Any]) -> "GraphRAGBaseline":
        self.episodes = list(episodes)
        self.graph_features = []
        for episode in self.episodes:
            src, rel, dst = _field(episode, "graph_edge", (0, "WORKS_AT", 0))
            fields = {"src": str(src), "dst": str(dst), "rel": str(rel)}
            fields.update({f"sql_{k}": str(v) for k, v in (_field(episode, "sql_row") or {}).items()})
            text = _field(episode, "text")
            if text:
                fields["text"] = text
            self.graph_features.append(fields)
        return self

    def score(self, query: Mapping[str, Any], candidate: Any, candidate_index: int) -> float:
        candidate_map = self.graph_features[candidate_index]
        query_graph = query.get("graph_cue")
        query_graph = query_graph or ()
        query_rel = str(query_graph[1]) if len(query_graph) > 1 else ""
        query_src = str(query_graph[0]) if len(query_graph) > 0 else ""
        query_dst = str(query_graph[2]) if len(query_graph) > 2 else ""
        query_tokens = set(_tokenize((query.get("text_cue") or "") + " " + str(query.get("sql_cue") or "")))
        candidate_tokens = set(_tokenize((candidate_map.get("text") or "") + " " + " ".join(str(v) for v in candidate_map.values())))
        overlap = len(query_tokens & candidate_tokens) / max(1, len(query_tokens | candidate_tokens))
        relation_bonus = 1.0 if query_rel and query_rel == candidate_map.get("rel") else 0.0
        src_bonus = 1.0 if query_src and query_src == candidate_map.get("src") else 0.0
        dst_bonus = 1.0 if query_dst and query_dst == candidate_map.get("dst") else 0.0
        return float(0.6 * overlap + 0.2 * relation_bonus + 0.1 * src_bonus + 0.1 * dst_bonus)


class HippoRAGPPRBaseline(BaselineAdapter):
    """Passage retrieval with an entity graph and personalized PageRank.

    Candidate text and any supplied triples build the graph; query entities
    seed PageRank and passage nodes are ranked by stationary probability. The
    published method uses LLM OpenIE. This lightweight adapter replaces that
    extraction step with capitalized-entity and token extraction, so its
    algorithmic retrieval core is reproducible while extraction fidelity is
    explicitly limited.
    """

    name = "hipporag_ppr"
    damping = 0.85
    max_iterations = 30
    baseline_metadata = {
        "reproduction_status": "algorithmic_reproduction_lexical_entity_extraction",
        "approximation_status": "partial_reproduction",
        "reference": "https://arxiv.org/abs/2405.14831",
        "protocol": "entity–passage graph, relation/co-occurrence links, personalized PageRank (damping=0.85, 30 iterations); lexical entity extraction substitutes for paper LLM OpenIE",
        "evidence_grade": "partial_replication",
    }
    _stopwords = {
        "about", "after", "again", "also", "because", "before", "being", "between",
        "could", "does", "doing", "from", "have", "into", "just", "more", "most",
        "other", "over", "same", "some", "such", "than", "that", "their", "them",
        "then", "there", "these", "they", "this", "those", "through", "under", "very",
        "what", "when", "where", "which", "while", "with", "would", "your",
    }

    @classmethod
    def _entities(cls, text: str) -> List[str]:
        proper = [value.lower() for value in re.findall(r"\b[A-Z][A-Za-z0-9_-]{2,}\b", text)]
        if proper:
            return list(dict.fromkeys(proper))
        terms = [
            token for token in _tokenize(text)
            if len(token) >= 4 and token not in cls._stopwords
        ]
        return list(dict.fromkeys(terms))

    def fit(self, episodes: Sequence[Any]) -> "HippoRAGPPRBaseline":
        self.episodes = list(episodes)
        self._node_index: Dict[Tuple[str, Any], int] = {}
        self._edges: Dict[int, Dict[int, float]] = {}
        self._candidate_nodes: List[int] = []

        def node_id(key: Tuple[str, Any]) -> int:
            if key not in self._node_index:
                index = len(self._node_index)
                self._node_index[key] = index
                self._edges[index] = {}
            return self._node_index[key]

        def connect(left: int, right: int, weight: float = 1.0) -> None:
            if left == right:
                return
            self._edges[left][right] = self._edges[left].get(right, 0.0) + weight
            self._edges[right][left] = self._edges[right].get(left, 0.0) + weight

        for index, episode in enumerate(self.episodes):
            passage = node_id(("passage", index))
            self._candidate_nodes.append(passage)
            entities = self._entities(_episode_text(episode))
            graph_edge = _field(episode, "graph_edge")
            if graph_edge:
                src, relation, dst = graph_edge
                entities.extend([str(src).lower(), str(dst).lower()])
                source_node = node_id(("entity", str(src).lower()))
                target_node = node_id(("entity", str(dst).lower()))
                connect(source_node, target_node, 1.0)
                relation_node = node_id(("entity", f"relation:{str(relation).lower()}"))
                connect(source_node, relation_node, 0.5)
                connect(relation_node, target_node, 0.5)
            entity_nodes = []
            for entity in dict.fromkeys(entities):
                entity_node = node_id(("entity", entity))
                entity_nodes.append(entity_node)
                connect(passage, entity_node, 1.0)
            # Preserve local within-passage co-occurrence links without making
            # a dense clique for long conversation histories.
            for left, right in zip(entity_nodes, entity_nodes[1:]):
                connect(left, right, 0.1)

        self._dangling = [not neighbors for neighbors in self._edges.values()]
        return self

    def rank_with_scores(self, query: Mapping[str, Any], candidates: Sequence[Any]) -> List[Tuple[int, float]]:
        if not candidates:
            return []
        query_text = " ".join([
            str(query.get("text_cue") or ""),
            str(query.get("sql_cue") or ""),
            str(query.get("graph_cue") or ""),
        ])
        query_entities = self._entities(query_text)
        graph_cue = query.get("graph_cue")
        if graph_cue and len(graph_cue) >= 3:
            query_entities.extend([
                str(graph_cue[0]).lower(),
                str(graph_cue[2]).lower(),
                f"relation:{str(graph_cue[1]).lower()}",
            ])
        query_entities = list(dict.fromkeys(query_entities))
        seeds = [self._node_index[("entity", entity)] for entity in query_entities if ("entity", entity) in self._node_index]
        if not seeds:
            # Empty extraction falls back to a uniform passage prior instead of
            # inventing a positive entity match.
            seeds = list(self._candidate_nodes)
        teleport = np.zeros(len(self._node_index), dtype=float)
        teleport[seeds] = 1.0 / len(seeds)
        rank = teleport.copy()
        for _ in range(self.max_iterations):
            updated = (1.0 - self.damping) * teleport
            dangling_mass = float(sum(rank[index] for index, is_dangling in enumerate(self._dangling) if is_dangling))
            updated += self.damping * dangling_mass * teleport
            for source, neighbors in self._edges.items():
                if not neighbors or rank[source] == 0.0:
                    continue
                total_weight = float(sum(neighbors.values()))
                if total_weight <= 0.0:
                    continue
                contribution = self.damping * rank[source] / total_weight
                for target, weight in neighbors.items():
                    updated[target] += contribution * weight
            if float(np.linalg.norm(updated - rank, ord=1)) < 1e-8:
                rank = updated
                break
            rank = updated
        scores = [float(rank[node]) if node < rank.size else 0.0 for node in self._candidate_nodes[:len(candidates)]]
        scored = [(index, scores[index] if index < len(scores) else 0.0) for index in range(len(candidates))]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored

    def score(self, query: Mapping[str, Any], candidate: Any, candidate_index: int) -> float:
        ranking = self.rank_with_scores(query, self.episodes)
        score_by_index = dict(ranking)
        return float(score_by_index.get(candidate_index, 0.0))


class ModernHopfieldBaseline(BaselineAdapter):
    """One-step modern Hopfield retrieval with fixed sparse feature patterns.

    The candidate weights are the normalized stored patterns and the query
    update uses beta-scaled softmax attention, matching the modern Hopfield
    update/attention rule. This is a retrieval-algorithm reproduction on the
    benchmark's fixed text/SQL representation; it does not train an encoder.
    """
    name = "modern_hopfield"
    beta = 8.0
    baseline_metadata = {
        "reproduction_status": "algorithmic_reproduction_fixed_representation",
        "approximation_status": "partial_reproduction",
        "reference": "https://openreview.net/forum?id=tL89RnzIiCD",
        "protocol": "one-step modern Hopfield update; L2-normalized TF feature patterns; beta=8.0 fixed before evaluation",
        "evidence_grade": "partial_replication",
    }

    def fit(self, episodes: Sequence[Any]) -> "ModernHopfieldBaseline":
        self.episodes = list(episodes)
        self.vocab: Dict[str, int] = {}
        for ep in self.episodes:
            for term in _tokenize(_episode_text(ep)):
                if term not in self.vocab:
                    self.vocab[term] = len(self.vocab)
        self.vectors = np.vstack([_feature_vector(ep, self.vocab) for ep in self.episodes]) if self.episodes else np.zeros((0, 0))
        if self.vectors.size:
            norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
            self.vectors = self.vectors / np.maximum(norms, 1e-12)
        return self

    def score(self, query: Mapping[str, Any], candidate: Any, candidate_index: int) -> float:
        if self.vectors.size == 0:
            return 0.0
        query_episode = type("Episode", (), {
            "sql_row": query.get("sql_cue") or {},
            "graph_edge": query.get("graph_cue"),
            "text": query.get("text_cue") or "",
        })()
        q = _feature_vector(query_episode, self.vocab)
        query_norm = float(np.linalg.norm(q))
        if self.vectors.size == 0 or query_norm <= 1e-12:
            return 0.0
        logits = self.beta * (self.vectors @ (q / query_norm))
        exps = np.exp(logits - np.max(logits))
        weights = exps / (np.sum(exps) + 1e-12)
        return float(weights[candidate_index])

    def rank_with_scores(self, query: Mapping[str, Any], candidates: Sequence[Any]) -> List[Tuple[int, float]]:
        if self.vectors.size == 0:
            return [(idx, 0.0) for idx in range(len(candidates))]
        query_episode = type("Episode", (), {
            "sql_row": query.get("sql_cue") or {},
            "graph_edge": query.get("graph_cue"),
            "text": query.get("text_cue") or "",
        })()
        query_vector = _feature_vector(query_episode, self.vocab)
        query_norm = float(np.linalg.norm(query_vector))
        if query_norm <= 1e-12:
            return [(idx, 0.0) for idx in range(len(candidates))]
        query_vector = query_vector / query_norm
        logits = self.beta * (self.vectors @ query_vector)
        if logits.size == 0:
            return [(idx, 0.0) for idx in range(len(candidates))]
        weights = np.exp(logits - np.max(logits))
        weights /= np.sum(weights) + 1e-12
        return sorted(((idx, float(weights[idx])) for idx in range(len(candidates))), key=lambda item: (-item[1], item[0]))


class NeuralAssociativeMemoryBaseline(BaselineAdapter):
    """Higher-order dense associative memory using a cubic pattern kernel."""
    name = "neural_associative_memory"
    power = 3
    baseline_metadata = {
        "reproduction_status": "algorithmic_reproduction_fixed_representation",
        "approximation_status": "partial_reproduction",
        "reference": "https://arxiv.org/abs/1606.01164",
        "protocol": "dense associative memory with p=3 polynomial similarity energy over L2-normalized TF feature patterns",
        "evidence_grade": "partial_replication",
    }

    def fit(self, episodes: Sequence[Any]) -> "NeuralAssociativeMemoryBaseline":
        self.episodes = list(episodes)
        self.vocab: Dict[str, int] = {}
        for ep in self.episodes:
            for term in _tokenize(_episode_text(ep)):
                if term not in self.vocab:
                    self.vocab[term] = len(self.vocab)
        self.vectors = np.vstack([_feature_vector(ep, self.vocab) for ep in self.episodes]) if self.episodes else np.zeros((0, 0))
        if self.vectors.size:
            norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
            self.vectors = self.vectors / np.maximum(norms, 1e-12)
        return self

    def score(self, query: Mapping[str, Any], candidate: Any, candidate_index: int) -> float:
        if self.vectors.size == 0:
            return 0.0
        query_episode = type("Episode", (), {
            "sql_row": query.get("sql_cue") or {},
            "graph_edge": query.get("graph_cue"),
            "text": query.get("text_cue") or "",
        })()
        q = _feature_vector(query_episode, self.vocab)
        q_norm = float(np.linalg.norm(q))
        if q_norm <= 1e-12:
            return 0.0
        similarity = float(np.dot(self.vectors[candidate_index], q / q_norm))
        return float(max(0.0, similarity) ** self.power)

    def rank_with_scores(self, query: Mapping[str, Any], candidates: Sequence[Any]) -> List[Tuple[int, float]]:
        if not candidates or self.vectors.size == 0:
            return [(index, 0.0) for index in range(len(candidates))]
        query_episode = type("Episode", (), {
            "sql_row": query.get("sql_cue") or {},
            "graph_edge": query.get("graph_cue"),
            "text": query.get("text_cue") or "",
        })()
        query_vector = _feature_vector(query_episode, self.vocab)
        norm = float(np.linalg.norm(query_vector))
        if norm <= 1e-12:
            return [(index, 0.0) for index in range(len(candidates))]
        similarity = self.vectors[:len(candidates)] @ (query_vector / norm)
        scores = np.maximum(0.0, similarity) ** self.power
        order = np.argsort(-scores, kind="stable")
        return [(int(index), float(scores[index])) for index in order]


def _hashed_binary_pattern(episode: Any, dimension: int) -> np.ndarray:
    """Stable binary feature hashing for lightweight associative baselines."""
    vector = np.zeros(int(dimension), dtype=np.uint8)
    for token in set(_tokenize(_episode_text(episode))):
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        index = int.from_bytes(digest[:4], "little") % int(dimension)
        vector[index] = 1
    return vector


def _query_episode(query: Mapping[str, Any]) -> Any:
    return type("Episode", (), {
        "sql_row": query.get("sql_cue") or {},
        "graph_edge": query.get("graph_cue"),
        "text": query.get("text_cue") or "",
    })()


class WillshawAssociativeBaseline(BaselineAdapter):
    """Binary sparse associative map from cue features to episode IDs."""
    name = "willshaw_associative"
    baseline_metadata = {
        "reproduction_status": "algorithmic_adaptation_fixed_representation",
        "approximation_status": "partial_reproduction",
        "reference": "https://doi.org/10.1038/222960a0",
        "protocol": "binary feature-hashed Willshaw matrix; feature bits address one-hot episode outputs; threshold-free vote ranking",
        "evidence_grade": "partial_algorithmic_control",
    }

    def __init__(self, seed: int = 0, feature_dim: int = 1024):
        super().__init__(seed)
        self.feature_dim = max(64, int(feature_dim))

    def fit(self, episodes: Sequence[Any]) -> "WillshawAssociativeBaseline":
        self.episodes = list(episodes)
        self.patterns = np.vstack([
            _hashed_binary_pattern(episode, self.feature_dim) for episode in self.episodes
        ]) if self.episodes else np.zeros((0, self.feature_dim), dtype=np.uint8)
        # The binary matrix records whether a cue feature has ever co-occurred
        # with a candidate label, as in a Willshaw-style associative map.
        self.association = np.zeros((self.feature_dim, len(self.episodes)), dtype=np.uint8)
        for candidate_index, pattern in enumerate(self.patterns):
            self.association[:, candidate_index] = pattern
        return self

    def rank_with_scores(self, query: Mapping[str, Any], candidates: Sequence[Any]) -> List[Tuple[int, float]]:
        query_pattern = _hashed_binary_pattern(_query_episode(query), self.feature_dim)
        scores = query_pattern.astype(float) @ self.association[:, :len(candidates)].astype(float)
        order = np.argsort(-scores, kind="stable")
        return [(int(index), float(scores[index])) for index in order]

    def score(self, query: Mapping[str, Any], candidate: Any, candidate_index: int) -> float:
        ranking = dict(self.rank_with_scores(query, self.episodes))
        return float(ranking.get(candidate_index, 0.0))


class StorkeyHopfieldBaseline(BaselineAdapter):
    """Storkey-style binary Hopfield network over stable hashed features."""
    name = "storkey_hopfield"
    baseline_metadata = {
        "reproduction_status": "algorithmic_adaptation_fixed_representation",
        "approximation_status": "partial_reproduction",
        "reference": "https://doi.org/10.1049/el:19971233",
        "protocol": "bipolar hashed candidate patterns; symmetric Storkey local-field updates; three synchronous retrieval steps; no learned encoder",
        "evidence_grade": "partial_algorithmic_control",
    }

    def __init__(self, seed: int = 0, feature_dim: int = 256, retrieval_steps: int = 3):
        super().__init__(seed)
        self.feature_dim = max(64, int(feature_dim))
        self.retrieval_steps = max(1, int(retrieval_steps))

    def fit(self, episodes: Sequence[Any]) -> "StorkeyHopfieldBaseline":
        self.episodes = list(episodes)
        binary = np.vstack([
            _hashed_binary_pattern(episode, self.feature_dim) for episode in self.episodes
        ]) if self.episodes else np.zeros((0, self.feature_dim), dtype=np.uint8)
        self.patterns = np.where(binary > 0, 1.0, -1.0)
        self.weights = np.zeros((self.feature_dim, self.feature_dim), dtype=float)
        dimension = float(self.feature_dim)
        for pattern in self.patterns:
            local_field = self.weights @ pattern
            row_field = local_field[:, None] - self.weights * pattern[None, :]
            column_field = local_field[None, :] - self.weights * pattern[:, None]
            delta = (
                np.outer(pattern, pattern)
                - pattern[:, None] * column_field
                - row_field * pattern[None, :]
            ) / dimension
            self.weights += delta
            self.weights = 0.5 * (self.weights + self.weights.T)
            np.fill_diagonal(self.weights, 0.0)
        return self

    def rank_with_scores(self, query: Mapping[str, Any], candidates: Sequence[Any]) -> List[Tuple[int, float]]:
        if not self.patterns.size:
            return [(index, 0.0) for index in range(len(candidates))]
        query_binary = _hashed_binary_pattern(_query_episode(query), self.feature_dim)
        state = np.where(query_binary > 0, 1.0, 0.0)
        if not np.any(state):
            return [(index, 0.0) for index in range(len(candidates))]
        for _ in range(self.retrieval_steps):
            field = self.weights @ state + state
            state = np.where(field >= 0.0, 1.0, -1.0)
        scores = self.patterns[:len(candidates)] @ state / float(self.feature_dim)
        order = np.argsort(-scores, kind="stable")
        return [(int(index), float(scores[index])) for index in order]

    def score(self, query: Mapping[str, Any], candidate: Any, candidate_index: int) -> float:
        ranking = dict(self.rank_with_scores(query, self.episodes))
        return float(ranking.get(candidate_index, 0.0))


class SparseDistributedMemoryBaseline(BaselineAdapter):
    """Kanerva-style hard-location memory with noisy distributed read/write."""
    name = "sparse_distributed_memory"
    baseline_metadata = {
        "reproduction_status": "algorithmic_adaptation_fixed_representation",
        "approximation_status": "partial_reproduction",
        "reference": "https://ntrs.nasa.gov/citations/19890017031",
        "protocol": "seeded random binary hard locations; nearest-address writes and weighted neighborhood reads into episode votes",
        "evidence_grade": "partial_algorithmic_control",
    }

    def __init__(self, seed: int = 0, feature_dim: int = 512,
                 location_count: int = 1024, active_locations: int = 32):
        super().__init__(seed)
        self.feature_dim = max(64, int(feature_dim))
        self.location_count = max(64, int(location_count))
        self.active_locations = max(1, int(active_locations))

    def fit(self, episodes: Sequence[Any]) -> "SparseDistributedMemoryBaseline":
        self.episodes = list(episodes)
        self.patterns = np.vstack([
            _hashed_binary_pattern(episode, self.feature_dim) for episode in self.episodes
        ]) if self.episodes else np.zeros((0, self.feature_dim), dtype=np.uint8)
        rng = np.random.RandomState(self.seed + 4409)
        self.locations = rng.randint(0, 2, size=(self.location_count, self.feature_dim), dtype=np.uint8)
        self.hard_memory = np.zeros((self.location_count, len(self.episodes)), dtype=np.float32)
        for candidate_index, pattern in enumerate(self.patterns):
            distances = np.count_nonzero(self.locations != pattern[None, :], axis=1)
            selected = np.argsort(distances, kind="stable")[:self.active_locations]
            self.hard_memory[selected, candidate_index] += 1.0
        return self

    def rank_with_scores(self, query: Mapping[str, Any], candidates: Sequence[Any]) -> List[Tuple[int, float]]:
        if not candidates or self.hard_memory.size == 0:
            return [(index, 0.0) for index in range(len(candidates))]
        query_pattern = _hashed_binary_pattern(_query_episode(query), self.feature_dim)
        if not np.any(query_pattern):
            return [(index, 0.0) for index in range(len(candidates))]
        distances = np.count_nonzero(self.locations != query_pattern[None, :], axis=1)
        selected = np.argsort(distances, kind="stable")[:self.active_locations]
        weights = 1.0 / (1.0 + distances[selected].astype(float))
        scores = weights @ self.hard_memory[selected, :len(candidates)]
        order = np.argsort(-scores, kind="stable")
        return [(int(index), float(scores[index])) for index in order]

    def score(self, query: Mapping[str, Any], candidate: Any, candidate_index: int) -> float:
        ranking = dict(self.rank_with_scores(query, self.episodes))
        return float(ranking.get(candidate_index, 0.0))


class FlyHashBaseline(BaselineAdapter):
    """Sparse random-projection winner-take-all associative hash."""
    name = "flyhash_associative"
    baseline_metadata = {
        "reproduction_status": "algorithmic_adaptation_fixed_representation",
        "approximation_status": "partial_reproduction",
        "reference": "https://arxiv.org/abs/2001.04907",
        "protocol": "seeded sparse random projection followed by fixed winner-take-all hashing; candidate codes ranked by binary overlap",
        "evidence_grade": "partial_algorithmic_control",
    }

    def __init__(self, seed: int = 0, feature_dim: int = 1024,
                 hash_dim: int = 512, winners: int = 24, fan_in: int = 64):
        super().__init__(seed)
        self.feature_dim = max(64, int(feature_dim))
        self.hash_dim = max(32, int(hash_dim))
        self.winners = min(self.hash_dim, max(1, int(winners)))
        self.fan_in = min(self.feature_dim, max(1, int(fan_in)))

    def fit(self, episodes: Sequence[Any]) -> "FlyHashBaseline":
        self.episodes = list(episodes)
        rng = np.random.RandomState(self.seed + 887)
        self.projection = np.zeros((self.hash_dim, self.feature_dim), dtype=np.float32)
        for row in range(self.hash_dim):
            indices = rng.choice(self.feature_dim, size=self.fan_in, replace=False)
            signs = rng.choice((-1.0, 1.0), size=self.fan_in)
            self.projection[row, indices] = signs / np.sqrt(float(self.fan_in))
        self.codes = np.vstack([
            self._code(_hashed_binary_pattern(episode, self.feature_dim))
            for episode in self.episodes
        ]) if self.episodes else np.zeros((0, self.hash_dim), dtype=np.uint8)
        return self

    def _code(self, vector: np.ndarray) -> np.ndarray:
        if not np.any(vector):
            return np.zeros(self.hash_dim, dtype=np.uint8)
        scores = self.projection @ np.asarray(vector, dtype=float)
        code = np.zeros(self.hash_dim, dtype=np.uint8)
        code[np.argsort(scores, kind="stable")[-self.winners:]] = 1
        return code

    def rank_with_scores(self, query: Mapping[str, Any], candidates: Sequence[Any]) -> List[Tuple[int, float]]:
        if not candidates or self.codes.size == 0:
            return [(index, 0.0) for index in range(len(candidates))]
        query_code = self._code(_hashed_binary_pattern(_query_episode(query), self.feature_dim))
        if not np.any(query_code):
            return [(index, 0.0) for index in range(len(candidates))]
        common = self.codes[:len(candidates)] @ query_code
        denominator = np.maximum(1, np.sum(self.codes[:len(candidates)], axis=1) + np.sum(query_code) - common)
        scores = common / denominator
        order = np.argsort(-scores, kind="stable")
        return [(int(index), float(scores[index])) for index in order]

    def score(self, query: Mapping[str, Any], candidate: Any, candidate_index: int) -> float:
        ranking = dict(self.rank_with_scores(query, self.episodes))
        return float(ranking.get(candidate_index, 0.0))


class KanervaMachineBaseline(SparseDistributedMemoryBaseline):
    """Fixed-feature Kanerva-style distributed address/value memory control."""
    name = "kanerva_machine_fixed_feature"
    baseline_metadata = {
        "reproduction_status": "algorithmic_adaptation_fixed_representation",
        "approximation_status": "partial_reproduction",
        "reference": "https://arxiv.org/abs/1804.01756",
        "protocol": "seeded binary hard locations with distributed address writes and distance-weighted episode votes; fixed hashed features, not a learned Kanerva Machine encoder",
        "evidence_grade": "partial_algorithmic_control",
    }

    def __init__(self, seed: int = 0, feature_dim: int = 512,
                 location_count: int = 2048, active_locations: int = 48):
        super().__init__(seed, feature_dim, location_count, active_locations)


class SNNBaseline(BaselineAdapter):
    name = "snn_memory"
    baseline_metadata = {
        "reproduction_status": "prototype_not_paper_reproduction",
        "approximation_status": "approximate_control",
        "reference": "https://arxiv.org/abs/2207.05561",
        "protocol": "binary feature overlap control; does not reproduce the paper's graph populations, spike sequence, or STDP/R-STDP learning",
        "evidence_grade": "weak_control",
    }

    def fit(self, episodes: Sequence[Any]) -> "SNNBaseline":
        self.episodes = list(episodes)
        self.vocab: Dict[str, int] = {}
        for ep in self.episodes:
            for term in _tokenize(_episode_text(ep)):
                if term not in self.vocab:
                    self.vocab[term] = len(self.vocab)
        self.sigma = np.vstack([_feature_vector(ep, self.vocab) for ep in self.episodes]) if self.episodes else np.zeros((0, 0))
        self.spikes = np.where(self.sigma > 0, 1.0, 0.0)
        return self

    def score(self, query: Mapping[str, Any], candidate: Any, candidate_index: int) -> float:
        if self.spikes.size == 0:
            return 0.0
        query_episode = type("Episode", (), {
            "sql_row": query.get("sql_cue") or {},
            "graph_edge": query.get("graph_cue"),
            "text": query.get("text_cue") or "",
        })()
        q = _feature_vector(query_episode, self.vocab)
        q_spike = (q > 0).astype(float)
        overlap = float(np.sum(np.minimum(q_spike, self.spikes[candidate_index])) / max(1, np.sum(np.maximum(q_spike, self.spikes[candidate_index]))))
        temporal_bonus = float(np.dot(q_spike, self.spikes[candidate_index]) / (np.linalg.norm(q_spike) * np.linalg.norm(self.spikes[candidate_index]) + 1e-9))
        return float(overlap + 0.5 * temporal_bonus)


class SpikingMultimodalMemoryBaseline(BaselineAdapter):
    name = "spiking_multimodal_memory"
    baseline_metadata = {
        "reproduction_status": "core_method_implementation",
        "approximation_status": "paper_implementation",
        "reference": None,
        "protocol": "neural-only CA3 retrieval; candidates are ranked by cosine similarity between query CA1 reconstruction and CA1 readouts decoded from the CA3 engram bank, without EpisodeRecord access",
        "evidence_grade": "primary_method",
    }

    def __init__(
        self,
        seed: int = 0,
        input_spike_dropout: float = 0.0,
        input_spike_jitter_ms: float = 0.0,
        input_value_noise_std: float = 0.0,
        noise_seed: int = 0,
        ca3_neuron_backend: str = "python",
        enable_theta_gating: bool = False,
        enable_theta_oscillator: bool = False,
        theta_frequency_hz: float = 8.0,
        reentrant_iterations: int = 0,
        reentrant_top_k: int = 16,
        enable_conductance_synapses: bool = False,
        learned_text_sparse_code: bool = False,
        text_sparse_code_lr: float = 0.02,
        dg_neurogenesis: bool = False,
        dg_recruitment_similarity_threshold: float = 0.55,
        enable_istdp: bool = True,
        enable_synaptic_scaling: bool = False,
        synaptic_scaling_rate: float = 0.01,
        enable_delay_learning: bool = False,
        masked_cue_replay_modality: Optional[str] = None,
        masked_cue_replay_fraction: float = 0.4,
        masked_cue_replay_lr: float = 0.01,
    ):
        super().__init__(seed=seed)
        if not np.isfinite(float(input_spike_dropout)) or not 0.0 <= float(input_spike_dropout) <= 1.0:
            raise ValueError("input_spike_dropout must be in [0, 1]")
        if (not np.isfinite(float(input_spike_jitter_ms))
                or not np.isfinite(float(input_value_noise_std))
                or float(input_spike_jitter_ms) < 0.0
                or float(input_value_noise_std) < 0.0):
            raise ValueError("input timing jitter and value noise must be nonnegative")
        self.input_spike_dropout = float(input_spike_dropout)
        self.input_spike_jitter_ms = float(input_spike_jitter_ms)
        self.input_value_noise_std = float(input_value_noise_std)
        self.noise_seed = int(noise_seed)
        if ca3_neuron_backend not in {"python", "numpy"}:
            raise ValueError("ca3_neuron_backend must be 'python' or 'numpy'")
        self.ca3_neuron_backend = ca3_neuron_backend
        self.enable_theta_gating = bool(enable_theta_gating)
        self.enable_theta_oscillator = bool(enable_theta_oscillator)
        self.theta_frequency_hz = float(theta_frequency_hz)
        if not np.isfinite(self.theta_frequency_hz) or self.theta_frequency_hz <= 0.0:
            raise ValueError("theta_frequency_hz must be finite and positive")
        self.reentrant_iterations = int(reentrant_iterations)
        self.reentrant_top_k = int(reentrant_top_k)
        if not 0 <= self.reentrant_iterations <= 4:
            raise ValueError("reentrant_iterations must be in [0, 4]")
        if self.reentrant_top_k <= 0:
            raise ValueError("reentrant_top_k must be positive")
        self.enable_conductance_synapses = bool(enable_conductance_synapses)
        self.learned_text_sparse_code = bool(learned_text_sparse_code)
        self.text_sparse_code_lr = float(text_sparse_code_lr)
        if not np.isfinite(self.text_sparse_code_lr) or self.text_sparse_code_lr < 0.0:
            raise ValueError("text_sparse_code_lr must be finite and nonnegative")
        self.dg_neurogenesis = bool(dg_neurogenesis)
        self.dg_recruitment_similarity_threshold = float(dg_recruitment_similarity_threshold)
        if (not np.isfinite(self.dg_recruitment_similarity_threshold)
                or not -1.0 <= self.dg_recruitment_similarity_threshold <= 1.0):
            raise ValueError("dg_recruitment_similarity_threshold must be in [-1, 1]")
        self.enable_istdp = bool(enable_istdp)
        self.enable_delay_learning = bool(enable_delay_learning)
        self.enable_synaptic_scaling = bool(enable_synaptic_scaling)
        self.synaptic_scaling_rate = float(synaptic_scaling_rate)
        if not np.isfinite(self.synaptic_scaling_rate) or not 0.0 <= self.synaptic_scaling_rate <= 1.0:
            raise ValueError("synaptic_scaling_rate must be in [0, 1]")
        if masked_cue_replay_modality not in {None, "sql", "graph", "text"}:
            raise ValueError("masked_cue_replay_modality must be None, 'sql', 'graph', or 'text'")
        self.masked_cue_replay_modality = masked_cue_replay_modality
        self.masked_cue_replay_fraction = float(masked_cue_replay_fraction)
        self.masked_cue_replay_lr = float(masked_cue_replay_lr)

    def fit(self, episodes: Sequence[Any]) -> "SpikingMultimodalMemoryBaseline":
        episode_rows = list(episodes)
        self.episodes = episode_rows
        self.memory = MultiModalMemory(
            use_text=True,
            seed=self.seed,
            ca3_exc=160,
            ca3_inh=40,
            dg_bridge_fanout=10,
            dg_output_dim=800,
            dg_target_sparsity=0.015,
            dg_weight_scale=0.06,
            ca1_n=280,
            ca1_train_epochs=6,
            ca1_train_lr=0.05,
            ca1_relation_lr=0.06,
            ca1_relation_bins=12,
            ca1_relation_train_cue_fraction=0.5,
            ca1_relation_probe_fractions=(1.0, 0.5, 0.35),
            text_use_pretrained=False,
            keep_episode_history=False,
            neural_only=True,
            record_spike_traces=False,
            learned_text_sparse_code=self.learned_text_sparse_code,
            text_sparse_code_lr=self.text_sparse_code_lr,
            dg_neurogenesis=self.dg_neurogenesis,
            dg_recruitment_similarity_threshold=self.dg_recruitment_similarity_threshold,
            enable_istdp=self.enable_istdp,
            enable_synaptic_scaling=self.enable_synaptic_scaling,
            synaptic_scaling_rate=self.synaptic_scaling_rate,
            enable_delay_learning=self.enable_delay_learning,
            ca3_neuron_backend=self.ca3_neuron_backend,
            conductance_based_synapses=self.enable_conductance_synapses,
            enable_theta_gating=self.enable_theta_gating,
            enable_theta_oscillator=self.enable_theta_oscillator,
            theta_frequency_hz=self.theta_frequency_hz,
            masked_cue_replay_modality=self.masked_cue_replay_modality,
            masked_cue_replay_fraction=self.masked_cue_replay_fraction,
            masked_cue_replay_lr=self.masked_cue_replay_lr,
        )
        for idx, episode in enumerate(episode_rows):
            self.memory.encode_episode(
                dict(_field(episode, "sql_row") or {}),
                _field(episode, "graph_edge"),
                text=_field(episode, "text"),
                episode_time=float(idx),
                consolidate=False,
            )
        # CA3 assemblies and CA1 weights are sufficient for neural ranking;
        # release source record objects instead of retaining duplicate history.
        self.episodes = []
        self.last_activity_stats: Dict[str, Any] = {}
        self.last_candidate_scoring = "ca1_readout_cosine_from_ca3_engram_bank"
        self.last_candidate_readout_count = 0
        self.last_candidate_readout_fraction = 0.0
        return self

    def _score_candidate_indices(
        self,
        query: Mapping[str, Any],
        candidates: Sequence[Any],
        candidate_indices: Sequence[int],
    ) -> Dict[int, float]:
        """Run one neural query and decode only the requested candidate readouts."""
        valid_indices = list(dict.fromkeys(
            int(index) for index in candidate_indices
            if 0 <= int(index) < min(len(candidates), len(self.memory.engrams))
        ))
        self.last_candidate_readout_count = len(valid_indices)
        self.last_candidate_readout_fraction = (
            float(len(valid_indices) / len(candidates)) if candidates else 0.0
        )
        if not valid_indices:
            self.last_activity_stats = {}
            return {}
        query_key = json.dumps({
            "sql_cue": query.get("sql_cue"),
            "graph_cue": query.get("graph_cue"),
            "text_cue": query.get("text_cue"),
            "sql_field_mask": query.get("sql_field_mask"),
            "use_dg": query.get("use_dg", False),
        }, sort_keys=True, ensure_ascii=False, default=str)
        digest = hashlib.sha256(query_key.encode("utf-8")).digest()
        query_noise_seed = (
            self.noise_seed + self.seed + int.from_bytes(digest[:4], "big")
        ) % (2**32)
        retrieved = self.memory.retrieve(
            sql_cue=query.get("sql_cue"),
            graph_cue=query.get("graph_cue"),
            text_cue=query.get("text_cue"),
            sql_field_mask=query.get("sql_field_mask"),
            use_dg=bool(query.get("use_dg", False)),
            duration=50.0,
            input_spike_dropout=self.input_spike_dropout,
            input_spike_jitter_ms=self.input_spike_jitter_ms,
            input_value_noise_std=self.input_value_noise_std,
            noise_seed=query_noise_seed,
            reentrant_iterations=self.reentrant_iterations,
            reentrant_top_k=self.reentrant_top_k,
        )
        self.last_activity_stats = dict(retrieved.get("activity_stats", {}))
        ca3_n = int(self.memory.ca1.n_ca3)
        candidate_ca3 = np.zeros((ca3_n, len(valid_indices)), dtype=float)
        for column, candidate_index in enumerate(valid_indices):
            assembly = self.memory.engrams[candidate_index]
            valid_ids = [int(nid) for nid in assembly if 0 <= int(nid) < ca3_n]
            if valid_ids:
                candidate_ca3[valid_ids, column] = 1.0
        candidate_norms = np.linalg.norm(candidate_ca3, axis=0)
        candidate_ca3 /= np.maximum(1.0, candidate_norms)[None, :]
        candidate_readouts = np.maximum(
            self.memory.ca1.W @ candidate_ca3 + self.memory.ca1.bias[:, None],
            0.0,
        )

        query_readout = np.zeros(self.memory.ca1.n_ca1, dtype=float)
        for modality in ("sql_reconstruction", "graph_reconstruction", "text_reconstruction"):
            for feature_id, value in retrieved.get(modality, {}).items():
                index = int(feature_id)
                if 0 <= index < len(query_readout):
                    query_readout[index] = float(value)
        query_norm = float(np.linalg.norm(query_readout))
        readout_norms = np.linalg.norm(candidate_readouts, axis=0)
        denominator = np.maximum(query_norm * readout_norms, 1e-12)
        scores = (query_readout @ candidate_readouts) / denominator
        if query_norm <= 1e-12:
            scores[:] = 0.0
        return {index: float(scores[column]) for column, index in enumerate(valid_indices)}

    def rank_with_scores(self, query: Mapping[str, Any], candidates: Sequence[Any]) -> List[Tuple[int, float]]:
        scores = self._score_candidate_indices(query, candidates, range(len(candidates)))
        scored = [(idx, float(scores.get(idx, 0.0))) for idx in range(len(candidates))]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored

    def query_diagnostics(self) -> Mapping[str, Any]:
        diagnostics = dict(getattr(self, "last_activity_stats", {}))
        diagnostics["candidate_scoring"] = getattr(
            self, "last_candidate_scoring", "ca1_readout_cosine_from_ca3_engram_bank"
        )
        diagnostics["candidate_source_records_used"] = False
        diagnostics["candidate_readout_count"] = int(
            getattr(self, "last_candidate_readout_count", 0)
        )
        diagnostics["candidate_readout_fraction"] = float(
            getattr(self, "last_candidate_readout_fraction", 0.0)
        )
        return diagnostics


class HybridBM25SpikingBaseline(SpikingMultimodalMemoryBaseline):
    """BM25 candidate generation followed by CA3 activity reranking."""

    name = "hybrid_bm25_spiking_rerank"
    baseline_metadata = {
        "reproduction_status": "local_method",
        "approximation_status": "two_stage_bm25_candidate_generation_ca3_reranking",
        "reference": None,
        "protocol": "Okapi BM25 selects a configurable top-k candidate set; one neural-only CA3 retrieval decodes and reranks only those candidates by CA1 readout cosine, with non-candidates kept in BM25 order",
        "evidence_grade": "unvalidated_hybrid",
    }

    def __init__(self, seed: int = 0, candidate_top_k: int = 100,
                 input_spike_dropout: float = 0.0,
                 input_spike_jitter_ms: float = 0.0,
                 input_value_noise_std: float = 0.0,
                 noise_seed: int = 0,
                 ca3_neuron_backend: str = "python",
                 enable_theta_gating: bool = False,
                 enable_theta_oscillator: bool = False,
                 theta_frequency_hz: float = 8.0,
                 reentrant_iterations: int = 0,
                 reentrant_top_k: int = 16,
                 enable_conductance_synapses: bool = False,
                 learned_text_sparse_code: bool = False,
                 text_sparse_code_lr: float = 0.02,
                 dg_neurogenesis: bool = False,
                 dg_recruitment_similarity_threshold: float = 0.55,
                 enable_istdp: bool = True,
                 enable_synaptic_scaling: bool = False,
                 synaptic_scaling_rate: float = 0.01,
                 enable_delay_learning: bool = False):
        super().__init__(
            seed=seed,
            input_spike_dropout=input_spike_dropout,
            input_spike_jitter_ms=input_spike_jitter_ms,
            input_value_noise_std=input_value_noise_std,
            noise_seed=noise_seed,
            ca3_neuron_backend=ca3_neuron_backend,
            enable_theta_gating=enable_theta_gating,
            enable_theta_oscillator=enable_theta_oscillator,
            theta_frequency_hz=theta_frequency_hz,
            reentrant_iterations=reentrant_iterations,
            reentrant_top_k=reentrant_top_k,
            enable_conductance_synapses=enable_conductance_synapses,
            learned_text_sparse_code=learned_text_sparse_code,
            text_sparse_code_lr=text_sparse_code_lr,
            dg_neurogenesis=dg_neurogenesis,
            dg_recruitment_similarity_threshold=dg_recruitment_similarity_threshold,
            enable_istdp=enable_istdp,
            enable_synaptic_scaling=enable_synaptic_scaling,
            synaptic_scaling_rate=synaptic_scaling_rate,
            enable_delay_learning=enable_delay_learning,
        )
        self.candidate_top_k = max(1, int(candidate_top_k))

    def fit(self, episodes: Sequence[Any]) -> "HybridBM25SpikingBaseline":
        episode_rows = list(episodes)
        super().fit(episode_rows)
        self.candidate_generator = BM25Baseline(seed=self.seed).fit(episode_rows)
        return self

    def rank_with_scores(self, query: Mapping[str, Any], candidates: Sequence[Any]) -> List[Tuple[int, float]]:
        lexical = self.candidate_generator.rank_with_scores(query, candidates)
        candidate_order = [int(index) for index, _ in lexical]
        shortlist = candidate_order[:self.candidate_top_k]
        neural = self._score_candidate_indices(query, candidates, shortlist)
        shortlist_ranked = sorted(shortlist, key=lambda index: (-float(neural.get(index, 0.0)), candidate_order.index(index)))
        shortlisted = set(shortlist)

        # A positive score offset marks membership in the retrieved candidate
        # pool; CA1 readout similarity orders that pool, and BM25 order is
        # retained for candidates outside it.
        ranked: List[Tuple[int, float]] = [
            (index, 1.0 + float(neural.get(index, 0.0))) for index in shortlist_ranked
        ]
        ranked.extend(
            (index, 1.0 - (rank + 1) / (len(candidate_order) + 1.0))
            for rank, index in enumerate(candidate_order)
            if index not in shortlisted
        )
        return ranked


class HybridSemanticSpikingBaseline(SpikingMultimodalMemoryBaseline):
    """Pinned MiniLM candidate generation followed by neural CA1 reranking."""

    name = "hybrid_semantic_spiking_rerank"
    baseline_metadata = {
        "reproduction_status": "local_method",
        "approximation_status": "two_stage_minilm_candidate_generation_ca3_reranking",
        "reference": "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2",
        "protocol": "pinned MiniLM exact cosine selects a configurable top-k candidate set; neural-only CA1 readout similarity is decoded only for that shortlist and MiniLM order fills remaining ranks",
        "evidence_grade": "unvalidated_hybrid",
    }

    def __init__(self, seed: int = 0, candidate_top_k: int = 100,
                 input_spike_dropout: float = 0.0,
                 input_spike_jitter_ms: float = 0.0,
                 input_value_noise_std: float = 0.0,
                 noise_seed: int = 0,
                 ca3_neuron_backend: str = "python",
                 enable_theta_gating: bool = False,
                 enable_theta_oscillator: bool = False,
                 theta_frequency_hz: float = 8.0,
                 reentrant_iterations: int = 0,
                 reentrant_top_k: int = 16,
                 enable_conductance_synapses: bool = False,
                 learned_text_sparse_code: bool = False,
                 text_sparse_code_lr: float = 0.02,
                 dg_neurogenesis: bool = False,
                 dg_recruitment_similarity_threshold: float = 0.55,
                 enable_istdp: bool = True,
                 enable_synaptic_scaling: bool = False,
                 synaptic_scaling_rate: float = 0.01,
                 enable_delay_learning: bool = False):
        super().__init__(
            seed=seed,
            input_spike_dropout=input_spike_dropout,
            input_spike_jitter_ms=input_spike_jitter_ms,
            input_value_noise_std=input_value_noise_std,
            noise_seed=noise_seed,
            ca3_neuron_backend=ca3_neuron_backend,
            enable_theta_gating=enable_theta_gating,
            enable_theta_oscillator=enable_theta_oscillator,
            theta_frequency_hz=theta_frequency_hz,
            reentrant_iterations=reentrant_iterations,
            reentrant_top_k=reentrant_top_k,
            enable_conductance_synapses=enable_conductance_synapses,
            learned_text_sparse_code=learned_text_sparse_code,
            text_sparse_code_lr=text_sparse_code_lr,
            dg_neurogenesis=dg_neurogenesis,
            dg_recruitment_similarity_threshold=dg_recruitment_similarity_threshold,
            enable_istdp=enable_istdp,
            enable_synaptic_scaling=enable_synaptic_scaling,
            synaptic_scaling_rate=synaptic_scaling_rate,
            enable_delay_learning=enable_delay_learning,
        )
        self.candidate_top_k = max(1, int(candidate_top_k))
        self.candidate_generator = SemanticVectorBaseline(seed=self.seed)

    def fit(self, episodes: Sequence[Any]) -> "HybridSemanticSpikingBaseline":
        episode_rows = list(episodes)
        super().fit(episode_rows)
        self.candidate_generator.fit(episode_rows)
        return self

    def prepare_candidates(self, episodes: Sequence[Any]) -> "HybridSemanticSpikingBaseline":
        if hasattr(self, "candidate_generator"):
            self.candidate_generator.prepare_candidates(episodes)
        return self

    def prepare_queries(self, queries: Sequence[Mapping[str, Any]]) -> "HybridSemanticSpikingBaseline":
        if hasattr(self, "candidate_generator"):
            self.candidate_generator.prepare_queries(queries)
        return self

    def rank_with_scores(self, query: Mapping[str, Any], candidates: Sequence[Any]) -> List[Tuple[int, float]]:
        semantic = self.candidate_generator.rank_with_scores(query, candidates)
        candidate_order = [int(index) for index, _ in semantic]
        shortlist = candidate_order[:self.candidate_top_k]
        neural = self._score_candidate_indices(query, candidates, shortlist)
        shortlist_ranked = sorted(
            shortlist,
            key=lambda index: (-float(neural.get(index, 0.0)), candidate_order.index(index)),
        )
        shortlisted = set(shortlist)
        ranked = [(index, 1.0 + float(neural.get(index, 0.0))) for index in shortlist_ranked]
        ranked.extend(
            (index, 1.0 - (rank + 1) / (len(candidate_order) + 1.0))
            for rank, index in enumerate(candidate_order)
            if index not in shortlisted
        )
        return ranked


BASELINES: Sequence[Type[BaselineAdapter]] = (
    SpikingMultimodalMemoryBaseline,
    HybridBM25SpikingBaseline,
    HybridSemanticSpikingBaseline,
    BM25Baseline,
    DenseVectorBaseline,
    SemanticVectorBaseline,
    GraphRAGBaseline,
    HippoRAGPPRBaseline,
    ModernHopfieldBaseline,
    NeuralAssociativeMemoryBaseline,
    WillshawAssociativeBaseline,
    StorkeyHopfieldBaseline,
    SparseDistributedMemoryBaseline,
    KanervaMachineBaseline,
    FlyHashBaseline,
    SNNBaseline,
)


def _make_queries(episodes: Sequence[Any], cue_fraction: float = 0.4,
                  query_namespace: str = "") -> List[Dict[str, Any]]:
    queries: List[Dict[str, Any]] = []
    for idx, episode in enumerate(episodes):
        sql_row = _field(episode, "sql_row") or {}
        partial_sql = _partial_sql_row(sql_row, cue_fraction)
        queries.append({
            "query_id": f"{query_namespace}q_{idx}",
            "cluster_id": f"{query_namespace}q_{idx}",
            "positive_indices": [idx],
            "query": {
                "sql_cue": partial_sql,
                # Withhold complete graph and text fields: using either here
                # would expose the answer and make retrieval nearly trivial.
                "graph_cue": None,
                "text_cue": None,
            },
        })
    return queries


def _metrics_for_ranking(
    ranking: Sequence[int],
    target_indices: Sequence[int],
    k_values: Sequence[int] = (1, 5, 10),
) -> Dict[str, Any]:
    relevant = {int(index) for index in target_indices}
    relevant_ranks = [pos for pos, idx in enumerate(ranking, start=1) if idx in relevant]
    answerable = bool(relevant)
    first_rank = min(relevant_ranks) if relevant_ranks else len(ranking) + 1
    metrics: Dict[str, Any] = {
        "answerable": answerable,
        "relevant_count": int(len(relevant)),
        "first_relevant_rank": int(first_rank),
        "retrieval_accuracy": 1.0 if relevant_ranks and relevant_ranks[0] == 1 else 0.0,
        "top1_accuracy": 1.0 if relevant_ranks and relevant_ranks[0] == 1 else 0.0,
        "false_retrieval_rate": 0.0 if relevant_ranks and relevant_ranks[0] == 1 else 1.0,
        "mrr": 1.0 / first_rank if answerable and first_rank > 0 else None,
    }
    for k in k_values:
        top_k = list(ranking[:k])
        hits = sum(1 for index in top_k if index in relevant)
        metrics[f"recall_at_{k}"] = (float(hits / len(relevant)) if answerable else None)
        metrics[f"precision_at_{k}"] = (float(hits / int(k)) if answerable else None)
    metrics["rank"] = float(first_rank)
    return metrics


def evaluate_baseline(
    adapter_class: Type[BaselineAdapter],
    episodes: Sequence[Any],
    queries: Sequence[Mapping[str, Any]],
    *,
    seed: int = 0,
    adapter_kwargs: Optional[Mapping[str, Any]] = None,
    adapter_instance: Optional[BaselineAdapter] = None,
    include_ranked_contexts: bool = False,
    context_top_k: int = 5,
) -> Dict[str, Any]:
    if adapter_instance is not None and not isinstance(adapter_instance, adapter_class):
        raise TypeError(
            f"adapter_instance must be an instance of {adapter_class.__name__}"
        )
    if adapter_instance is not None and adapter_kwargs:
        raise ValueError("Pass adapter_kwargs when constructing an adapter, not with adapter_instance")
    adapter = (
        adapter_instance
        if adapter_instance is not None
        else adapter_class(seed=seed, **dict(adapter_kwargs or {}))
    )
    fit_started = time.perf_counter()
    adapter.fit(episodes)
    fit_seconds = time.perf_counter() - fit_started
    query_preparation_started = time.perf_counter()
    adapter.prepare_queries(queries)
    query_preparation_seconds = time.perf_counter() - query_preparation_started
    per_query: List[Dict[str, Any]] = []
    episode_index_by_id = {
        str(_field(episode, "episode_id", index)): index
        for index, episode in enumerate(episodes)
    }
    for query in queries:
        start = time.perf_counter()
        query_payload = _query_payload(query)
        if hasattr(adapter, "rank_with_scores"):
            scored_ranking = adapter.rank_with_scores(query_payload, list(episodes))
        else:
            scored_ranking = [(idx, None) for idx in adapter.rank(query_payload, list(episodes))]
        latency_ms = (time.perf_counter() - start) * 1000.0
        target_indices = query.get("positive_indices")
        if target_indices is None:
            relevant_ids = query.get("relevant_episode_ids")
            if relevant_ids is not None:
                missing_ids = sorted(set(str(value) for value in relevant_ids) - set(episode_index_by_id))
                if missing_ids:
                    raise ValueError(f"Query {query.get('query_id')} references missing episode IDs: {missing_ids[:5]}")
                target_indices = [episode_index_by_id[str(value)] for value in relevant_ids]
            else:
                target_index = query.get("positive_index")
                target_indices = [int(target_index)] if target_index is not None else []
        ranking = [int(index) for index, _ in scored_ranking]
        score_by_index = {int(index): score for index, score in scored_ranking}
        metrics = _metrics_for_ranking(ranking, target_indices)
        metrics["query_id"] = str(query.get("query_id", f"q_{len(per_query)}"))
        metrics["candidate_count"] = int(len(episodes))
        metrics["target_indices"] = [int(index) for index in target_indices]
        metrics["target_episode_ids"] = [
            str(_field(episodes[index], "episode_id", index))
            for index in target_indices if 0 <= int(index) < len(episodes)
        ]
        metrics["target_ranks"] = [
            {"episode_id": str(_field(episodes[index], "episode_id", index)), "rank": int(ranking.index(index) + 1)}
            for index in target_indices if 0 <= int(index) < len(episodes) and index in ranking
        ]
        if include_ranked_contexts:
            metrics["ranked_contexts"] = [
                {
                    "episode_id": str(_field(episodes[index], "episode_id", index)),
                    "text": _episode_text(episodes[index]),
                    "score": (float(score_by_index[index]) if score_by_index.get(index) is not None else None),
                }
                for index in ranking[:max(1, int(context_top_k))]
                if 0 <= int(index) < len(episodes)
            ]
        metrics["latency_ms"] = float(latency_ms)
        diagnostics = adapter.query_diagnostics()
        if diagnostics:
            metrics["retrieval_activity"] = dict(diagnostics)
            for key in (
                "ca3_spike_events",
                "synaptic_current_evaluations",
                "synaptic_spike_propagations",
                "ca3_population_sparsity",
                "simulated_duration_ms",
                "candidate_readout_count",
                "candidate_readout_fraction",
            ):
                if key in diagnostics:
                    metrics[key] = diagnostics[key]
        metrics["ranked_top_5"] = [int(r) for r in ranking[:5]]
        metrics["ranked_top_5_episode_ids"] = [
            str(_field(episodes[index], "episode_id", index)) for index in ranking[:5]
        ]
        relevant = {int(index) for index in target_indices}
        metrics["ranked_top_10"] = [
            {
                "episode_id": str(_field(episodes[index], "episode_id", index)),
                "score": float(score_by_index[index]) if score_by_index.get(index) is not None else None,
                "relevant": index in relevant,
            }
            for index in ranking[:10]
        ]
        for field in ("cluster_id", "category", "query_text", "evidence_episode_ids", "answerable", "source_id", "query_type"):
            if field in query:
                metrics[field] = query[field]
        if "relevant_episode_ids" in query:
            metrics["evidence_episode_ids"] = list(query["relevant_episode_ids"])
        metadata = query.get("metadata") or {}
        if isinstance(metadata, Mapping) and "category" in metadata:
            metrics["category"] = metadata["category"]
        per_query.append(metrics)

    aggregate: Dict[str, float] = {}
    for key in [
        "rank", "recall_at_1", "precision_at_1", "recall_at_5", "precision_at_5",
        "recall_at_10", "precision_at_10", "mrr", "retrieval_accuracy",
        "top1_accuracy", "false_retrieval_rate", "latency_ms",
        "ca3_spike_events", "synaptic_current_evaluations",
        "synaptic_spike_propagations", "ca3_population_sparsity",
        "simulated_duration_ms", "candidate_readout_count",
        "candidate_readout_fraction",
    ]:
        values = [float(item[key]) for item in per_query if item.get(key) is not None]
        aggregate[key] = float(np.mean(values)) if values else None
    aggregate["query_count"] = int(len(per_query))
    aggregate["answerable_query_count"] = int(sum(bool(item["answerable"]) for item in per_query))
    aggregate["unanswerable_query_count"] = int(sum(not bool(item["answerable"]) for item in per_query))
    aggregate["fit_seconds"] = float(fit_seconds)
    aggregate["query_preparation_seconds"] = float(query_preparation_seconds)
    return {
        "method": adapter.name,
        "seed": int(seed),
        "baseline_metadata": dict(adapter.baseline_metadata),
        "query_results": per_query,
        "aggregate": aggregate,
    }


def run_validation_tuning(
    method_spaces: Mapping[str, Tuple[Type[BaselineAdapter], Sequence[Mapping[str, Any]]]],
    train_episodes: Sequence[Any],
    validation_queries: Sequence[Mapping[str, Any]],
    *,
    seed: int = 0,
    selection_metric: str = "mrr",
) -> Dict[str, Any]:
    """Select adapter configurations using explicitly marked validation queries.

    The held-out test split is deliberately not an argument. Each method gets
    the same number of trials to make the tuning budget auditable.
    """
    if not method_spaces:
        raise ValueError("At least one method search space is required")
    if not train_episodes or not validation_queries:
        raise ValueError("Tuning requires nonempty training episodes and validation queries")
    invalid_splits = sorted({
        str(query.get("split", "")) for query in validation_queries
        if str(query.get("split", "")).lower() not in {"validation", "valid", "dev"}
    })
    if invalid_splits:
        raise ValueError(
            "Tuning accepts validation/dev queries only; mark each query split explicitly. "
            f"Unexpected or missing split labels: {invalid_splits}"
        )
    trial_counts = {name: len(configs) for name, (_, configs) in method_spaces.items()}
    if any(count <= 0 for count in trial_counts.values()):
        raise ValueError("Every method must provide at least one candidate configuration")

    selected: Dict[str, Any] = {}
    method_trials: Dict[str, Any] = {}
    for method_name, (adapter_class, configs) in method_spaces.items():
        trials = []
        for trial_index, raw_config in enumerate(configs):
            config = dict(raw_config)
            started = time.perf_counter()
            evaluated = evaluate_baseline(
                adapter_class,
                train_episodes,
                validation_queries,
                seed=seed,
                adapter_kwargs=config,
            )
            elapsed = time.perf_counter() - started
            metric_value = evaluated["aggregate"].get(selection_metric)
            if metric_value is None:
                raise ValueError(
                    f"Metric {selection_metric!r} is absent for {method_name} trial {trial_index}"
                )
            trials.append({
                "trial": int(trial_index),
                "config": _jsonable(config),
                "validation_metric": float(metric_value),
                "fit_seconds": float(evaluated["aggregate"].get("fit_seconds", 0.0)),
                "query_seconds": float(evaluated["aggregate"].get("query_preparation_seconds", 0.0)
                                        + sum(row.get("latency_ms", 0.0) for row in evaluated["query_results"]) / 1000.0),
                "wall_seconds": float(elapsed),
            })
        # Stable tie-breaking prefers the earliest declared configuration.
        best = max(trials, key=lambda row: (row["validation_metric"], -row["trial"]))
        selected[method_name] = {
            "adapter": adapter_class.__name__,
            "config": best["config"],
            "selected_on": "validation",
            "selection_metric": selection_metric,
            "validation_score": best["validation_metric"],
            "selected_trial": best["trial"],
        }
        method_trials[method_name] = trials

    equal_trial_count = len(set(trial_counts.values())) == 1
    budget_table = {
        method: {
            "trial_count": int(len(trials)),
            "wall_seconds": float(sum(trial["wall_seconds"] for trial in trials)),
            "fit_seconds": float(sum(trial["fit_seconds"] for trial in trials)),
            "query_seconds": float(sum(trial["query_seconds"] for trial in trials)),
        }
        for method, trials in method_trials.items()
    }
    return {
        "protocol": "fit on train candidates; select on explicitly marked validation queries; no test split accepted",
        "seed": int(seed),
        "selection_metric": selection_metric,
        "train_episode_count": int(len(train_episodes)),
        "validation_query_count": int(len(validation_queries)),
        "trial_counts": trial_counts,
        "equal_trial_count_across_methods": bool(equal_trial_count),
        "tuning_budget_parity": "equal_trial_count" if equal_trial_count else "unequal_trial_count_reported",
        "measured_budget_by_method": budget_table,
        "selected": selected,
        "trials": method_trials,
    }


def _query_payload(query: Mapping[str, Any]) -> Mapping[str, Any]:
    query_payload = query.get("query")
    if query_payload is not None:
        return query_payload
    cue = query.get("cue") or {}
    return {
        "sql_cue": cue.get("structured"),
        "graph_cue": cue.get("graph_triple"),
        "text_cue": cue.get("text", ""),
    }


RETRIEVAL_COMPARISON_METRICS = (
    "recall_at_1", "recall_at_5", "recall_at_10",
    "precision_at_1", "precision_at_5", "precision_at_10",
    "mrr", "retrieval_accuracy",
)


def _seed_level_summary(
    results: Mapping[str, Sequence[Mapping[str, Any]]], metrics: Sequence[str]
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Report independent run-to-run variation separately from query CIs."""
    summary: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for method, runs in results.items():
        summary[method] = {}
        for metric in metrics:
            values = [
                float(run.get("aggregate", {}).get(metric))
                for run in runs
                if run.get("aggregate", {}).get(metric) is not None
            ]
            summary[method][metric] = {
                "per_seed": values,
                "seed_count": len(values),
                "mean": float(np.mean(values)) if values else None,
                "std": float(np.std(values, ddof=1)) if len(values) > 1 else (0.0 if values else None),
            }
    return summary


def _method_reproduction_summary(summary: Mapping[str, Any]) -> Dict[str, Mapping[str, Any]]:
    """Return status metadata for each method in a comparison summary.

    Prefer live adapter metadata when a method name maps to a registered
    implementation. This keeps historical artifacts from retaining stale
    fidelity labels after an adapter is corrected. Use summary and per-run
    metadata for external methods such as KGE models.
    """
    raw_results = summary.get("results")
    results = raw_results if isinstance(raw_results, Mapping) else {}
    summary_metadata = summary.get("metadata") or {}
    method_metadata = (
        summary_metadata.get("method_reproductions") or {}
        if isinstance(summary_metadata, Mapping) else {}
    )
    live_baseline_metadata = {baseline.name: dict(baseline.baseline_metadata) for baseline in BASELINES}
    canonical: Dict[str, Mapping[str, Any]] = {}
    for method, runs in results.items():
        run_rows = runs if isinstance(runs, (list, tuple)) else []
        # Never let one stronger label erase a weaker label from another
        # source. Current adapter metadata corrects stale artifacts, while
        # saved run metadata can still reveal a local approximation or wrapper
        # that the current class-level label does not describe.
        sources = [
            live_baseline_metadata.get(method) or {},
            (method_metadata.get(method) or {}) if isinstance(method_metadata, Mapping) else {},
            *[
                (run.get("baseline_metadata") or {})
                for run in run_rows if isinstance(run, Mapping)
            ],
        ]
        sources = [source if isinstance(source, Mapping) else {} for source in sources]
        metadata = next((source for source in sources if source), {})
        reproduction_statuses = [
            str(source.get("reproduction_status") or "") for source in sources
            if source.get("reproduction_status")
        ]
        approximation_statuses = [
            str(source.get("approximation_status") or "") for source in sources
            if source.get("approximation_status")
        ]
        weak_reproduction = next((
            value for value in reproduction_statuses
            if value.lower() in {status.lower() for status in WEAK_REPRODUCTION_STATUSES}
        ), None)
        weak_approximation = next((
            value for value in approximation_statuses
            if value.lower() in {status.lower() for status in WEAK_APPROXIMATION_STATUSES}
        ), None)
        canonical[method] = {
            "reproduction_status": weak_reproduction or (reproduction_statuses[0] if reproduction_statuses else "local_method"),
            "approximation_status": weak_approximation or (approximation_statuses[0] if approximation_statuses else "approximate_control"),
            "reference": metadata.get("reference"),
            "protocol": metadata.get("protocol", ""),
            "evidence_grade": metadata.get("evidence_grade", "weak"),
        }
    for method, metadata in (method_metadata.items() if isinstance(method_metadata, Mapping) else ()):
        if not isinstance(metadata, Mapping):
            metadata = {}
        canonical.setdefault(method, {
            "reproduction_status": metadata.get("reproduction_status", "local_method"),
            "approximation_status": metadata.get("approximation_status", "approximate_control"),
            "reference": metadata.get("reference"),
            "protocol": metadata.get("protocol", ""),
            "evidence_grade": metadata.get("evidence_grade", "weak"),
        })
    return canonical


def _nonnegative_int(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return parsed if parsed >= 0 else None


def assess_evidence_status(
    summary: Mapping[str, Any],
    *,
    minimum_seed_count: int = 3,
    minimum_candidate_count: int = 1000,
    require_public_dataset: bool = False,
    minimum_query_count: int = 0,
    minimum_independent_cluster_count: int = 0,
    require_full_split: bool = False,
) -> Dict[str, Any]:
    """Classify whether a run is strong enough for review-grade claims.

    This is intentionally conservative: synthetic pilots, toy baselines, and
    small-scale capacity checks are flagged as insufficient for strong public or
    scalability claims even when the run completed successfully.
    """
    raw_metadata = summary.get("metadata")
    metadata = raw_metadata if isinstance(raw_metadata, Mapping) else {}
    task_name = str(metadata.get("task") or metadata.get("dataset") or "unknown")
    raw_seeds = metadata.get("seeds")
    seeds = raw_seeds if isinstance(raw_seeds, (list, tuple, set)) else []
    raw_results = summary.get("results")
    results = raw_results if isinstance(raw_results, Mapping) else {}
    method_statuses = _method_reproduction_summary(summary)
    reasons: List[str] = []
    weak_method_names = []

    if not isinstance(raw_results, Mapping) or not results:
        reasons.append("Method-level benchmark results are missing or malformed.")
    elif any(
        not isinstance(method_runs, (list, tuple))
        or not method_runs
        or any(not isinstance(run, Mapping) for run in method_runs)
        for method_runs in results.values()
    ):
        reasons.append("One or more methods have missing or malformed run results.")
    if raw_seeds is not None and not isinstance(raw_seeds, (list, tuple, set)):
        reasons.append("Seed metadata is malformed; expected a list of run seeds.")

    if "synthetic" in task_name.lower() or task_name.lower() == "synthetic episodic retrieval":
        reasons.append("Synthetic task: this evidence does not substitute for a public benchmark.")
    if minimum_candidate_count > 0:
        candidate_count = metadata.get("candidate_count")
        if candidate_count is None:
            candidate_count = metadata.get("corpus_size")
        if candidate_count is None:
            reasons.append("Candidate count is missing; review threshold cannot be checked.")
        else:
            parsed_candidate_count = _nonnegative_int(candidate_count)
            if parsed_candidate_count is None:
                reasons.append("Candidate count is malformed; review threshold cannot be checked.")
            elif parsed_candidate_count < minimum_candidate_count:
                reasons.append(
                    f"Candidate count below review threshold: {parsed_candidate_count} < {minimum_candidate_count}."
                )
    if len(seeds) < minimum_seed_count:
        reasons.append(f"Seed coverage below review threshold: {len(seeds)} < {minimum_seed_count}.")

    query_count = metadata.get("query_count")
    if minimum_query_count > 0 and query_count is None:
        reasons.append("Evaluated query count is missing; review threshold cannot be checked.")
    elif query_count is not None:
        parsed_query_count = _nonnegative_int(query_count)
        if parsed_query_count is None:
            reasons.append("Evaluated query count is malformed; review threshold cannot be checked.")
        elif parsed_query_count < minimum_query_count:
            reasons.append(
                f"Evaluated query count below review threshold: {parsed_query_count} < {minimum_query_count}."
            )
    if minimum_independent_cluster_count > 0:
        cluster_count = metadata.get("independent_cluster_count")
        if cluster_count is None:
            cluster_count = metadata.get(
                "conversation_count",
                metadata.get("evaluated_test_triples"),
            )
        if cluster_count is None:
            cluster_ids = set()
            for runs in results.values():
                if not isinstance(runs, (list, tuple)):
                    continue
                for run in runs:
                    if not isinstance(run, Mapping):
                        continue
                    query_rows = run.get("query_results") or []
                    if not isinstance(query_rows, (list, tuple)):
                        continue
                    for row in query_rows:
                        if not isinstance(row, Mapping):
                            continue
                        cluster_ids.add(str(row.get(
                            "cluster_id", row.get("source_id", row.get("query_id", ""))
                        )))
            cluster_count = len(cluster_ids)
        parsed_cluster_count = _nonnegative_int(cluster_count)
        if parsed_cluster_count is None:
            reasons.append("Independent evaluation cluster count is malformed; review threshold cannot be checked.")
        elif parsed_cluster_count < minimum_independent_cluster_count:
            reasons.append(
                "Independent evaluation clusters below review threshold: "
                f"{parsed_cluster_count} < {minimum_independent_cluster_count}."
            )
    full_split_evaluated = metadata.get("full_split_evaluated")
    if full_split_evaluated is None:
        total_test = metadata.get("test_triples")
        evaluated_test = metadata.get("evaluated_test_triples")
        if total_test is not None and evaluated_test is not None:
            parsed_total_test = _nonnegative_int(total_test)
            parsed_evaluated_test = _nonnegative_int(evaluated_test)
            if parsed_total_test is None or parsed_evaluated_test is None:
                full_split_evaluated = False
                reasons.append("Test split counts are malformed; full-split coverage cannot be checked.")
            else:
                full_split_evaluated = parsed_total_test == parsed_evaluated_test
        elif metadata.get("query_limit") == 0:
            # Runner convention: zero means every eligible public QA question.
            full_split_evaluated = True
        else:
            full_split_evaluated = False
    if require_full_split and full_split_evaluated is not True:
        reasons.append("The full official evaluation split was not confirmed for this run.")

    for method_name, details in method_statuses.items():
        status = str(details.get("reproduction_status") or "local_method")
        approximation = str(details.get("approximation_status") or "unknown")
        is_weak = status.lower() in {value.lower() for value in WEAK_REPRODUCTION_STATUSES} or approximation.lower() in {value.lower() for value in WEAK_APPROXIMATION_STATUSES}
        if is_weak:
            weak_method_names.append(f"{method_name}:{status}|{approximation}")
    if weak_method_names:
        reasons.append(
            "Method reproductions are still weak or approximate controls: "
            + ", ".join(weak_method_names)
            + "."
        )
    if require_public_dataset and "public" not in task_name.lower() and "locomo" not in task_name.lower() and "longmemeval" not in task_name.lower() and "fb15k" not in task_name.lower():
        reasons.append("Public benchmark validation is required for strong claims.")

    status = "insufficient_for_strong_claims" if reasons else "sufficient_for_review_claim"
    return {
        "status": status,
        "task": task_name,
        "warnings": reasons,
        "weak_method_names": weak_method_names,
        "minimum_seed_count": minimum_seed_count,
        "minimum_candidate_count": minimum_candidate_count,
        "minimum_query_count": minimum_query_count,
        "minimum_independent_cluster_count": minimum_independent_cluster_count,
        "full_split_required": require_full_split,
        "requires_public_dataset": require_public_dataset,
    }


def _paired_query_comparisons(
    results: Mapping[str, Sequence[Mapping[str, Any]]],
    reference_method: str = "spiking_multimodal_memory",
    *,
    seed: int = 0,
    bootstrap_samples: int = 5000,
    permutation_samples: int = 20000,
) -> Dict[str, Any]:
    """Compare methods on shared queries, resampling explicit query clusters."""
    if reference_method not in results:
        return {"reference_method": reference_method, "comparisons": {}}
    reference_by_seed = {int(run["seed"]): run for run in results[reference_method]}
    comparisons: Dict[str, Any] = {}
    p_records: List[Tuple[str, str, float]] = []

    for method, method_runs in results.items():
        if method == reference_method:
            continue
        method_by_seed = {int(run["seed"]): run for run in method_runs}
        comparisons[method] = {}
        for metric_index, metric in enumerate(RETRIEVAL_COMPARISON_METRICS):
            per_cluster_deltas: Dict[str, List[float]] = {}
            paired_query_ids = set()
            paired_observation_count = 0
            for run_seed in sorted(set(reference_by_seed) & set(method_by_seed)):
                ref_rows = {
                    str(row["query_id"]): row
                    for row in reference_by_seed[run_seed]["query_results"]
                }
                method_rows = {
                    str(row["query_id"]): row
                    for row in method_by_seed[run_seed]["query_results"]
                }
                for query_id in sorted(set(ref_rows) & set(method_rows)):
                    current = method_rows[query_id].get(metric)
                    reference = ref_rows[query_id].get(metric)
                    if current is None or reference is None:
                        continue
                    cluster_id = str(method_rows[query_id].get(
                        "cluster_id", method_rows[query_id].get("source_id", query_id)
                    ))
                    per_cluster_deltas.setdefault(cluster_id, []).append(float(current) - float(reference))
                    paired_query_ids.add(query_id)
                    paired_observation_count += 1

            deltas = np.asarray(
                [float(np.mean(values)) for values in per_cluster_deltas.values()],
                dtype=float,
            )
            if deltas.size == 0:
                comparisons[method][metric] = {
                    "reference_method": reference_method,
                    "n_paired_queries": 0,
                    "n_paired_observations": 0,
                    "n_paired_clusters": 0,
                    "mean_delta": 0.0,
                    "ci95": None,
                    "p_value": None,
                }
                continue

            observed = float(np.mean(deltas))
            rng = np.random.RandomState(seed + metric_index * 101 + len(method))
            boot = np.empty(bootstrap_samples, dtype=float)
            batch_size = max(1, min(128, 2_000_000 // max(1, deltas.size)))
            for start in range(0, bootstrap_samples, batch_size):
                stop = min(bootstrap_samples, start + batch_size)
                selected = rng.choice(deltas, size=(stop - start, deltas.size), replace=True)
                boot[start:stop] = np.mean(selected, axis=1)
            ci = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]

            absolute_observed = abs(observed)
            if deltas.size <= 15:
                signs = np.asarray([
                    [1.0 if (mask >> bit) & 1 else -1.0 for bit in range(deltas.size)]
                    for mask in range(1 << deltas.size)
                ])
                null_stats = np.abs(np.mean(signs * deltas[None, :], axis=1))
                p_value = float(np.mean(null_stats >= absolute_observed - 1e-15))
            else:
                exceed = 0
                for start in range(0, permutation_samples, batch_size):
                    stop = min(permutation_samples, start + batch_size)
                    signs = rng.choice(np.asarray([-1.0, 1.0]), size=(stop - start, deltas.size))
                    null_stats = np.abs(np.mean(signs * deltas[None, :], axis=1))
                    exceed += int(np.sum(null_stats >= absolute_observed - 1e-15))
                p_value = float((exceed + 1) / (permutation_samples + 1))

            comparisons[method][metric] = {
                "reference_method": reference_method,
                "n_paired_queries": int(len(paired_query_ids)),
                "n_paired_observations": int(paired_observation_count),
                "n_paired_clusters": int(deltas.size),
                "mean_delta": observed,
                "ci95": ci,
                "p_value": p_value,
            }
            p_records.append((method, metric, p_value))

    # Benjamini-Hochberg correction over all method × metric tests.
    ordered = sorted(p_records, key=lambda row: row[2])
    adjusted: Dict[Tuple[str, str], float] = {}
    running_min = 1.0
    total = len(ordered)
    for reverse_index in range(total - 1, -1, -1):
        method, metric, p_value = ordered[reverse_index]
        rank = reverse_index + 1
        running_min = min(running_min, p_value * total / rank)
        adjusted[(method, metric)] = min(1.0, float(running_min))
    for method, metric, _ in p_records:
        comparisons[method][metric]["p_value_bh"] = adjusted[(method, metric)]

    return {
        "reference_method": reference_method,
        "test": "two-sided paired sign-flip permutation over independent clusters",
        "confidence_interval": "95% percentile paired-cluster bootstrap",
        "cluster_unit": "explicit cluster_id, then source_id, then query_id",
        "multiple_testing_correction": "Benjamini-Hochberg across methods and metrics",
        "comparisons": comparisons,
    }


def _format_baseline_comparison(summary: Mapping[str, Any]) -> str:
    lines = [
        "# Retrieval Baseline Comparison",
        "",
        f"- Task: `{summary['metadata'].get('task', 'synthetic episodic retrieval')}`",
        f"- Seeds: `{summary['metadata'].get('seeds', [])}`",
        f"- Candidate count: `{summary['metadata'].get('candidate_count', summary['metadata'].get('corpus_size', 'n/a'))}`",
        f"- Query count per seed: `{summary['metadata'].get('query_count_per_seed', summary['metadata'].get('corpus_size', 'n/a'))}`",
        f"- Cue protocol: `{summary['metadata'].get('cue_protocol', 'partial SQL cue')}`",
        "",
        "## Retrieval quality",
        "",
        "Recall@K, Precision@K, and MRR are macro-averaged over answerable queries. Precision@K is relevant retrieved candidates divided by K; retrieval accuracy is top-1 correctness (unanswerable queries count as incorrect). No-answer counts and per-query evidence ranks are in the JSON output.",
        "",
        "| Method | R@1 | R@5 | R@10 | P@1 | P@5 | P@10 | MRR | Retrieval accuracy | Queries | Fit sec | Query prep sec | Query ms |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    methods = summary["results"]
    for method, runs in methods.items():
        metrics = []
        for metric in RETRIEVAL_COMPARISON_METRICS:
            per_seed = [float(run["aggregate"][metric]) for run in runs]
            metrics.append(f"{float(np.mean(per_seed)):.3f}")
        query_counts = [int(run["aggregate"]["query_count"]) for run in runs]
        fit_seconds = float(np.mean([run["aggregate"]["fit_seconds"] for run in runs]))
        query_preparation_seconds = float(np.mean([run["aggregate"].get("query_preparation_seconds", 0.0) for run in runs]))
        latency_ms = float(np.mean([run["aggregate"]["latency_ms"] for run in runs]))
        lines.append(
            f"| `{method}` | " + " | ".join(metrics) +
            f" | {int(np.mean(query_counts))} | {fit_seconds:.2f} | {query_preparation_seconds:.2f} | {latency_ms:.2f} |"
        )

    stats = summary.get("statistical_comparisons", {})
    lines.extend([
        "",
        "## Paired significance versus the spiking system",
        "",
        f"Reference: `{stats.get('reference_method', 'spiking_multimodal_memory')}`. "
        f"Test: {stats.get('test', 'paired sign-flip permutation')}; confidence intervals use {stats.get('confidence_interval', 'paired bootstrap')}; p-values are adjusted with {stats.get('multiple_testing_correction', 'Benjamini-Hochberg')}.",
        "",
        "| Method | Metric | Mean delta | 95% CI | p | BH-adjusted p | Paired queries |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: |",
    ])
    for method, metric_results in stats.get("comparisons", {}).items():
        for metric, result in metric_results.items():
            ci = result.get("ci95")
            ci_text = f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "n/a"
            p_value = result.get("p_value")
            p_bh = result.get("p_value_bh")
            p_text = f"{p_value:.4g}" if p_value is not None else "n/a"
            p_bh_text = f"{p_bh:.4g}" if p_bh is not None else "n/a"
            paired_unit_count = result.get("n_paired_clusters", result.get("n_paired_queries", 0))
            lines.append(
                f"| `{method}` | `{metric}` | {result['mean_delta']:.3f} | {ci_text} | "
                f"{p_text} | {p_bh_text} | {paired_unit_count} |"
            )
    lines.append("")
    return "\n".join(lines)


def run_baseline_comparison(corpus_size: int = 64, seeds: Sequence[int] = (0,), cue_fraction: float = 0.4,
                           use_text: bool = True, output_root: Optional[Path] = None,
                           include_semantic: bool = False,
                           hybrid_candidate_top_k: int = 100,
                           neural_retrieval_noise: Optional[Mapping[str, Any]] = None,
                           neural_ca3_neuron_backend: str = "python") -> Dict[str, Any]:
    if int(hybrid_candidate_top_k) <= 0:
        raise ValueError("hybrid_candidate_top_k must be positive")
    raw_noise = dict(neural_retrieval_noise or {})
    noise_config = {
        "input_spike_dropout": float(raw_noise.get("input_spike_dropout", 0.0)),
        "input_spike_jitter_ms": float(raw_noise.get("input_spike_jitter_ms", 0.0)),
        "input_value_noise_std": float(raw_noise.get("input_value_noise_std", 0.0)),
        "noise_seed": int(raw_noise.get("noise_seed", 0)),
    }
    if (not np.isfinite(noise_config["input_spike_dropout"])
            or not 0.0 <= noise_config["input_spike_dropout"] <= 1.0):
        raise ValueError("input_spike_dropout must be in [0, 1]")
    if (not np.isfinite(noise_config["input_spike_jitter_ms"])
            or not np.isfinite(noise_config["input_value_noise_std"])
            or noise_config["input_spike_jitter_ms"] < 0.0
            or noise_config["input_value_noise_std"] < 0.0):
        raise ValueError("neural retrieval timing/value noise must be nonnegative")
    if neural_ca3_neuron_backend not in {"python", "numpy"}:
        raise ValueError("neural_ca3_neuron_backend must be 'python' or 'numpy'")
    # Each seed gets an independently sampled corpus. All methods share that
    # seed's exact corpus and query namespace, preserving paired comparisons.
    corpus_seeds = {int(seed): int(seed) + 42 for seed in seeds}
    episodes_by_seed: Dict[int, List[Any]] = {
        int(seed): list(_iter_corpus(corpus_size, seed=corpus_seeds[int(seed)], use_text=use_text))
        for seed in seeds
    }

    semantic_methods = {SemanticVectorBaseline, HybridSemanticSpikingBaseline}
    baseline_types = [
        baseline for baseline in BASELINES
        if include_semantic or baseline not in semantic_methods
    ]
    all_results: Dict[str, List[Dict[str, Any]]] = {}
    for baseline in baseline_types:
        suite: List[Dict[str, Any]] = []
        for seed in seeds:
            episodes = episodes_by_seed[seed]
            queries = _make_queries(
                episodes,
                cue_fraction=cue_fraction,
                query_namespace=f"corpus{corpus_seeds[int(seed)]}_",
            )
            adapter_kwargs: Optional[Dict[str, Any]] = None
            if baseline in {SpikingMultimodalMemoryBaseline,
                            HybridBM25SpikingBaseline,
                            HybridSemanticSpikingBaseline}:
                adapter_kwargs = dict(noise_config)
                adapter_kwargs["ca3_neuron_backend"] = neural_ca3_neuron_backend
                if baseline in {HybridBM25SpikingBaseline, HybridSemanticSpikingBaseline}:
                    adapter_kwargs["candidate_top_k"] = int(hybrid_candidate_top_k)
            result = evaluate_baseline(
                baseline, episodes, queries, seed=seed, adapter_kwargs=adapter_kwargs
            )
            suite.append({"seed": int(seed), **result})
        all_results[baseline.name] = suite

    summary = {
        "metadata": {
            "corpus_size": int(corpus_size),
            "seeds": [int(seed) for seed in seeds],
            "corpus_seed_policy": "seed + 42; one independent corpus per run seed, shared across methods within seed",
            "corpus_seeds": {str(seed): corpus_seeds[int(seed)] for seed in seeds},
            "cue_fraction": float(cue_fraction),
            "cue_protocol": "partial SQL only; graph and exact text withheld",
            "task": "synthetic episodic retrieval",
            "query_count_per_seed": int(corpus_size),
            "candidate_count": int(corpus_size),
            "methods": [baseline.name for baseline in baseline_types],
            "hybrid_candidate_top_k": int(hybrid_candidate_top_k),
            "neural_retrieval_corruption": noise_config,
            "ca3_neuron_backend": neural_ca3_neuron_backend,
            "corruption_scope": "spiking and spiking-hybrid adapters only; lexical controls receive unchanged cues",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "code_revision": _git_sha(),
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "source_sha256": {
                relative: hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
                for relative in (
                    "benchmark.py",
                    "spiking_multimodal_memory.py",
                    "run_experiments.py",
                    "tools/cue_protocols.py",
                    "tools/retrieval_schema.py",
                )
            },
        },
        "results": all_results,
    }
    summary["statistical_comparisons"] = _paired_query_comparisons(all_results)
    summary["evidence_status"] = assess_evidence_status(summary, minimum_seed_count=3, minimum_candidate_count=1000)
    summary["metadata"]["evidence_status"] = summary["evidence_status"]

    if output_root is not None:
        output_root.mkdir(parents=True, exist_ok=True)
        (output_root / "baseline_comparison.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
        (output_root / "baseline_comparison.md").write_text(_format_baseline_comparison(summary), encoding="utf-8")
    return summary


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, set):
        return sorted(_jsonable(item) for item in value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _git_sha() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
        )
        sha = result.stdout.strip()
        return sha or "unknown"
    except Exception:
        return "unknown"


def _utc_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")


def _jaccard(a: Iterable[int], b: Iterable[int]) -> float:
    sa = set(a)
    sb = set(b)
    union = sa | sb
    if not union:
        return 0.0
    return len(sa & sb) / len(union)


def _threshold_pass(value: bool) -> str:
    return "PASS" if value else "FAIL"


def _dg_bridge_synapses(mem: MultiModalMemory) -> List[DelayedSynapse]:
    synapses: List[DelayedSynapse] = []
    for pre_id, group in mem.ca3.input_synapses.items():
        if str(pre_id).startswith("dg:"):
            synapses.extend(group)
    return synapses


def _dg_bridge_alignment_stats(mem: MultiModalMemory, prepared: Dict[str, Any],
                               duration: float = 10.0) -> Dict[str, Any]:
    """Measure how tightly DG bridge arrivals align on CA3 active neurons."""
    mem.ca3.reset()
    pre_duration = min(10.0, duration)
    mem.ca3.run(pre_duration, prepared["ca3_inputs"], M=0.0)
    ca3_active = mem.ca3.get_active_neurons(threshold=1)

    arrivals: List[float] = []
    for dg_nid, times in prepared.get("dg_spikes", {}).items():
        pre_key = f"dg:{dg_nid}"
        for syn in mem.ca3.input_synapses.get(pre_key, []):
            if syn.post not in ca3_active:
                continue
            arrivals.extend(float(t + syn.delay) for t in times)

    if arrivals:
        target_time = float(np.median(arrivals))
        errors = [abs(arrival - target_time) for arrival in arrivals]
        error_values = list(errors)
        mean_abs_error = float(np.mean(error_values))
        std_abs_error = float(np.std(error_values))
        coincidence = {
            "within_0.5ms": float(np.mean([err <= 0.5 for err in error_values])),
            "within_1.0ms": float(np.mean([err <= 1.0 for err in error_values])),
            "within_2.0ms": float(np.mean([err <= 2.0 for err in error_values])),
        }
    else:
        target_time = 0.0
        errors = []
        mean_abs_error = 0.0
        std_abs_error = 0.0
        coincidence = {"within_0.5ms": 0.0, "within_1.0ms": 0.0, "within_2.0ms": 0.0}

    return {
        "ca3_active": ca3_active,
        "arrival_count": len(arrivals),
        "target_time_ms": target_time,
        "arrival_errors_ms": errors,
        "mean_abs_error_ms": mean_abs_error,
        "std_abs_error_ms": std_abs_error,
        "coincidence": coincidence,
        "passed": mean_abs_error <= 2.0,
    }


def _set_dg_bridge_delay_mode(mem: MultiModalMemory, mode: str, seed: int = 0) -> None:
    synapses = _dg_bridge_synapses(mem)
    if not synapses:
        return

    if mode == "zero":
        for syn in synapses:
            syn.delay = 0.0
        return

    if mode == "random":
        rng = np.random.RandomState(seed)
        delays = np.asarray([syn.delay for syn in synapses], dtype=float)
        if delays.size == 0:
            return
        rng.shuffle(delays)
        for syn, delay in zip(synapses, delays):
            syn.delay = float(delay)
        return

    raise ValueError(f"Unsupported DG bridge delay mode: {mode}")


def _reference_corpus(use_text: bool = True) -> List[Tuple[Dict[str, Any], Tuple[int, str, int], Optional[str]]]:
    corpus = [
        (
            {"age": 30, "salary": 85000, "city": "NYC", "role": "Engineer", "dept": "AI"},
            (0, "WORKS_AT", 1),
            "Alice works at Google" if use_text else None,
        ),
        (
            {"age": 31, "salary": 92000, "city": "NYC", "role": "Manager", "dept": "AI"},
            (0, "MANAGES", 1),
            "Alice manages Bob" if use_text else None,
        ),
        (
            {"age": 32, "salary": 110000, "city": "Seattle", "role": "Engineer", "dept": "Cloud"},
            (1, "FRIENDS_WITH", 2),
            "Bob collaborates with Carol" if use_text else None,
        ),
        (
            {"age": 34, "salary": 180000, "city": "Seattle", "role": "CTO", "dept": "Cloud"},
            (2, "REPORTS_TO", 3),
            "Carol reports to Dave" if use_text else None,
        ),
    ]
    return corpus


def _build_memory(use_text: bool = True, seed: int = 42, consolidate: bool = True,
                  holdout_last: bool = False,
                  holdout_index: Optional[int] = None) -> MultiModalMemory:
    mem = MultiModalMemory(use_text=use_text, seed=seed)
    corpus = _reference_corpus(use_text=use_text)
    target_holdout = len(corpus) - 1 if holdout_last else holdout_index
    for idx, (sql_row, graph_edge, text) in enumerate(corpus):
        mem.encode_episode(
            sql_row,
            graph_edge,
            text=text,
            episode_time=float(idx),
            consolidate=consolidate,
            train_ca1=(target_holdout is None or idx != target_holdout),
        )
    return mem


def evaluate_encoder_reconstructibility() -> Dict[str, Any]:
    sql_row = {"age": 30, "salary": 85000, "city": "NYC", "role": "Engineer", "dept": "AI"}
    sql_enc = SQLEncoder(seed=0)
    sql_spikes = sql_enc.encode(sql_row)
    decoded = sql_enc.decode_row(sql_spikes)

    graph_enc = GraphEncoder(seed=0)
    graph_edge = (0, "WORKS_AT", 1)
    graph_spikes = graph_enc.encode(graph_edge)
    src_code = graph_enc.get_active_neurons(graph_edge[0], "source")
    tgt_code = graph_enc.get_active_neurons(graph_edge[2], "target")
    src_onset = min(t for nid in src_code for t in graph_spikes.get(nid, []))
    tgt_onset = min(t for nid in tgt_code for t in graph_spikes.get(nid, []))
    actual_delay = tgt_onset - src_onset
    expected_delay = graph_enc.RELATION_DELAYS[graph_edge[1]]

    age_error = abs(float(decoded["age"]) - sql_row["age"])
    salary_error = abs(float(decoded["salary"]) - sql_row["salary"])
    category_exact = all(decoded[field] == sql_row[field] for field in ("city", "role", "dept"))
    graph_delay_error = abs(actual_delay - expected_delay)

    passed = (
        age_error < 10.0
        and salary_error < 5000.0
        and category_exact
        and graph_delay_error <= 1.0
    )

    return {
        "sql_row": sql_row,
        "decoded_row": decoded,
        "age_abs_error": float(age_error),
        "salary_abs_error": float(salary_error),
        "category_exact_match": category_exact,
        "graph_edge": graph_edge,
        "graph_expected_delay_ms": float(expected_delay),
        "graph_measured_delay_ms": float(actual_delay),
        "graph_delay_abs_error_ms": float(graph_delay_error),
        "status": "DIAGNOSTIC_ONLY",
        "threshold_result": bool(passed),
    }


def evaluate_end_to_end_sql_reconstruction(seed: int = 42) -> Dict[str, Any]:
    """Measure graph/text→CA3→CA1 SQL fields and exact held-out episode rank."""
    mem, _matrix, heldout = _cera_evaluation(
        seed, include_reconstruction_matrix=False
    )
    if not heldout:
        return {
            "status": "NOT_MEASURED",
            "reason": "no held-out episodes are available",
            "cue_results": {},
        }

    cue_results: Dict[str, Dict[str, Any]] = {}
    for cue in ("graph", "text"):
        age_errors: List[float] = []
        salary_errors: List[float] = []
        categorical_matches: List[float] = []
        exact_row_matches: List[float] = []
        identity_hits: List[float] = []
        identity_ranks: List[float] = []
        for record in heldout:
            cue_args = {"sql_cue": None, "graph_cue": None, "text_cue": None}
            cue_args["graph_cue" if cue == "graph" else "text_cue"] = (
                record.graph_edge if cue == "graph" else record.text
            )
            retrieved = mem.retrieve(**cue_args, duration=50.0)
            predicted_row = mem.sql_enc.decode_row_from_features(
                retrieved.get("sql_reconstruction", {})
            )
            age_errors.append(abs(float(predicted_row["age"]) - float(record.sql_row["age"])))
            salary_errors.append(
                abs(float(predicted_row["salary"]) - float(record.sql_row["salary"]))
            )
            categories = ("city", "role", "dept")
            categorical_matches.append(
                float(np.mean([
                    predicted_row[field] == record.sql_row[field]
                    for field in categories
                ]))
            )
            exact_row_matches.append(
                float(all(predicted_row[field] == record.sql_row[field]
                          for field in mem.sql_enc.FIELDS))
            )
            candidate_scores = np.asarray([
                _jaccard(retrieved.get("ca3_active", set()), candidate.ca3_assembly)
                for candidate in heldout
            ], dtype=float)
            rank_metrics = expected_target_ranking(
                candidate_scores,
                next(
                    index for index, candidate in enumerate(heldout)
                    if candidate.episode_id == record.episode_id
                ),
                silent=not bool(retrieved.get("ca3_active")),
            )
            identity_hits.append(float(rank_metrics["expected_recall_at_1"]))
            identity_ranks.append(float(rank_metrics["expected_rank"]))

        cue_results[cue] = {
            "query_count": int(len(heldout)),
            "age_mae": float(np.mean(age_errors)),
            "salary_mae": float(np.mean(salary_errors)),
            "categorical_field_accuracy": float(np.mean(categorical_matches)),
            "exact_sql_row_accuracy": float(np.mean(exact_row_matches)),
            "exact_episode_recall_at_1": float(np.mean(identity_hits)),
            "mean_exact_episode_rank": float(np.mean(identity_ranks)),
            "evaluation_path": f"{cue} cue→CA3→CA1 SQL feature rates→SQL decoder",
        }
    return {
        "status": "DIAGNOSTIC_ONLY",
        "candidate_episode_count": int(len(heldout)),
        "cue_results": cue_results,
        "note": "The standalone encoder-fidelity diagnostic is not used in these end-to-end scores.",
    }


def evaluate_read_only_dg_control(seed: int = 42) -> Dict[str, Any]:
    """Compare EC-only and read-only DG recall on identical held-out queries."""
    mem, _matrix, heldout = _cera_evaluation(
        seed, include_reconstruction_matrix=False
    )
    if not heldout:
        return {
            "status": "NOT_MEASURED",
            "reason": "no held-out episodes are available",
            "cue_results": {},
        }

    modalities = ["sql", "graph"] + (["text"] if mem.use_text else [])
    rows: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        cue: {"ec_only": [], "ec_plus_read_only_dg": []} for cue in modalities
    }

    def dg_state() -> Dict[str, Any]:
        return {
            "W": mem.dg.W.copy(),
            "last_activity": mem.dg.last_activity.copy(),
            "unit_usage": mem.dg.unit_usage.copy(),
            "winner_adaptation": mem.dg.winner_adaptation.copy(),
            "allocated_units": mem.dg.allocated_units.copy(),
            "recruited_units": mem.dg.recruited_units.copy(),
            "recently_recruited": set(mem.dg._recently_recruited),
        }

    for record in heldout:
        partial_sql = mem._partial_sql_row(record.sql_row, 0.4)
        cue_args: Dict[str, Any] = {
            "sql_cue": record.sql_row if modalities else None,
            "sql_field_mask": list(partial_sql),
            "graph_cue": None,
            "text_cue": None,
        }
        for cue in modalities:
            current_cue = dict(cue_args)
            if cue == "graph":
                current_cue["sql_cue"] = None
                current_cue["sql_field_mask"] = None
                current_cue["graph_cue"] = record.graph_edge
            elif cue == "text":
                current_cue["sql_cue"] = None
                current_cue["sql_field_mask"] = None
                current_cue["text_cue"] = record.text

            target_index = next(
                index for index, candidate in enumerate(heldout)
                if candidate.episode_id == record.episode_id
            )
            for label, use_dg in (
                ("ec_only", False),
                ("ec_plus_read_only_dg", True),
            ):
                before = dg_state()
                retrieved = mem.retrieve(**current_cue, duration=50.0, use_dg=use_dg)
                if use_dg:
                    after = dg_state()
                    if any(
                        not np.array_equal(before[key], after[key])
                        for key in before if isinstance(before[key], np.ndarray)
                    ) or before["recently_recruited"] != after["recently_recruited"]:
                        raise RuntimeError("read-only DG retrieval mutated dictionary state")
                candidate_scores = np.asarray([
                    _jaccard(retrieved.get("ca3_active", set()), candidate.ca3_assembly)
                    for candidate in heldout
                ], dtype=float)
                ranking = expected_target_ranking(
                    candidate_scores,
                    target_index,
                    silent=not bool(retrieved.get("ca3_active")),
                )
                target_score = float(candidate_scores[target_index])
                wrong_scores = np.delete(candidate_scores, target_index)
                rows[cue][label].append({
                    "expected_recall_at_1": float(ranking["expected_recall_at_1"]),
                    "expected_rank": float(ranking["expected_rank"]),
                    "target_margin": target_score - (
                        float(np.max(wrong_scores)) if wrong_scores.size else 0.0
                    ),
                    "top_tie": bool(ranking["top_tie"]),
                    "silent": bool(ranking["silent"]),
                })

    cue_results: Dict[str, Any] = {}
    for cue, conditions in rows.items():
        cue_results[cue] = {}
        for condition, query_rows in conditions.items():
            cue_results[cue][condition] = {
                "query_count": int(len(query_rows)),
                "expected_recall_at_1": float(np.mean([
                    row["expected_recall_at_1"] for row in query_rows
                ])) if query_rows else 0.0,
                "mean_target_margin": float(np.mean([
                    row["target_margin"] for row in query_rows
                ])) if query_rows else 0.0,
                "mean_target_rank": float(np.mean([
                    row["expected_rank"] for row in query_rows
                ])) if query_rows else 0.0,
                "top_tie_count": int(sum(row["top_tie"] for row in query_rows)),
                "silent_query_count": int(sum(row["silent"] for row in query_rows)),
            }
    return {
        "status": "DIAGNOSTIC_ONLY",
        "evaluation_protocol": (
            "identical CA1-held-out cues and candidate episodes; DG read-only mode "
            "uses the query activation for latency coding and asserts dictionary state is unchanged"
        ),
        "candidate_episode_count": int(len(heldout)),
        "cue_results": cue_results,
    }


def evaluate_multimodal_binding(seed: int = 42) -> Dict[str, Any]:
    mem = _build_memory(use_text=True, seed=seed, consolidate=True)
    target = mem.episode_records[0]
    partial_sql = mem._partial_sql_row(target.sql_row, 0.4)
    control_sql = {"age": 58, "salary": 12500, "city": "Austin", "role": "Analyst", "dept": "Ops"}

    learned = mem.retrieve(sql_cue=partial_sql, duration=50.0)
    control = mem.retrieve(sql_cue=control_sql, duration=50.0)

    target_overlap = _jaccard(learned["ca3_active"], target.ca3_assembly)
    control_overlap = _jaccard(control["ca3_active"], target.ca3_assembly)
    activation_delta = len(learned["ca3_active"]) - len(control["ca3_active"])
    overlap_delta = target_overlap - control_overlap
    graph_metrics = mem.compute_graph_retrieval_accuracy(learned, target.graph_edge)

    passed = activation_delta > 2

    return {
        "target_episode_id": target.episode_id,
        "partial_sql_cue": partial_sql,
        "control_sql_cue": control_sql,
        "learned_ca3_active": len(learned["ca3_active"]),
        "control_ca3_active": len(control["ca3_active"]),
        "activation_delta": int(activation_delta),
        "target_overlap": float(target_overlap),
        "control_overlap": float(control_overlap),
        "overlap_delta": float(overlap_delta),
        "relation_prediction": learned["relation_prediction"],
        "relation_confidence": float(learned["relation_confidence"]),
        "graph_metrics": graph_metrics,
        "status": "DIAGNOSTIC_ONLY",
        "threshold_result": bool(passed),
    }


def evaluate_engram_stability(repeats: int = 10, seed: int = 42) -> Dict[str, Any]:
    mem = MultiModalMemory(use_text=True, seed=seed)
    sql_row, graph_edge, text = _reference_corpus(use_text=True)[0]

    assemblies: List[set[int]] = []
    for i in range(repeats):
        result = mem.encode_episode(
            sql_row,
            graph_edge,
            text=text,
            episode_time=float(i),
            consolidate=True,
        )
        assemblies.append(set(result["ca3_active"]))

    reference = assemblies[0]
    jaccards = [_jaccard(reference, assembly) for assembly in assemblies]
    sizes = [len(assembly) for assembly in assemblies]
    mean_jaccard = float(np.mean(jaccards)) if jaccards else 0.0
    std_jaccard = float(np.std(jaccards)) if jaccards else 0.0
    size_variance = float(np.var(sizes)) if sizes else 0.0
    cv = float(std_jaccard / mean_jaccard) if mean_jaccard > 1e-9 else 0.0

    return {
        "repeats": repeats,
        "mean_jaccard": mean_jaccard,
        "std_jaccard": std_jaccard,
        "coefficient_of_variation": cv,
        "engram_size_variance": size_variance,
        "mean_size": float(np.mean(sizes)) if sizes else 0.0,
        "status": "DIAGNOSTIC_ONLY",
    }


def evaluate_pattern_separation(seed: int = 42, pair_count: int = 8) -> Dict[str, Any]:
    """Compare near-duplicate input, DG, CA3, and CA1 representations.

    Seeded numeric pairs differ slightly in age and salary while preserving
    categorical fields and the graph edge. An exact repeat of the first member
    provides a within-pair control. This is a synthetic mechanism diagnostic,
    not evidence of general pattern separation.
    """
    rng = np.random.RandomState(seed + 1301)
    cities = ("NYC", "Seattle", "Austin", "Boston", "Denver", "Miami")
    count = max(2, int(pair_count))
    rows: List[Dict[str, float]] = []
    input_jaccards: List[float] = []
    dg_jaccards: List[float] = []
    ca3_jaccards: List[float] = []
    ca1_cosines: List[float] = []
    duplicate_ca3_jaccards: List[float] = []
    pair_metrics: List[Dict[str, Any]] = []

    def cosine(a: np.ndarray, b: np.ndarray) -> float:
        denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
        return float(np.dot(a, b) / denominator) if denominator > 1e-12 else 0.0

    for pair_index in range(count):
        memory = MultiModalMemory(
            use_text=False,
            seed=seed + pair_index,
            ca3_exc=96,
            ca3_inh=24,
            ca3_recurrent_scale=0.25,
            dg_output_dim=256,
            ca1_train_epochs=1,
            ca1_relation_lr=0.0,
        )
        first = {
            "age": int(rng.randint(25, 66)),
            "salary": int(rng.randint(55_000, 170_001)),
            "city": cities[pair_index % len(cities)],
            "role": f"role_{pair_index}",
            "dept": f"dept_{pair_index % 4}",
        }
        second = dict(first)
        second["age"] = int(np.clip(first["age"] + rng.choice((-3, -2, -1, 1, 2, 3)), 20, 80))
        second["salary"] = int(max(1, first["salary"] + rng.choice((-2500, -1500, 1500, 2500))))
        edge = (pair_index, "WORKS_AT", pair_index + 100)

        def input_support(row: Mapping[str, Any]) -> set[int]:
            sql = memory.sql_enc.encode(dict(row))
            graph = memory.graph_enc.encode(edge)
            return (
                set(memory._spikes_to_counts(sql, memory.sql_enc.TOTAL).nonzero()[0].tolist())
                | {
                    memory.sql_enc.TOTAL + int(neuron)
                    for neuron in memory._spikes_to_counts(graph, memory.graph_enc.TOTAL).nonzero()[0]
                }
            )

        result_a = memory.encode_episode(first, edge, consolidate=False)
        result_b = memory.encode_episode(second, edge, consolidate=False)
        result_duplicate = memory.encode_episode(first, edge, consolidate=False)
        input_overlap = _jaccard(input_support(first), input_support(second))
        dg_overlap = _jaccard(result_a.get("dg_active", set()), result_b.get("dg_active", set()))
        ca3_overlap = _jaccard(result_a.get("ca3_active", set()), result_b.get("ca3_active", set()))
        duplicate_overlap = _jaccard(
            result_a.get("ca3_active", set()), result_duplicate.get("ca3_active", set())
        )
        ca1_a = memory.ca1.decode(result_a.get("ca3_spikes", {}), 60.0)
        ca1_b = memory.ca1.decode(result_b.get("ca3_spikes", {}), 60.0)
        ca1_similarity = cosine(ca1_a, ca1_b)
        input_jaccards.append(input_overlap)
        dg_jaccards.append(dg_overlap)
        ca3_jaccards.append(ca3_overlap)
        ca1_cosines.append(ca1_similarity)
        duplicate_ca3_jaccards.append(duplicate_overlap)
        rows.append({
            "input_jaccard": input_overlap,
            "dg_jaccard": dg_overlap,
            "ca3_jaccard": ca3_overlap,
            "ca1_cosine": ca1_similarity,
            "exact_duplicate_ca3_jaccard": duplicate_overlap,
        })
        pair_metrics.append({"pair_index": pair_index, **rows[-1]})

    separation_gains = [
        1.0 - (dg / input) if input > 1e-9 else 0.0
        for input, dg in zip(input_jaccards, dg_jaccards)
    ]
    ca3_separation_gains = [
        1.0 - (ca3 / input) if input > 1e-9 else 0.0
        for input, ca3 in zip(input_jaccards, ca3_jaccards)
    ]
    return {
        "pair_count": count,
        "input_jaccard_mean": float(np.mean(input_jaccards)) if input_jaccards else 0.0,
        "dg_jaccard_mean": float(np.mean(dg_jaccards)) if dg_jaccards else 0.0,
        "ca3_jaccard_mean": float(np.mean(ca3_jaccards)) if ca3_jaccards else 0.0,
        "ca1_cosine_mean": float(np.mean(ca1_cosines)) if ca1_cosines else 0.0,
        "exact_duplicate_ca3_jaccard_mean": float(np.mean(duplicate_ca3_jaccards)) if duplicate_ca3_jaccards else 0.0,
        "separation_gain_mean": float(np.mean(separation_gains)) if separation_gains else 0.0,
        "ca3_separation_gain_mean": float(np.mean(ca3_separation_gains)) if ca3_separation_gains else 0.0,
        "per_pair": pair_metrics,
        "status": "DIAGNOSTIC_ONLY",
        "protocol": "seeded near-duplicate SQL pairs with identical graph cue; compare raw support, DG winners, CA3 assembly, and CA1 readout; exact repeated input control",
    }


def evaluate_dg_recruitment(seed: int = 42, pattern_count: int = 12) -> Dict[str, Any]:
    """Compare fixed dictionary learning with unused-unit DG recruitment."""
    input_dim = 180
    output_dim = 256
    sparsity = 0.04
    cluster_count = max(2, int(np.ceil(max(2, pattern_count) / 3)))
    rng = np.random.RandomState(seed + 2309)
    anchors: List[np.ndarray] = []
    for _ in range(cluster_count):
        anchor = np.zeros(input_dim, dtype=float)
        anchor[rng.choice(input_dim, size=24, replace=False)] = 1.0
        anchors.append(anchor)
    patterns: List[np.ndarray] = []
    cluster_ids: List[int] = []
    for pattern_index in range(max(4, int(pattern_count))):
        cluster_id = pattern_index % cluster_count
        variant = anchors[cluster_id].copy()
        replace_count = 3 + (pattern_index % 3)
        active = np.flatnonzero(variant > 0.0)
        remove = rng.choice(active, size=min(replace_count, len(active)), replace=False)
        variant[remove] = 0.0
        add = rng.choice(np.flatnonzero(variant == 0.0), size=replace_count, replace=False)
        variant[add] = 1.0
        patterns.append(variant / max(1e-9, float(np.linalg.norm(variant))))
        cluster_ids.append(cluster_id)

    modes: Dict[str, Dict[str, Any]] = {}
    for name, recruit in (("fixed_dictionary", False), ("recruit_unused_units", True)):
        dg = DentateGyrus(
            input_dim=input_dim,
            output_dim=output_dim,
            target_sparsity=sparsity,
            seed=seed + 31,
            recruit_unseen=recruit,
            recruitment_similarity_threshold=0.55,
        )
        stored_codes: List[set[int]] = []
        read_only_match: List[bool] = []
        for pattern in patterns:
            code = dg.encode(pattern, update_state=True)
            dg.update(pattern, code)
            stored_codes.append(set(code))
            recalled = dg.encode(pattern, update_state=False)
            read_only_match.append(recalled == code)

        pairwise = [
            _jaccard(stored_codes[left], stored_codes[right])
            for left in range(len(stored_codes))
            for right in range(left + 1, len(stored_codes))
        ]
        within_cluster = [
            _jaccard(stored_codes[left], stored_codes[right])
            for left in range(len(stored_codes))
            for right in range(left + 1, len(stored_codes))
            if cluster_ids[left] == cluster_ids[right]
        ]
        between_cluster = [
            _jaccard(stored_codes[left], stored_codes[right])
            for left in range(len(stored_codes))
            for right in range(left + 1, len(stored_codes))
            if cluster_ids[left] != cluster_ids[right]
        ]
        modes[name] = {
            "pattern_count": len(patterns),
            "unique_codes": len({tuple(sorted(code)) for code in stored_codes}),
            "allocated_units": int(np.count_nonzero(dg.allocated_units)),
            "recruited_units": int(np.count_nonzero(dg.recruited_units)),
            "read_only_exact_code_match_rate": float(np.mean(read_only_match)) if read_only_match else 0.0,
            "mean_pairwise_code_jaccard": float(np.mean(pairwise)) if pairwise else 0.0,
            "mean_within_cluster_jaccard": float(np.mean(within_cluster)) if within_cluster else 0.0,
            "mean_between_cluster_jaccard": float(np.mean(between_cluster)) if between_cluster else 0.0,
        }

    return {
        "status": "DIAGNOSTIC_ONLY",
        "modes": modes,
        "protocol": "seeded clustered sparse vectors; fixed dictionary versus opt-in unused-unit recruitment; read-only re-encoding and within/between cluster code overlap; synthetic mechanism diagnostic",
    }


def evaluate_synaptic_kernel() -> Dict[str, Any]:
    """Characterize the delayed synapse's normalized bi-exponential PSC."""
    weight = 0.7
    delay_ms = 2.0
    tau_rise_ms = 0.8
    tau_decay_ms = 3.0
    sample_step_ms = 0.05
    synapse = DelayedSynapse(
        pre="input",
        post=0,
        weight=weight,
        delay=delay_ms,
        tau_syn=tau_decay_ms,
        tau_rise=tau_rise_ms,
        gain=1.0,
    )
    synapse.add_spike(0.0)
    times = np.arange(0.0, 20.0 + sample_step_ms / 2.0, sample_step_ms)
    current = np.asarray([synapse.current(float(time_ms)) for time_ms in times], dtype=float)
    arrival_index = int(np.argmin(np.abs(times - delay_ms)))
    peak_index = int(np.argmax(current))
    expected_peak_offset = (
        tau_rise_ms * tau_decay_ms / (tau_decay_ms - tau_rise_ms)
        * float(np.log(tau_decay_ms / tau_rise_ms))
    )
    inhibitory = DelayedSynapse(
        pre="input",
        post=0,
        weight=-weight,
        delay=delay_ms,
        tau_syn=tau_decay_ms,
        tau_rise=tau_rise_ms,
        gain=1.0,
    )
    inhibitory.add_spike(0.0)
    inhibitory_current = [inhibitory.current(float(time_ms)) for time_ms in times]
    return {
        "status": "DIAGNOSTIC_ONLY",
        "event_weight": weight,
        "arrival_time_ms": delay_ms,
        "current_at_arrival": float(current[arrival_index]),
        "first_post_arrival_current": float(current[arrival_index + 1]),
        "peak_current": float(current[peak_index]),
        "peak_time_ms": float(times[peak_index]),
        "expected_peak_time_ms": float(delay_ms + expected_peak_offset),
        "peak_to_weight_ratio": float(current[peak_index] / weight),
        "inhibitory_sign_preserved": bool(min(inhibitory_current) < 0.0),
        "protocol": "sample excitatory and inhibitory delayed events through the peak-normalized difference-of-exponentials current kernel; mechanism diagnostic, not biological validation",
    }


def evaluate_conductance_synapse() -> Dict[str, Any]:
    """Check voltage driving-force and reversal behavior of the optional mode."""
    def response(weight: float, voltage_mv: float, conductance: bool) -> float:
        synapse = DelayedSynapse(
            pre="input",
            post=0,
            weight=weight,
            delay=2.0,
            tau_syn=3.0,
            tau_rise=0.8,
            gain=1.0,
            conductance_based=conductance,
        )
        synapse.add_spike(0.0)
        synapse.current(0.0)
        synapse.current(2.0)
        return float(synapse.current(5.45, membrane_voltage_mv=voltage_mv))

    excitatory_rest = response(0.7, -70.0, True)
    excitatory_reversal = response(0.7, 0.0, True)
    inhibitory_rest = response(-0.7, -70.0, True)
    inhibitory_reversal = response(-0.7, -80.0, True)
    inhibitory_below_reversal = response(-0.7, -90.0, True)
    current_at_minus_60 = response(0.7, -60.0, False)
    current_at_minus_90 = response(0.7, -90.0, False)
    return {
        "status": "DIAGNOSTIC_ONLY",
        "excitatory_current_at_rest": excitatory_rest,
        "excitatory_current_at_reversal": excitatory_reversal,
        "inhibitory_current_at_rest": inhibitory_rest,
        "inhibitory_current_at_reversal": inhibitory_reversal,
        "inhibitory_current_below_reversal": inhibitory_below_reversal,
        "current_mode_voltage_invariant": bool(
            np.isclose(current_at_minus_60, current_at_minus_90)
        ),
        "conductance_mode_voltage_dependent": bool(
            not np.isclose(excitatory_rest, response(0.7, -60.0, True))
        ),
        "expected_signs_and_reversal": bool(
            excitatory_rest > 0.0
            and np.isclose(excitatory_reversal, 0.0, atol=1e-10)
            and inhibitory_rest < 0.0
            and np.isclose(inhibitory_reversal, 0.0, atol=1e-10)
            and inhibitory_below_reversal > 0.0
        ),
        "protocol": "same delayed bi-exponential event evaluated at rest/reversal voltages; current-based mode is voltage-invariant; conductance mode changes sign around reversal potential; analytic diagnostic only",
    }


def evaluate_polychronous_binding(seed: int = 42) -> Dict[str, Any]:
    mem = _build_memory(use_text=True, seed=seed, consolidate=True)
    sql_row, graph_edge, text = _reference_corpus(use_text=True)[0]
    prepared = mem._prepare_modalities(sql_row, graph_edge, text, duration=10.0)
    structured = _dg_bridge_alignment_stats(mem, prepared, duration=10.0)

    mem_zero = _build_memory(use_text=True, seed=seed, consolidate=True)
    prepared_zero = mem_zero._prepare_modalities(sql_row, graph_edge, text, duration=10.0)
    _set_dg_bridge_delay_mode(mem_zero, "zero")
    zero_delay = _dg_bridge_alignment_stats(mem_zero, prepared_zero, duration=10.0)

    mem_rand = _build_memory(use_text=True, seed=seed, consolidate=True)
    prepared_rand = mem_rand._prepare_modalities(sql_row, graph_edge, text, duration=10.0)
    _set_dg_bridge_delay_mode(mem_rand, "random", seed=seed)
    random_delay = _dg_bridge_alignment_stats(mem_rand, prepared_rand, duration=10.0)

    structured_error = float(structured["mean_abs_error_ms"])
    zero_error = float(zero_delay["mean_abs_error_ms"])
    random_error = float(random_delay["mean_abs_error_ms"])
    coincidence = structured["coincidence"]

    return {
        "mean_abs_error_ms": structured_error,
        "structured_mean_abs_error_ms": structured_error,
        "zero_delay_mean_abs_error_ms": zero_error,
        "random_delay_mean_abs_error_ms": random_error,
        "arrival_count": int(structured["arrival_count"]),
        "structured_arrival_count": int(structured["arrival_count"]),
        "target_time_ms": float(structured["target_time_ms"]),
        "arrival_errors_ms": structured["arrival_errors_ms"],
        "std_abs_error_ms": float(structured["std_abs_error_ms"]),
        "coincidence": coincidence,
        "gain_vs_zero": float(zero_error / max(1e-9, structured_error)),
        "gain_vs_random": float(random_error / max(1e-9, structured_error)),
        "status": "NOT_VALIDATED",
        "pass_criterion": "functional cue recall under learned versus shuffled delays; arrival spread alone is not a binding test",
    }


def evaluate_stdp_causality(trials: int = 64, seed: int = 42) -> Dict[str, Any]:
    rng = np.random.RandomState(seed)

    def delta_w(delay: float, pre_times: Sequence[float], post_time: float,
                use_traces: bool) -> float:
        syn = DelayedSynapse(
            pre="p", post=0, weight=0.5, delay=delay,
            use_eligibility_traces=use_traces,
        )
        before = syn.w
        if use_traces:
            events = [(float(t), "pre") for t in pre_times] + [(float(post_time), "post")]
            for event_time, kind in sorted(events, key=lambda event: (event[0], event[1] == "pre")):
                if kind == "pre":
                    syn.add_spike(event_time, M=1.0)
                else:
                    syn.stdp_update(event_time, [], M=1.0)
            syn._advance_eligibility(max([float(post_time)] + [float(t) + delay for t in pre_times]) + 1.0, M=1.0)
        else:
            for event_time in sorted(float(t) for t in pre_times):
                syn.add_spike(event_time)
            syn.stdp_update(float(post_time), list(pre_times), M=1.0)
        return float(syn.w - before)

    outcomes: Dict[str, Dict[str, List[float]]] = {
        mode: {name: [] for name in ("real", "shuffled", "zero_delay", "random_delay")}
        for mode in ("eligibility_traces", "arrival_time_pairwise")
    }

    for _ in range(trials):
        base = float(rng.uniform(0.0, 2.0))
        pre_times = [base, base + 3.0, base + 6.0]
        real_post = pre_times[-1] + 2.0 + float(rng.uniform(0.0, 0.75))
        # The shuffled post precedes the first delayed arrival.
        shuffled_post = pre_times[0] + 1.0
        zero_post = real_post
        random_delay = float(rng.uniform(0.0, 6.0))
        random_post = real_post
        for mode, use_traces in (("eligibility_traces", True), ("arrival_time_pairwise", False)):
            outcomes[mode]["real"].append(delta_w(2.0, pre_times, real_post, use_traces))
            outcomes[mode]["shuffled"].append(delta_w(2.0, pre_times, shuffled_post, use_traces))
            outcomes[mode]["zero_delay"].append(delta_w(0.0, pre_times, zero_post, use_traces))
            outcomes[mode]["random_delay"].append(delta_w(random_delay, pre_times, random_post, use_traces))

    mode_means = {
        mode: {condition: float(np.mean(values)) for condition, values in conditions.items()}
        for mode, conditions in outcomes.items()
    }
    primary = mode_means["eligibility_traces"]
    criteria = SPEC_THRESHOLDS["stdp_causality"]
    passed = all(
        values["real"] - values["shuffled"] > criteria["minimum_real_minus_shuffled"]
        and abs(values["real"] - values["zero_delay"]) > criteria["minimum_absolute_real_vs_zero_delay"]
        for values in mode_means.values()
    )

    return {
        "trials": trials,
        "real_mean_delta_w": primary["real"],
        "shuffled_mean_delta_w": primary["shuffled"],
        "zero_delay_mean_delta_w": primary["zero_delay"],
        "random_delay_mean_delta_w": primary["random_delay"],
        "real_minus_shuffled": primary["real"] - primary["shuffled"],
        "real_minus_zero_delay": primary["real"] - primary["zero_delay"],
        "real_minus_random": primary["real"] - primary["random_delay"],
        "per_mode_mean_delta_w": mode_means,
        "passed": bool(passed),
        "thresholds": criteria,
        "pass_criterion": "both trace and pairwise STDP have real > shuffled and a nonzero zero-delay difference",
    }


def _target_reconstruction_score(mem: MultiModalMemory, retrieved: Dict, record, target: str) -> float:
    """Score one output modality against the target episode's stable engram key."""
    targets = mem.episode_targets.get(record.engram_id, {}) if record.engram_id is not None else {}
    if target == "graph":
        return float(mem.compute_graph_retrieval_accuracy(retrieved, record.graph_edge).get("edge_accuracy", 0.0))
    if target == "sql":
        support = targets.get("sql_support")
        reconstruction = retrieved.get("sql_reconstruction", {})
        if support is None or not reconstruction:
            return 0.0
        support_idx = {int(i) for i, value in enumerate(support) if value > 0}
        if not support_idx:
            return 0.0
        ranked = sorted(reconstruction, key=lambda idx: reconstruction[idx], reverse=True)
        predicted = set(int(i) for i in ranked[:len(support_idx)])
        return float(len(predicted & support_idx) / len(support_idx))
    if target == "text":
        support = targets.get("text_support")
        reconstruction = retrieved.get("text_reconstruction", {})
        if support is None or len(support) == 0:
            return 0.0
        return aligned_cosine_similarity(
            reconstruction, support, offset=mem.ca1.text_offset
        )
    return 0.0


def _cera_evaluation(seed: int = 42, episode_count: int = 12,
                     heldout_count: int = 6,
                     include_reconstruction_matrix: bool = True
                     ) -> Tuple[MultiModalMemory, Dict[str, Dict[str, List[float]]], List[Any]]:
    """Evaluate cross-modal readout on several CA1-held-out synthetic events."""
    count = max(8, int(episode_count))
    holdout_n = min(max(2, int(heldout_count)), count - 2)
    rng = np.random.RandomState(seed + 1907)
    cities = ("NYC", "Seattle", "Austin", "Boston", "Denver", "Miami", "Chicago", "Dallas")
    relations = ("WORKS_AT", "MANAGES", "REPORTS_TO", "FRIENDS_WITH")
    corpus = []
    for index in range(count):
        name = f"Person{index:02d}"
        organization = f"Org{index % 9:02d}"
        role = f"Role{index % 7:02d}"
        city = cities[index % len(cities)]
        row = {
            "age": int(rng.randint(22, 61)),
            "salary": int(rng.randint(42_000, 190_001)),
            "city": city,
            "role": role,
            "dept": f"Dept{index % 6:02d}",
        }
        relation = relations[index % len(relations)]
        edge = (index, relation, index + 1)
        text = f"{name} has role {role} at {organization} in {city}."
        corpus.append((row, edge, text))

    mem = MultiModalMemory(
        use_text=True,
        seed=seed,
        ca3_exc=128,
        ca3_inh=32,
        dg_output_dim=384,
        ca1_train_epochs=2,
        ca1_relation_probe_fractions=(0.5,),
        ca1_relation_train_cue_fraction=0.4,
    )
    first_heldout = count - holdout_n
    for idx, (sql_row, graph_edge, text) in enumerate(corpus):
        mem.encode_episode(
            sql_row,
            graph_edge,
            text=text,
            episode_time=float(idx),
            consolidate=False,
            train_ca1=idx < first_heldout,
        )
    modalities = ["sql", "graph"] + (["text"] if mem.use_text else [])
    records = list(mem.episode_records)
    heldout = records[first_heldout:]
    matrix = {cue: {target: [] for target in modalities if target != cue} for cue in modalities}
    if not include_reconstruction_matrix:
        return mem, matrix, heldout
    for record in heldout:
        for cue in modalities:
            cue_args = {"sql_cue": None, "graph_cue": None, "text_cue": None}
            if cue == "sql":
                cue_args["sql_cue"] = record.sql_row
            elif cue == "graph":
                cue_args["graph_cue"] = record.graph_edge
            else:
                cue_args["text_cue"] = record.text
            retrieved = mem.retrieve(**cue_args, duration=50.0)
            for target in matrix[cue]:
                matrix[cue][target].append(_target_reconstruction_score(mem, retrieved, record, target))
    return mem, matrix, heldout


def evaluate_cera(
    seed: int = 42,
    *,
    _prepared: Optional[Tuple[MultiModalMemory, Dict[str, Dict[str, List[float]]], List[Any]]] = None,
) -> Dict[str, Any]:
    """Held-out cross-modal reconstruction scores using stable engram IDs."""
    mem, matrix, heldout = (
        _prepared if _prepared is not None
        else _cera_evaluation(seed)
    )
    out = {
        cue: {target: float(np.mean(values)) if values else 0.0 for target, values in targets.items()}
        for cue, targets in matrix.items()
    }
    return {
        "cera_matrix": out,
        "evaluation_protocol": (
            "last six synthetic episodes held out from CA1 target and relation-head learning; "
            "all held-out episodes remain stored in CA3 and are evaluated separately before averaging"
        ),
        "heldout_episode_count": len(heldout),
        "training_episode_count": len(mem.episode_records) - len(heldout),
        "candidate_episode_count": len(mem.episode_records),
        "heldout_episode_ids": [int(record.episode_id) for record in heldout],
        "status": "DIAGNOSTIC_ONLY",
        "encoder_manifest": mem.encoder_manifest(),
    }


def evaluate_binding_index(
    seed: int = 42,
    *,
    _prepared: Optional[Tuple[MultiModalMemory, Dict[str, Dict[str, List[float]]], List[Any]]] = None,
) -> Dict[str, Any]:
    """Rank each held-out target against other held-out episode targets."""
    mem, matrix, heldout = (
        _prepared if _prepared is not None
        else _cera_evaluation(seed, include_reconstruction_matrix=False)
    )
    modalities = ["sql", "graph"] + (["text"] if mem.use_text else [])
    correct: Dict[str, List[float]] = {
        f"{cue}->{target}": []
        for cue in modalities for target in modalities if cue != target
    }
    shuffled: Dict[str, List[float]] = {key: [] for key in correct}
    margins: Dict[str, List[float]] = {key: [] for key in correct}
    top1: Dict[str, List[float]] = {key: [] for key in correct}
    ranks: Dict[str, List[float]] = {key: [] for key in correct}
    ties: Dict[str, int] = {key: 0 for key in correct}
    silent_queries: Dict[str, int] = {key: 0 for key in correct}
    control_targets: Dict[str, List[List[int]]] = {key: [] for key in correct}
    for record in heldout:
        for cue in modalities:
            cue_args = {"sql_cue": None, "graph_cue": None, "text_cue": None}
            if cue == "sql":
                cue_args["sql_cue"] = record.sql_row
            elif cue == "graph":
                cue_args["graph_cue"] = record.graph_edge
            else:
                cue_args["text_cue"] = record.text
            retrieved = mem.retrieve(**cue_args, duration=50.0)
            for target in modalities:
                if target == cue:
                    continue
                key = f"{cue}->{target}"
                candidate_scores = [
                    _target_reconstruction_score(mem, retrieved, candidate, target)
                    for candidate in heldout
                ]
                target_index = next(
                    index for index, candidate in enumerate(heldout)
                    if candidate.episode_id == record.episode_id
                )
                ranking = expected_target_ranking(
                    np.asarray(candidate_scores),
                    target_index,
                    silent=not bool(retrieved.get("ca3_active")),
                )
                impostor_scores = [
                    score for index, score in enumerate(candidate_scores)
                    if index != target_index
                ]
                target_score = float(candidate_scores[target_index])
                correct[key].append(target_score)
                shuffled[key].extend(impostor_scores)
                margins[key].append(
                    target_score - (max(impostor_scores) if impostor_scores else 0.0)
                )
                top1[key].append(float(ranking["expected_recall_at_1"]))
                ranks[key].append(float(ranking["expected_rank"]))
                ties[key] += int(ranking["top_tie"])
                silent_queries[key] += int(ranking["silent"])
                control_targets[key].append([
                    int(candidate.episode_id)
                    for index, candidate in enumerate(heldout)
                    if index != target_index
                ])

    index: Dict[str, float] = {}
    delta: Dict[str, float] = {}
    correct_means: Dict[str, float] = {}
    shuffled_means: Dict[str, float] = {}
    rank_metrics: Dict[str, Dict[str, Any]] = {}
    for key in correct:
        c = float(np.mean(correct[key])) if correct[key] else 0.0
        s = float(np.mean(shuffled[key])) if shuffled[key] else 0.0
        correct_means[key] = c
        shuffled_means[key] = s
        index[key] = c / max(s, 1e-6)
        delta[key] = c - s
        rank_metrics[key] = {
            "exact_episode_recall_at_1": float(np.mean(top1[key])) if top1[key] else 0.0,
            "mean_target_rank": float(np.mean(ranks[key])) if ranks[key] else 0.0,
            "mean_target_margin": float(np.mean(margins[key])) if margins[key] else 0.0,
            "top_tie_count": int(ties[key]),
            "silent_query_count": int(silent_queries[key]),
            "query_count": int(len(top1[key])),
        }
    return {
        "binding_index": index,
        "correct_binding_score": correct_means,
        "shuffled_control_score": shuffled_means,
        "binding_delta": delta,
        "episode_ranking": rank_metrics,
        "evaluation_protocol": (
            "each held-out cue is ranked against all other CA1-held-out episode targets; "
            "held-out identity and training exposure are matched"
        ),
        "training_episode_count": len(mem.episode_records) - len(heldout),
        "heldout_episode_count": len(heldout),
        "heldout_episode_ids": [int(record.episode_id) for record in heldout],
        "control_target_episode_ids": control_targets,
        "status": "DIAGNOSTIC_ONLY",
    }


def evaluate_cera_multiseed(
    seeds: Sequence[int] = (42, 43, 44),
    bootstrap_samples: int = 2000,
) -> Dict[str, Any]:
    """Aggregate synthetic CERA and binding diagnostics across independent seeds.

    Intervals are bootstrapped over seed-level means. They are intentionally
    labeled diagnostic: three synthetic seeds are not a public benchmark or a
    substitute for query-level uncertainty and external replication.
    """
    normalized_seeds = [int(seed) for seed in seeds]
    if len(normalized_seeds) < 2:
        raise ValueError("CERA multi-seed aggregation requires at least two seeds")
    if len(set(normalized_seeds)) != len(normalized_seeds):
        raise ValueError("CERA multi-seed aggregation requires unique seeds")
    if int(bootstrap_samples) <= 0:
        raise ValueError("bootstrap_samples must be positive")

    seed_results: List[Dict[str, Any]] = []
    metric_values: Dict[str, List[float]] = {}

    def collect(prefix: str, values: Mapping[str, Any]) -> None:
        for key, value in values.items():
            metric_values.setdefault(f"{prefix}/{key}", []).append(float(value))

    for seed in normalized_seeds:
        prepared = _cera_evaluation(seed)
        cera = evaluate_cera(seed, _prepared=prepared)
        binding = evaluate_binding_index(seed, _prepared=prepared)
        seed_results.append({"seed": seed, "cera": cera, "binding_index": binding})
        for cue, targets in cera.get("cera_matrix", {}).items():
            collect(f"cera/{cue}", targets)
        for field in (
            "binding_index", "correct_binding_score", "shuffled_control_score", "binding_delta"
        ):
            collect(f"binding/{field}", binding.get(field, {}))
        for direction, metrics in binding.get("episode_ranking", {}).items():
            collect(f"binding/episode_ranking/{direction}", metrics)

    rng = np.random.RandomState(sum(normalized_seeds) + 9109)
    summaries: Dict[str, Any] = {}
    for metric_name, values in sorted(metric_values.items()):
        vector = np.asarray(values, dtype=float)
        if len(vector) != len(normalized_seeds):
            raise RuntimeError(
                f"Metric {metric_name!r} is missing one or more seed results "
                f"({len(vector)} values for {len(normalized_seeds)} seeds)"
            )
        boot_indices = rng.randint(0, len(vector), size=(int(bootstrap_samples), len(vector)))
        boot_means = vector[boot_indices].mean(axis=1)
        summaries[metric_name] = {
            "per_seed": [
                {"seed": int(seed), "value": float(value)}
                for seed, value in zip(normalized_seeds, vector)
            ],
            "mean": float(vector.mean()),
            "sample_std": float(vector.std(ddof=1)),
            "bootstrap_ci95": [float(value) for value in np.quantile(boot_means, [0.025, 0.975])],
            "n_seeds": int(len(vector)),
        }
    return {
        "status": "DIAGNOSTIC_ONLY",
        "seeds": normalized_seeds,
        "bootstrap_samples": int(bootstrap_samples),
        "seed_results": seed_results,
        "metrics": summaries,
        "interval_interpretation": (
            "percentile bootstrap over independent seed-level means; small seed counts are unstable, "
            "and intervals are not query-level confidence intervals or evidence of benchmark superiority"
        ),
        "evaluation_protocol": (
            "each seed independently constructs the same-size synthetic multimodal corpus, "
            "holds out the final three episodes from CA1 target/relation-head learning, and "
            "scores cross-modal readout plus cue-preserving shuffled-target binding controls"
        ),
    }


def evaluate_temporal_relation_decoding(seed: int = 42) -> Dict[str, Any]:
    """Compare held-out CA3 relation decoding with a spike-time shuffle.

    The shuffle preserves each neuron's spike count while reallocating event
    times across active CA3 cells, so it tests whether temporal structure adds
    information beyond population rate. Four fold scores are mechanism
    diagnostics only; they are not a benchmark-level significance claim.
    """
    corpus = _reference_corpus(use_text=True)
    fold_rows: List[Dict[str, Any]] = []
    for fold, (_, graph_edge, _) in enumerate(corpus):
        mem = _build_memory(use_text=True, seed=seed, consolidate=True, holdout_index=fold)
        record = mem.episode_records[fold]
        retrieved = mem.retrieve(graph_cue=graph_edge, duration=50.0)
        spikes = retrieved.get("ca3_spikes", {})
        real_prediction, real_confidence = mem.ca1.decode_relation(
            spikes, float(retrieved.get("duration", 50.0)), timing_only=True,
        )

        active_ids = sorted(int(nid) for nid, times in spikes.items() if times)
        pooled_times = [float(time_value) for nid in active_ids for time_value in spikes[nid]]
        rng = np.random.RandomState(seed + 1000 + fold)
        rng.shuffle(pooled_times)
        shuffled_spikes: Dict[int, List[float]] = {}
        cursor = 0
        for nid in active_ids:
            count = len(spikes[nid])
            shuffled_spikes[nid] = pooled_times[cursor:cursor + count]
            cursor += count
        shuffled_prediction, shuffled_confidence = mem.ca1.decode_relation(
            shuffled_spikes, float(retrieved.get("duration", 50.0)), timing_only=True,
        )
        target_relation = str(record.graph_edge[1])
        fold_rows.append({
            "heldout_episode_id": int(record.episode_id),
            "target_relation": target_relation,
            "timing_prediction": real_prediction,
            "timing_confidence": float(real_confidence),
            "timing_correct": bool(real_prediction == target_relation),
            "shuffled_prediction": shuffled_prediction,
            "shuffled_confidence": float(shuffled_confidence),
            "shuffled_correct": bool(shuffled_prediction == target_relation),
        })

    real_accuracy = float(np.mean([row["timing_correct"] for row in fold_rows])) if fold_rows else 0.0
    shuffled_accuracy = float(np.mean([row["shuffled_correct"] for row in fold_rows])) if fold_rows else 0.0
    return {
        "folds": fold_rows,
        "fold_count": len(fold_rows),
        "timing_accuracy": real_accuracy,
        "rate_preserving_time_shuffle_accuracy": shuffled_accuracy,
        "accuracy_delta": real_accuracy - shuffled_accuracy,
        "status": "DIAGNOSTIC_ONLY",
        "protocol": "leave-one-episode-out CA1 relation readout; global spike-time shuffle preserves per-neuron rates",
    }


def evaluate_temporal_context(seed: int = 42, episode_count: int = 8) -> Dict[str, Any]:
    """Probe whether a preceding-event context state cues the next CA3 trace.

    This is a small synthetic mechanism diagnostic. In addition to next-event
    cueing, it simulates short context-driven recall sequences and reports a
    lag-CRP curve against shuffled context-to-episode assignments. It is not a
    human-memory benchmark or evidence for a biological TCM implementation.
    """
    count = max(4, int(episode_count))
    memory = MultiModalMemory(
        use_text=False,
        seed=seed,
        ca3_exc=96,
        ca3_inh=24,
        ca3_recurrent_scale=0.25,
        dg_output_dim=256,
        ca1_train_epochs=1,
        ca1_relation_lr=0.0,
        enable_temporal_context=True,
    )
    cities = ("NYC", "Seattle", "Austin", "Boston", "Denver")
    relations = ("WORKS_AT", "MANAGES", "REPORTS_TO", "FRIENDS_WITH")
    for index in range(count):
        row = {
            "age": 24 + (index * 5) % 54,
            "salary": 48_000 + index * 13_000,
            "city": cities[index % len(cities)],
            "role": f"role_{index}",
            "dept": f"dept_{index % 5}",
        }
        edge = (index, relations[index % len(relations)], index + 1)
        memory.encode_episode(row, edge, consolidate=False)

    records = memory.episode_records
    if len(records) < 2 or any(record.temporal_context_after is None for record in records):
        return {
            "status": "DIAGNOSTIC_ONLY",
            "error": "temporal context snapshots unavailable",
            "query_count": 0,
        }

    cue_states = [np.asarray(record.temporal_context_after) for record in records[:-1]]
    shuffled_states = [state.copy() for state in cue_states]
    np.random.RandomState(seed + 1).shuffle(shuffled_states)

    def rank_context(state: np.ndarray) -> Tuple[List[int], Dict[str, Any]]:
        retrieved = memory.retrieve(
            duration=50.0,
            temporal_context_state=state,
        )
        scores = [
            _jaccard(retrieved.get("ca3_active", set()), record.ca3_assembly)
            for record in records
        ]
        ranking = sorted(range(len(scores)), key=lambda idx: (-scores[idx], idx))
        return ranking, retrieved

    sequential_rows: List[Dict[str, Any]] = []
    shuffled_rows: List[Dict[str, Any]] = []
    for query_index, target_index in enumerate(range(1, len(records))):
        ranking, _ = rank_context(cue_states[query_index])
        shuffled_ranking, _ = rank_context(shuffled_states[query_index])
        target_rank = ranking.index(target_index) + 1
        shuffled_rank = shuffled_ranking.index(target_index) + 1
        sequential_rows.append({
            "cue_episode_index": target_index - 1,
            "target_episode_index": target_index,
            "predicted_episode_index": ranking[0],
            "rank": target_rank,
            "lag": ranking[0] - (target_index - 1),
        })
        shuffled_rows.append({
            "cue_episode_index": target_index - 1,
            "target_episode_index": target_index,
            "predicted_episode_index": shuffled_ranking[0],
            "rank": shuffled_rank,
            "lag": shuffled_ranking[0] - (target_index - 1),
        })

    def summarize(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        ranks = [int(row["rank"]) for row in rows]
        lags = [int(row["lag"]) for row in rows]
        lag_counts: Dict[str, int] = {}
        for lag in lags:
            lag_counts[str(lag)] = lag_counts.get(str(lag), 0) + 1
        return {
            "recall_at_1": float(np.mean([rank == 1 for rank in ranks])) if ranks else 0.0,
            "mrr": float(np.mean([1.0 / rank for rank in ranks])) if ranks else 0.0,
            "mean_absolute_next-item_lag_error": float(np.mean([abs(lag - 1) for lag in lags])) if lags else 0.0,
            "top1_lag_counts": lag_counts,
        }

    sequential = summarize(sequential_rows)
    shuffled = summarize(shuffled_rows)

    def free_recall(context_by_episode: Sequence[np.ndarray]) -> Dict[str, Any]:
        transitions: List[Dict[str, int]] = []
        sequences: List[List[int]] = []
        start_indices = sorted({0, len(records) // 2})
        for start_index in start_indices:
            recalled = [start_index]
            while len(recalled) < len(records):
                current_index = recalled[-1]
                retrieved = memory.retrieve(
                    duration=50.0,
                    temporal_context_state=context_by_episode[current_index],
                )
                active = retrieved.get("ca3_active", set())
                eligible = [index for index in range(len(records)) if index not in recalled]
                if not eligible:
                    break
                scored = [
                    (float(_jaccard(active, records[index].ca3_assembly)), index)
                    for index in eligible
                ]
                best_score = max((score for score, _ in scored), default=0.0)
                # Zero-overlap ties carry no identity evidence. Stop instead
                # of converting insertion order into a false recall sequence.
                if best_score <= 0.0:
                    break
                next_index = min(index for score, index in scored if score == best_score)
                transitions.append({
                    "from_episode_index": int(current_index),
                    "to_episode_index": int(next_index),
                    "lag": int(next_index - current_index),
                    "eligible_count": int(len(eligible)),
                })
                recalled.append(next_index)
            sequences.append(recalled)

        observed: Dict[int, int] = {}
        opportunities: Dict[int, int] = {}
        for sequence in sequences:
            recalled = {sequence[0]} if sequence else set()
            for position, current_index in enumerate(sequence[:-1]):
                remaining = [index for index in range(len(records)) if index not in recalled]
                for candidate_index in remaining:
                    lag = int(candidate_index - current_index)
                    opportunities[lag] = opportunities.get(lag, 0) + 1
                next_index = sequence[position + 1]
                lag = int(next_index - current_index)
                observed[lag] = observed.get(lag, 0) + 1
                recalled.add(next_index)

        lag_crp = {
            str(lag): {
                "observed_transitions": int(observed.get(lag, 0)),
                "available_transitions": int(opportunities.get(lag, 0)),
                "probability": float(observed.get(lag, 0) / opportunities[lag]),
            }
            for lag in sorted(opportunities)
            if opportunities[lag] > 0
        }
        return {
            "start_indices": start_indices,
            "sequences": sequences,
            "transition_count": len(transitions),
            "mean_absolute_lag": float(np.mean([abs(row["lag"]) for row in transitions])) if transitions else None,
            "adjacent_transition_rate": float(np.mean([abs(row["lag"]) == 1 for row in transitions])) if transitions else None,
            "lag_crp": lag_crp,
            "transitions": transitions,
        }

    # Use one context vector per stored event. The control permutes which event
    # receives each vector while preserving the vectors and their magnitudes.
    all_contexts = [np.asarray(record.temporal_context_after, dtype=float) for record in records]
    sequential_free_recall = free_recall(all_contexts)
    shuffled_contexts = [state.copy() for state in all_contexts]
    np.random.RandomState(seed + 2).shuffle(shuffled_contexts)
    shuffled_free_recall = free_recall(shuffled_contexts)
    return {
        "status": "DIAGNOSTIC_ONLY",
        "query_count": len(sequential_rows),
        "candidate_count": len(records),
        "sequential_context": sequential,
        "shuffled_context_control": shuffled,
        "mrr_delta": sequential["mrr"] - shuffled["mrr"],
        "sequential_queries": sequential_rows,
        "shuffled_queries": shuffled_rows,
        "free_recall": sequential_free_recall,
        "shuffled_free_recall_control": shuffled_free_recall,
        "free_recall_adjacent_transition_delta": (
            sequential_free_recall["adjacent_transition_rate"]
            - shuffled_free_recall["adjacent_transition_rate"]
            if sequential_free_recall["adjacent_transition_rate"] is not None
            and shuffled_free_recall["adjacent_transition_rate"] is not None else None
        ),
        "protocol": "preceding-event context snapshot; context-only CA3 cue; episode-assembly Jaccard ranking; sequential and shuffled context-to-episode free-recall lag-CRP diagnostic",
    }


def evaluate_theta_phase_gating(seed: int = 42, episode_count: int = 6) -> Dict[str, Any]:
    """Mechanism diagnostic for phase-gated encode and wrong-phase retrieval."""
    count = max(4, int(episode_count))
    memory = MultiModalMemory(
        use_text=False,
        seed=seed,
        ca3_exc=96,
        ca3_inh=24,
        ca3_recurrent_scale=0.25,
        dg_output_dim=256,
        ca1_train_epochs=1,
        ca1_relation_lr=0.0,
        enable_theta_gating=True,
        enable_theta_oscillator=True,
        theta_frequency_hz=8.0,
        encode_theta_phase=0.0,
        retrieve_theta_phase=float(np.pi),
    )
    cities = ("NYC", "Seattle", "Austin", "Boston", "Denver", "Miami")
    relations = ("WORKS_AT", "MANAGES", "REPORTS_TO", "FRIENDS_WITH")
    for index in range(count):
        memory.encode_episode(
            {
                "age": 22 + (index * 7) % 48,
                "salary": 42_000 + index * 17_000,
                "city": cities[index % len(cities)],
                "role": f"phase_role_{index}",
                "dept": f"phase_dept_{index % 4}",
            },
            (index, relations[index % len(relations)], index + 1),
            consolidate=False,
        )

    rows: List[Dict[str, Any]] = []
    for target_index, record in enumerate(memory.episode_records):
        cue = memory._partial_sql_row(record.sql_row, 0.4)
        for condition, phase in (("correct_phase", float(np.pi)), ("wrong_phase", 0.0)):
            retrieved = memory.retrieve(
                sql_cue=cue,
                duration=50.0,
                theta_phase=phase,
            )
            scores = [
                _jaccard(retrieved.get("ca3_active", set()), candidate.ca3_assembly)
                for candidate in memory.episode_records
            ]
            ranking = sorted(range(len(scores)), key=lambda idx: (-scores[idx], idx))
            rows.append({
                "target_episode_index": target_index,
                "phase_condition": condition,
                "target_jaccard": float(scores[target_index]),
                "target_rank": int(ranking.index(target_index) + 1),
                "top1_episode_index": int(ranking[0]),
                "ca3_spike_events": int(retrieved.get("activity_stats", {}).get("ca3_spike_events", 0)),
                "theta_cue_gain": float(retrieved.get("activity_stats", {}).get("theta_cue_gain", 1.0)),
                "theta_oscillator_enabled": bool(
                    retrieved.get("activity_stats", {}).get("theta_oscillator_enabled", False)
                ),
                "theta_frequency_hz": retrieved.get("activity_stats", {}).get("theta_frequency_hz"),
            })

    correct_rows = [row for row in rows if row["phase_condition"] == "correct_phase"]
    wrong_rows = [row for row in rows if row["phase_condition"] == "wrong_phase"]
    correct_jaccard = [float(row["target_jaccard"]) for row in correct_rows]
    wrong_jaccard = [float(row["target_jaccard"]) for row in wrong_rows]
    return {
        "status": "DIAGNOSTIC_ONLY",
        "query_count": count,
        "correct_phase_mean_target_jaccard": float(np.mean(correct_jaccard)) if correct_jaccard else 0.0,
        "wrong_phase_mean_target_jaccard": float(np.mean(wrong_jaccard)) if wrong_jaccard else 0.0,
        "mean_target_jaccard_delta": (
            float(np.mean(correct_jaccard) - np.mean(wrong_jaccard))
            if correct_jaccard and wrong_jaccard else 0.0
        ),
        "correct_phase_recall_at_1": float(np.mean([row["target_rank"] == 1 for row in correct_rows])) if correct_rows else 0.0,
        "wrong_phase_recall_at_1": float(np.mean([row["target_rank"] == 1 for row in wrong_rows])) if wrong_rows else 0.0,
        "per_query": rows,
        "protocol": "continuous 8 Hz CA3 theta phase oscillator with complementary encode/retrieve gates; partial-SQL retrieval at retrieve-favored versus encode-favored initial phases; CA3-assembly Jaccard ranking; synthetic mechanism diagnostic only",
    }


def evaluate_attractor_signatures(seed: int = 42, episode_count: int = 6,
                                  morph_steps: int = 9,
                                  cue_replicates: int = 2) -> Dict[str, Any]:
    """Record synthetic morph, partial-cue completion, and mixed-cue basins.

    These measurements are mechanistic diagnostics only. They do not establish
    attractor behavior until the generated curves are inspected and replicated
    on held-out/public tasks with appropriate controls.
    """
    count = max(4, int(episode_count))
    memory = MultiModalMemory(
        use_text=False,
        seed=seed,
        ca3_exc=96,
        ca3_inh=24,
        ca3_recurrent_scale=0.25,
        dg_output_dim=256,
        ca1_train_epochs=1,
        ca1_relation_lr=0.0,
    )
    corpus = list(_iter_corpus(count, seed=seed + 3209, use_text=False))
    for index, episode in enumerate(corpus):
        memory.encode_episode(
            dict(episode.sql_row),
            episode.graph_edge,
            episode_time=float(index),
            consolidate=False,
        )
    records = list(memory.episode_records)
    record_position_by_id = {
        int(record.episode_id): position for position, record in enumerate(records)
    }

    def cosine(a: np.ndarray, b: np.ndarray) -> float:
        a = np.asarray(a, dtype=float).reshape(-1)
        b = np.asarray(b, dtype=float).reshape(-1)
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        return float(np.dot(a, b) / denom) if denom > 1e-12 else 0.0

    def tie_aware_rank(scores: Sequence[float], target_index: int) -> Dict[str, Any]:
        """Return an average rank and expected reciprocal rank under random tie order."""
        target_score = float(scores[target_index])
        better_count = sum(float(score) > target_score + 1e-12 for score in scores)
        tied_count = sum(abs(float(score) - target_score) <= 1e-12 for score in scores)
        first_rank = better_count + 1
        average_rank = better_count + (tied_count + 1) / 2.0
        expected_rr = (
            sum(1.0 / rank for rank in range(first_rank, first_rank + tied_count)) / tied_count
            if tied_count else 0.0
        )
        max_score = max((float(score) for score in scores), default=float("-inf"))
        max_ties = sum(abs(float(score) - max_score) <= 1e-12 for score in scores)
        return {
            "average_rank": float(average_rank),
            "expected_reciprocal_rank": float(expected_rr),
            "unique_top1": bool(better_count == 0 and tied_count == 1),
            "top_tie_size": int(max_ties),
        }

    left = dict(records[0].sql_row)
    left_age = float(left.get("age", 40))
    right_age = float(records[1].sql_row.get("age", left_age))
    if abs(right_age - left_age) < 1e-9:
        right_age = 75.0 if left_age < 50.0 else 25.0
    morph_count = max(3, int(morph_steps))
    morph_rows: List[Dict[str, Any]] = []
    morph_inputs: List[np.ndarray] = []
    morph_dg: List[set[int]] = []
    morph_ca3: List[set[int]] = []
    morph_ca1: List[np.ndarray] = []
    for alpha in np.linspace(0.0, 1.0, morph_count):
        row = dict(left)
        row["age"] = float((1.0 - alpha) * left_age + alpha * right_age)
        encoded = memory.sql_enc.encode(row)
        vector = memory._spikes_to_counts(encoded, memory.sql_enc.TOTAL)
        ec_vector = np.concatenate([
            vector,
            np.zeros(memory.graph_enc.TOTAL + memory.ec.n_text, dtype=float),
        ])
        dg_code = memory.dg.encode(
            ec_vector / (float(np.linalg.norm(ec_vector)) + 1e-9),
            update_state=False,
        )
        retrieved = memory.retrieve(sql_cue=row, duration=50.0)
        readout = memory.ca1.decode(
            retrieved.get("ca3_spikes", {}),
            float(retrieved.get("duration", 50.0)),
        )
        morph_inputs.append(vector)
        morph_dg.append(set(dg_code))
        morph_ca3.append(set(retrieved.get("ca3_active", set())))
        morph_ca1.append(readout)
        morph_rows.append({
            "alpha": float(alpha),
            "age": float(row["age"]),
            "dg_active_count": len(dg_code),
            "ca3_active_count": len(morph_ca3[-1]),
        })

    morph_similarity: List[Dict[str, Any]] = []
    for index in range(1, morph_count):
        morph_similarity.append({
            "left_alpha": float((index - 1) / (morph_count - 1)),
            "right_alpha": float(index / (morph_count - 1)),
            "input_cosine": cosine(morph_inputs[index - 1], morph_inputs[index]),
            "dg_jaccard": _jaccard(morph_dg[index - 1], morph_dg[index]),
            "ca3_jaccard": _jaccard(morph_ca3[index - 1], morph_ca3[index]),
            "ca1_cosine": cosine(morph_ca1[index - 1], morph_ca1[index]),
        })

    completion: Dict[str, List[Dict[str, Any]]] = {str(fraction): [] for fraction in (0.2, 0.4, 0.6, 0.8)}
    for record in records:
        full_vector = memory._spikes_to_counts(
            memory.sql_enc.encode(record.sql_row), memory.sql_enc.TOTAL
        )
        for fraction_index, fraction in enumerate((0.2, 0.4, 0.6, 0.8)):
            for replicate in range(max(1, int(cue_replicates))):
                local_seed = seed + 7919 * (int(record.episode_id) + 1) + 101 * fraction_index + replicate
                partial = memory._partial_sql_row(
                    record.sql_row, fraction,
                    rng=np.random.RandomState(local_seed),
                )
                cue_vector = memory._spikes_to_counts(
                    memory.sql_enc.encode(partial), memory.sql_enc.TOTAL
                )
                retrieved = memory.retrieve(sql_cue=partial, duration=50.0)
                scores = [
                    _jaccard(retrieved.get("ca3_active", set()), candidate.ca3_assembly)
                    for candidate in records
                ]
                target_position = record_position_by_id[int(record.episode_id)]
                rank = tie_aware_rank(scores, target_position)
                top_position = int(np.argmax(np.asarray(scores, dtype=float))) if scores else -1
                completion[str(fraction)].append({
                    "target_episode_id": int(record.episode_id),
                    "replicate": int(replicate),
                    "input_cosine_to_full": cosine(cue_vector, full_vector),
                    "target_ca3_jaccard": float(scores[target_position]),
                    "target_rank": rank["average_rank"],
                    "expected_reciprocal_rank": rank["expected_reciprocal_rank"],
                    "target_unique_top1": rank["unique_top1"],
                    "top1_tie_size": rank["top_tie_size"],
                    "top1_episode_id": (
                        int(records[top_position].episode_id)
                        if top_position >= 0 and rank["top_tie_size"] == 1 else None
                    ),
                })

    basin_rows: List[Dict[str, Any]] = []
    fields = list(memory.sql_enc.FIELDS)
    pair_count = min(3, len(records) - 1)
    for target_index in range(pair_count):
        target = records[target_index]
        distractor = records[target_index + 1]
        for target_field_count in range(len(fields) + 1):
            target_fields = set(fields[:target_field_count])
            cue = {
                field: (target.sql_row if field in target_fields else distractor.sql_row).get(field)
                for field in fields
                if (target.sql_row if field in target_fields else distractor.sql_row).get(field) is not None
            }
            retrieved = memory.retrieve(sql_cue=cue, duration=50.0)
            scores = [
                _jaccard(retrieved.get("ca3_active", set()), candidate.ca3_assembly)
                for candidate in records
            ]
            target_position = record_position_by_id[int(target.episode_id)]
            distractor_position = record_position_by_id[int(distractor.episode_id)]
            target_rank = tie_aware_rank(scores, target_position)
            top_position = int(np.argmax(np.asarray(scores, dtype=float))) if scores else -1
            basin_rows.append({
                "target_episode_id": int(target.episode_id),
                "distractor_episode_id": int(distractor.episode_id),
                "target_field_count": int(target_field_count),
                "field_count": len(fields),
                "target_field_fraction": float(target_field_count / max(1, len(fields))),
                "target_ca3_jaccard": float(scores[target_position]),
                "distractor_ca3_jaccard": float(scores[distractor_position]),
                "target_average_rank": target_rank["average_rank"],
                "target_expected_reciprocal_rank": target_rank["expected_reciprocal_rank"],
                "top1_tie_size": target_rank["top_tie_size"],
                "top1_episode_id": (
                    int(records[top_position].episode_id)
                    if top_position >= 0 and target_rank["top_tie_size"] == 1 else None
                ),
                "top1_is_target": bool(target_rank["unique_top1"]),
            })

    completion_summary = {
        fraction: {
            "query_count": len(rows),
            "mean_target_ca3_jaccard": float(np.mean([row["target_ca3_jaccard"] for row in rows])) if rows else 0.0,
            "recall_at_1": float(np.mean([row["target_unique_top1"] for row in rows])) if rows else 0.0,
            "mrr": float(np.mean([row["expected_reciprocal_rank"] for row in rows])) if rows else 0.0,
        }
        for fraction, rows in completion.items()
    }
    return {
        "status": "DIAGNOSTIC_ONLY",
        "candidate_episode_count": len(records),
        "morph_step_count": morph_count,
        "morph_points": morph_rows,
        "adjacent_morph_similarities": morph_similarity,
        "partial_cue_completion": completion_summary,
        "partial_cue_queries": completion,
        "mixed_cue_basin_map": basin_rows,
        "mixed_cue_target_top1_rate": float(np.mean([row["top1_is_target"] for row in basin_rows])) if basin_rows else 0.0,
        "query_count": morph_count + sum(len(rows) for rows in completion.values()) + len(basin_rows),
        "protocol": "seeded synthetic numeric morph with input/DG/CA3/CA1 similarity; partial SQL field-subset completion; mixed target/distractor cue basin map; CA3 assembly Jaccard ranking with tie-aware ranks; diagnostic only",
    }


def evaluate_retrieval_noise(seed: int = 42, episode_count: int = 8) -> Dict[str, Any]:
    """Measure CA3 cue retrieval under seeded value, deletion, and timing noise."""
    count = max(4, int(episode_count))
    memory = MultiModalMemory(
        use_text=False,
        seed=seed,
        ca3_exc=96,
        ca3_inh=24,
        ca3_recurrent_scale=0.25,
        dg_output_dim=256,
        ca1_train_epochs=1,
        ca1_relation_lr=0.0,
    )
    cities = ("NYC", "Seattle", "Austin", "Boston", "Denver", "Miami", "Chicago", "Dallas")
    relations = ("WORKS_AT", "MANAGES", "REPORTS_TO", "FRIENDS_WITH")
    for index in range(count):
        memory.encode_episode(
            {
                "age": 21 + (index * 9) % 52,
                "salary": 39_000 + index * 19_000,
                "city": cities[index % len(cities)],
                "role": f"noise_role_{index}",
                "dept": f"noise_dept_{index % 5}",
            },
            (index, relations[index % len(relations)], index + 1),
            consolidate=False,
        )

    conditions = {
        "clean": {},
        "value_noise_5pct": {"input_value_noise_std": 0.05},
        "spike_dropout_25pct": {"input_spike_dropout": 0.25},
        "spike_jitter_1ms": {"input_spike_jitter_ms": 1.0},
    }
    condition_rows: Dict[str, List[Dict[str, Any]]] = {name: [] for name in conditions}
    records = memory.episode_records
    for target_index, record in enumerate(records):
        cue = memory._partial_sql_row(record.sql_row, 0.4)
        for condition_index, (condition, noise_kwargs) in enumerate(conditions.items()):
            retrieved = memory.retrieve(
                sql_cue=cue,
                duration=50.0,
                noise_seed=seed + target_index * 101 + condition_index,
                **noise_kwargs,
            )
            scores = [
                _jaccard(retrieved.get("ca3_active", set()), candidate.ca3_assembly)
                for candidate in records
            ]
            ranking = sorted(range(len(scores)), key=lambda idx: (-scores[idx], idx))
            condition_rows[condition].append({
                "target_episode_index": target_index,
                "target_jaccard": float(scores[target_index]),
                "target_rank": int(ranking.index(target_index) + 1),
                "top1_episode_index": int(ranking[0]),
                "ca3_spike_events": int(retrieved.get("activity_stats", {}).get("ca3_spike_events", 0)),
            })

    condition_summary = {}
    for condition, rows in condition_rows.items():
        condition_summary[condition] = {
            "recall_at_1": float(np.mean([row["target_rank"] == 1 for row in rows])) if rows else 0.0,
            "mrr": float(np.mean([1.0 / row["target_rank"] for row in rows])) if rows else 0.0,
            "mean_target_jaccard": float(np.mean([row["target_jaccard"] for row in rows])) if rows else 0.0,
            "mean_ca3_spike_events": float(np.mean([row["ca3_spike_events"] for row in rows])) if rows else 0.0,
            "query_count": len(rows),
            "per_query": rows,
        }
    return {
        "status": "DIAGNOSTIC_ONLY",
        "query_count": count,
        "candidate_count": len(records),
        "conditions": condition_summary,
        "protocol": "partial SQL cue retrieval; fixed candidate set; seeded relative numeric-value noise, input spike deletion, and Gaussian timing jitter; episode-assembly Jaccard ranking",
    }


def evaluate_reentrant_refinement(seed: int = 42, episode_count: int = 8) -> Dict[str, Any]:
    """Compare one-shot retrieval with CA1-readout reinstatement into CA3."""
    count = max(4, int(episode_count))
    memory = MultiModalMemory(
        use_text=False,
        seed=seed,
        ca3_exc=96,
        ca3_inh=24,
        ca3_recurrent_scale=0.25,
        dg_output_dim=256,
        ca1_train_epochs=2,
        ca1_relation_lr=0.0,
    )
    cities = ("NYC", "Seattle", "Austin", "Boston", "Denver", "Miami", "Chicago", "Dallas")
    relations = ("WORKS_AT", "MANAGES", "REPORTS_TO", "FRIENDS_WITH")
    for index in range(count):
        memory.encode_episode(
            {
                "age": 23 + (index * 11) % 49,
                "salary": 44_000 + index * 15_000,
                "city": cities[index % len(cities)],
                "role": f"reentrant_role_{index}",
                "dept": f"reentrant_dept_{index % 5}",
            },
            (index, relations[index % len(relations)], index + 1),
            consolidate=False,
        )

    rows: Dict[str, List[Dict[str, Any]]] = {"one_shot": [], "ca1_reentrant": []}
    records = memory.episode_records
    for target_index, record in enumerate(records):
        cue = memory._partial_sql_row(record.sql_row, 0.4)
        for condition, iterations in (("one_shot", 0), ("ca1_reentrant", 1)):
            retrieved = memory.retrieve(
                sql_cue=cue,
                duration=50.0,
                reentrant_iterations=iterations,
                reentrant_top_k=12,
            )
            scores = [
                _jaccard(retrieved.get("ca3_active", set()), candidate.ca3_assembly)
                for candidate in records
            ]
            ranking = sorted(range(len(scores)), key=lambda idx: (-scores[idx], idx))
            rows[condition].append({
                "target_episode_index": target_index,
                "target_rank": int(ranking.index(target_index) + 1),
                "target_jaccard": float(scores[target_index]),
                "top1_episode_index": int(ranking[0]),
                "iterations_completed": int(retrieved.get("reentrant_iterations_completed", 0)),
            })

    conditions = {}
    for condition, query_rows in rows.items():
        ranks = [int(row["target_rank"]) for row in query_rows]
        conditions[condition] = {
            "recall_at_1": float(np.mean([rank == 1 for rank in ranks])) if ranks else 0.0,
            "mrr": float(np.mean([1.0 / rank for rank in ranks])) if ranks else 0.0,
            "mean_target_jaccard": float(np.mean([row["target_jaccard"] for row in query_rows])) if query_rows else 0.0,
            "query_count": len(query_rows),
            "mean_iterations_completed": float(np.mean([row["iterations_completed"] for row in query_rows])) if query_rows else 0.0,
            "per_query": query_rows,
        }
    return {
        "status": "DIAGNOSTIC_ONLY",
        "query_count": count,
        "candidate_count": len(records),
        "conditions": conditions,
        "protocol": "matched partial-SQL queries; sparse CA1 output is converted to EC reinstatement spikes; one re-entrant CA3 pass versus one-shot baseline; no source-record replay",
    }


def evaluate_polychronous_groups(seed: int = 42) -> Dict[str, Any]:
    """Count observed delayed recurrent input groups against a shuffled-delay control."""
    sql_row, graph_edge, text = _reference_corpus(use_text=True)[0]
    mem = MultiModalMemory(use_text=True, seed=seed, ca1_relation_lr=0.0)
    prepared = mem._prepare_modalities(sql_row, graph_edge, text, duration=10.0, update_novelty=False)
    mem.encode_episode(
        sql_row, graph_edge, text=text, consolidate=False,
        _prepared=prepared, train_ca1=False,
    )
    structured_groups = mem.ca3.detect_polychronous_groups()
    structured_active = len(mem.ca3.get_active_neurons())

    recurrent = [syn for syn in mem.ca3.synapses
                 if syn.pre.isdigit() and int(syn.pre) < mem.ca3.n_e and syn.post < mem.ca3.n_e]
    delays = np.asarray([syn.delay for syn in recurrent], dtype=float)
    shuffled = np.random.RandomState(seed + 1).permutation(delays)
    for syn, delay in zip(recurrent, shuffled):
        syn.delay = float(delay)

    mem.ca3.reset()
    mem.ca3.run(10.0, prepared["ca3_inputs"], M=0.0)
    mem.ca3.run(50.0, {}, M=0.0)
    shuffled_groups = mem.ca3.detect_polychronous_groups()
    shuffled_active = len(mem.ca3.get_active_neurons())
    return {
        "structured_group_count": len(structured_groups),
        "shuffled_delay_group_count": len(shuffled_groups),
        "structured_active_excitatory_cells": structured_active,
        "shuffled_delay_active_excitatory_cells": shuffled_active,
        "structured_group_examples": structured_groups[:20],
        "shuffled_group_examples": shuffled_groups[:20],
        "recurrent_synapse_count": len(recurrent),
        "status": "DIAGNOSTIC_ONLY",
        "protocol": "exact CA3 recorded spikes; recurrent arrival coincidence within 2 ms; same weights and permuted recurrent delays",
    }


def evaluate_rate_matched_delay_jitter(seed: int = 42, episode_count: int = 8) -> Dict[str, Any]:
    """Probe graph recall under EC→CA3 delay jitter with input event rate held fixed.

    The control and jitter conditions reuse each graph cue, trained memory,
    weights, and presynaptic event count. Only the delays on graph EC→CA3
    synapses change. This is a synthetic mechanism diagnostic, not public
    robustness evidence or a biological timing model.
    """
    count = max(4, int(episode_count))
    relations = ("WORKS_AT", "MANAGES", "REPORTS_TO", "FRIENDS_WITH")
    memory = MultiModalMemory(
        use_text=False,
        seed=seed,
        ca3_exc=128,
        ca3_inh=32,
        ca3_recurrent_scale=0.35,
        dg_output_dim=384,
        ca1_train_epochs=2,
        ca1_relation_lr=0.06,
        ca1_relation_bins=12,
    )
    for index in range(count):
        row = {
            "age": 23 + (index * 7) % 55,
            "salary": 45_000 + index * 11_000,
            "city": f"delay_city_{index % 5}",
            "role": f"delay_role_{index}",
            "dept": f"delay_dept_{index % 4}",
        }
        relation = relations[index % len(relations)]
        memory.encode_episode(row, (index, relation, index + 1), consolidate=False)

    graph_synapses = [
        syn for syn in memory.ca3.synapses if str(syn.pre).startswith("ec_graph:")
    ]
    original_delays = np.asarray([float(syn.delay) for syn in graph_synapses], dtype=float)
    if not graph_synapses:
        return {
            "status": "DIAGNOSTIC_ONLY",
            "error": "no graph EC→CA3 synapses were constructed",
            "query_count": 0,
        }

    conditions: Dict[str, Any] = {}
    jitter_levels = (0.0, 0.5, 1.0, 2.0)
    records = memory.episode_records
    for level_index, jitter_sd_ms in enumerate(jitter_levels):
        rng = np.random.RandomState(seed + 71 + level_index)
        perturbed = (
            original_delays.copy()
            if jitter_sd_ms == 0.0
            else np.maximum(0.05, original_delays + rng.normal(0.0, jitter_sd_ms, size=len(graph_synapses)))
        )
        for synapse, delay in zip(graph_synapses, perturbed):
            synapse.delay = float(delay)

        query_rows: List[Dict[str, Any]] = []
        for target_index, record in enumerate(records):
            retrieved = memory.retrieve(
                graph_cue=record.graph_edge,
                duration=50.0,
                noise_seed=seed + target_index * 101 + level_index,
            )
            active = retrieved.get("ca3_active", set())
            scores = [
                float(_jaccard(active, candidate.ca3_assembly))
                for candidate in records
            ]
            target_score = scores[target_index]
            greater = sum(score > target_score for score in scores)
            equal = sum(score == target_score for score in scores)
            target_rank = float(greater + (equal + 1.0) / 2.0)
            relation_prediction, relation_confidence = memory.ca1.decode_relation(
                retrieved.get("ca3_spikes", {}),
                float(retrieved.get("duration", 50.0)),
                timing_only=True,
            )
            activity = retrieved.get("activity_stats", {})
            query_rows.append({
                "query_id": str(target_index),
                "target_relation": str(record.graph_edge[1]),
                "predicted_relation": relation_prediction,
                "relation_confidence": float(relation_confidence),
                "relation_correct": bool(relation_prediction == str(record.graph_edge[1])),
                "target_jaccard": float(target_score),
                "target_rank_midpoint": target_rank,
                "target_unique_top1": bool(equal == 1 and greater == 0),
                "input_spike_events": int(activity.get("input_spike_events", 0)),
                "input_synapse_deliveries": int(activity.get("input_synapse_deliveries", 0)),
                "ca3_spike_events": int(activity.get("ca3_spike_events", 0)),
            })
        conditions[f"delay_jitter_sd_{jitter_sd_ms:g}ms"] = {
            "delay_jitter_sd_ms": float(jitter_sd_ms),
            "query_count": len(query_rows),
            "relation_accuracy": float(np.mean([row["relation_correct"] for row in query_rows])) if query_rows else None,
            "identity_recall_at_1": float(np.mean([row["target_unique_top1"] for row in query_rows])) if query_rows else None,
            "identity_mrr": float(np.mean([1.0 / row["target_rank_midpoint"] for row in query_rows])) if query_rows else None,
            "mean_input_spike_events": float(np.mean([row["input_spike_events"] for row in query_rows])) if query_rows else None,
            "mean_input_synapse_deliveries": float(np.mean([row["input_synapse_deliveries"] for row in query_rows])) if query_rows else None,
            "mean_ca3_spike_events": float(np.mean([row["ca3_spike_events"] for row in query_rows])) if query_rows else None,
            "per_query": query_rows,
        }

    for synapse, delay in zip(graph_synapses, original_delays):
        synapse.delay = float(delay)
    input_counts = [
        condition["mean_input_spike_events"]
        for condition in conditions.values()
    ]
    return {
        "status": "DIAGNOSTIC_ONLY",
        "seed": int(seed),
        "candidate_count": len(records),
        "condition_count": len(conditions),
        "conditions": conditions,
        "input_event_rate_invariant": bool(
            input_counts and all(value == input_counts[0] for value in input_counts)
        ),
        "protocol": "same trained memory and graph cues; zero-mean static perturbations applied only to EC→CA3 graph synaptic delays; presynaptic input events are unchanged; relation and assembly-identity scores are both reported",
    }


def evaluate_polychronous_binding_gain(seed: int = 42) -> Dict[str, Any]:
    """Compute DG-bridge timing gain under structured vs zero/random delays."""
    mem = _build_memory(use_text=True, seed=seed, consolidate=True)
    sql_row, graph_edge, text = _reference_corpus(use_text=True)[0]

    prepared = mem._prepare_modalities(sql_row, graph_edge, text, duration=10.0)
    structured = _dg_bridge_alignment_stats(mem, prepared, duration=10.0)

    mem_zero = _build_memory(use_text=True, seed=seed, consolidate=True)
    prepared_zero = mem_zero._prepare_modalities(sql_row, graph_edge, text, duration=10.0)
    _set_dg_bridge_delay_mode(mem_zero, "zero")
    zero_delay = _dg_bridge_alignment_stats(mem_zero, prepared_zero, duration=10.0)

    mem_rand = _build_memory(use_text=True, seed=seed, consolidate=True)
    prepared_rand = mem_rand._prepare_modalities(sql_row, graph_edge, text, duration=10.0)
    _set_dg_bridge_delay_mode(mem_rand, "random", seed=seed + 1)
    random_delay = _dg_bridge_alignment_stats(mem_rand, prepared_rand, duration=10.0)

    structured_error = float(structured["mean_abs_error_ms"])
    zero_error = float(zero_delay["mean_abs_error_ms"])
    random_error = float(random_delay["mean_abs_error_ms"])

    return {
        "structured_mean_abs_error_ms": structured_error,
        "zero_delay_mean_abs_error_ms": zero_error,
        "random_delay_mean_abs_error_ms": random_error,
        "gain_vs_zero": float(zero_error / max(1e-9, structured_error)),
        "gain_vs_random": float(random_error / max(1e-9, structured_error)),
        "structured_coincidence": structured["coincidence"],
        "zero_delay_coincidence": zero_delay["coincidence"],
        "random_delay_coincidence": random_delay["coincidence"],
        "status": "NOT_VALIDATED",
        "pass_criterion": "delay-sensitive retrieval of learned timing codes; alignment error alone is not functional recall",
    }


def run_system_metrics(seed: int = 42) -> Dict[str, Any]:
    mem = _build_memory(use_text=True, seed=seed, consolidate=True)
    first = mem.episode_records[0]
    partial_sql = mem._partial_sql_row(first.sql_row, 0.4)
    retrieved = mem.retrieve(sql_cue=partial_sql, duration=50.0)

    architecture_purity = mem.evaluate_architecture_purity()
    allowed_pathways = set(SPEC_THRESHOLDS["architecture_purity"]["allowed_pathways"])
    architecture_purity["thresholds"] = SPEC_THRESHOLDS["architecture_purity"]
    architecture_purity["passed"] = bool(
        architecture_purity.get("evaluation_status") == "measured"
        and architecture_purity.get("path_valid")
        and set(architecture_purity.get("ca3_input_sources", [])).issubset(allowed_pathways)
    )
    system_metrics = {
        "architecture_purity": architecture_purity,
        "retrieval_activity": retrieved.get("activity_stats", {
            "evaluation_status": "not_measured",
            "reason": "retrieval did not return simulator activity counters",
        }),
        "separation": mem.evaluate_separation(),
        "continuity": mem.evaluate_continuity(),
        "completion_curve": mem.evaluate_completion_curve(),
        "interference": mem.evaluate_interference(),
        "modality_dropout": mem.evaluate_modality_dropout(),
        "false_retrieval_rate": mem.evaluate_false_retrieval_rate(),
        "graph_retrieval_accuracy": mem.compute_graph_retrieval_accuracy(retrieved, first.graph_edge),
        "source_inspection": {
            "status": "DIAGNOSTIC_ONLY",
            "stored_record_count": len(mem.episode_records),
            "provenance_api_available": callable(getattr(mem, "get_episode_provenance", None)),
            "raw_source_values_emitted": False,
            "source_lookup_used_for_retrieval_metrics": False,
        },
        "num_episodes": len(mem.episode_records),
    }
    return system_metrics


def build_site_payload() -> Dict[str, Any]:
    return {
        "v2v3": v2_v3_data(),
        "v4v5": v4_v5_data(),
        "v6": v6_data(),
    }


def spec_evaluator_registry() -> Dict[str, Any]:
    """Return the named synthetic mechanism evaluators used by the spec suite."""
    return {
        "encoder_reconstructibility": evaluate_encoder_reconstructibility,
        "multimodal_binding": evaluate_multimodal_binding,
        "engram_stability": evaluate_engram_stability,
        "pattern_separation": evaluate_pattern_separation,
        "dg_recruitment": evaluate_dg_recruitment,
        "synaptic_kernel": evaluate_synaptic_kernel,
        "conductance_synapse": evaluate_conductance_synapse,
        "polychronous_binding": evaluate_polychronous_binding,
        "stdp_causality": evaluate_stdp_causality,
        "cera": evaluate_cera,
        "cera_multiseed": evaluate_cera_multiseed,
        "binding_index": evaluate_binding_index,
        "end_to_end_sql_reconstruction": evaluate_end_to_end_sql_reconstruction,
        "read_only_dg_control": evaluate_read_only_dg_control,
        "temporal_relation_decoding": evaluate_temporal_relation_decoding,
        "temporal_context": evaluate_temporal_context,
        "theta_phase_gating": evaluate_theta_phase_gating,
        "attractor_signatures": evaluate_attractor_signatures,
        "retrieval_noise": evaluate_retrieval_noise,
        "reentrant_refinement": evaluate_reentrant_refinement,
        "polychronous_groups": evaluate_polychronous_groups,
        "rate_matched_delay_jitter": evaluate_rate_matched_delay_jitter,
        "polychronous_binding_gain": evaluate_polychronous_binding_gain,
    }


def available_spec_evaluations() -> Tuple[str, ...]:
    return ("system_metrics", "architecture_purity", *spec_evaluator_registry().keys())


def build_spec_suite(selected_evaluations: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    evaluators = spec_evaluator_registry()
    available = set(available_spec_evaluations())
    selected = set(selected_evaluations) if selected_evaluations is not None else available
    unknown = sorted(selected - available)
    if unknown:
        raise ValueError(f"Unknown spec evaluations: {unknown}; available: {sorted(available)}")
    if not selected:
        raise ValueError("Select at least one spec evaluation")
    evaluations: Dict[str, Any] = {}
    if selected & {"system_metrics", "architecture_purity"}:
        try:
            system_metrics = run_system_metrics()
            if "system_metrics" in selected:
                evaluations["system_metrics"] = system_metrics
            if "architecture_purity" in selected:
                evaluations["architecture_purity"] = system_metrics["architecture_purity"]
        except Exception as exc:
            error_payload = {"error": f"{type(exc).__name__}: {exc}"}
            for name in ("system_metrics", "architecture_purity"):
                if name in selected:
                    evaluations[name] = error_payload
    for name, evaluator in evaluators.items():
        if name not in selected:
            continue
        try:
            evaluations[name] = evaluator()
        except Exception as exc:  # Preserve failures; missing output is never a PASS.
            evaluations[name] = {"error": f"{type(exc).__name__}: {exc}"}
    return evaluations


def _summary_rows(evaluations: Dict[str, Any]) -> List[Tuple[str, str, str]]:
    rows: List[Tuple[str, str, str]] = []
    for name, payload in evaluations.items():
        if not isinstance(payload, dict):
            rows.append((name, "missing or malformed evaluation payload", "ERROR"))
            continue
        if payload.get("error"):
            error = str(payload["error"]).replace("|", "/").replace("\n", " ")
            rows.append((name, f"error={error}", "ERROR"))
            continue
        if name == "system_metrics":
            purity = payload.get("architecture_purity", {})
            separation = payload.get("separation", {})
            completion = payload.get("completion_curve", {})
            false_retrieval = payload.get("false_retrieval_rate", {})
            key_metric = (
                f"sep={separation.get('separation_margin_mean', 'n/a')}, "
                f"completion={completion.get('mean_completion', 'n/a')}, "
                f"false_retrieval={false_retrieval.get('false_retrieval_rate', 'n/a')}, "
                f"pure_ca3={bool(purity.get('pure_ec_dg_ca3', False))}"
            )
            rows.append((name, key_metric, "REPORT"))
            continue

        key_metric = str(payload.get("status", ""))
        if name == "encoder_reconstructibility":
            key_metric = f"age_err={payload.get('age_abs_error', 'n/a')}, delay_err={payload.get('graph_delay_abs_error_ms', 'n/a')}ms"
        elif name == "multimodal_binding":
            key_metric = f"delta={payload.get('activation_delta', 'n/a')}, overlap_delta={payload.get('overlap_delta', 'n/a')}"
        elif name == "engram_stability":
            key_metric = f"mean_jaccard={payload.get('mean_jaccard', 'n/a')}"
        elif name == "pattern_separation":
            key_metric = (
                f"DG gain={payload.get('separation_gain_mean', 'n/a')}; "
                f"CA3 gain={payload.get('ca3_separation_gain_mean', 'n/a')}; "
                f"pairs={payload.get('pair_count', 'n/a')}"
            )
        elif name == "dg_recruitment":
            modes = payload.get("modes", {})
            fixed = modes.get("fixed_dictionary", {})
            recruited = modes.get("recruit_unused_units", {})
            key_metric = (
            f"unique codes fixed/recruit={fixed.get('unique_codes', 'n/a')}/"
            f"{recruited.get('unique_codes', 'n/a')}; "
            f"recruited units={recruited.get('recruited_units', 'n/a')}; "
                f"read-only match={recruited.get('read_only_exact_code_match_rate', 'n/a')}"
            )
        elif name == "synaptic_kernel":
            key_metric = (
                f"at-arrival={payload.get('current_at_arrival', 'n/a')}, "
                f"peak/weight={payload.get('peak_to_weight_ratio', 'n/a')}, "
                f"inhibitory sign={payload.get('inhibitory_sign_preserved', 'n/a')}"
            )
        elif name == "conductance_synapse":
            key_metric = (
                f"voltage-dependent={payload.get('conductance_mode_voltage_dependent', 'n/a')}; "
                f"expected signs/reversals={payload.get('expected_signs_and_reversal', 'n/a')}"
            )
        elif name == "polychronous_binding":
            key_metric = f"mean_abs_error={payload.get('mean_abs_error_ms', 'n/a')}ms"
        elif name == "polychronous_binding_gain":
            key_metric = (
                f"structured={payload.get('structured_mean_abs_error_ms', 'n/a')}ms, "
                f"zero={payload.get('zero_delay_mean_abs_error_ms', 'n/a')}ms, "
                f"random={payload.get('random_delay_mean_abs_error_ms', 'n/a')}ms"
            )
        elif name == "stdp_causality":
            key_metric = f"real_minus_shuffled={payload.get('real_minus_shuffled', 'n/a')}"
        elif name == "architecture_purity":
            key_metric = (
                f"pathways={','.join(payload.get('ca3_input_sources', []))}; "
                f"input spikes={payload.get('ca3_input_count', 'n/a')}; "
                f"synaptic events={payload.get('ca3_synapse_event_count', 'n/a')}"
            )
        elif name == "cera":
            key_metric = f"heldout={payload.get('heldout_episode_count', 0)}; {payload.get('evaluation_protocol', 'n/a')}"
        elif name == "binding_index":
            key_metric = f"heldout={payload.get('heldout_episode_count', 0)}; shuffled target control"
        elif name == "temporal_relation_decoding":
            key_metric = (
                f"timing={payload.get('timing_accuracy', 'n/a')}; "
                f"shuffled={payload.get('rate_preserving_time_shuffle_accuracy', 'n/a')}; "
                f"folds={payload.get('fold_count', 0)}"
            )
        elif name == "temporal_context":
            sequential = payload.get("sequential_context", {})
            shuffled = payload.get("shuffled_context_control", {})
            key_metric = (
                f"sequential MRR={sequential.get('mrr', 'n/a')}; "
                f"shuffled MRR={shuffled.get('mrr', 'n/a')}; "
                f"free-recall adjacent Δ={payload.get('free_recall_adjacent_transition_delta', 'n/a')}; "
                f"queries={payload.get('query_count', 0)}"
            )
        elif name == "theta_phase_gating":
            key_metric = (
                f"correct/wrong Jaccard={payload.get('correct_phase_mean_target_jaccard', 'n/a')}/"
                f"{payload.get('wrong_phase_mean_target_jaccard', 'n/a')}; "
                f"queries={payload.get('query_count', 0)}"
            )
        elif name == "attractor_signatures":
            completion = payload.get("partial_cue_completion", {})
            key_metric = (
                f"morph steps={payload.get('morph_step_count', 0)}; "
                f"mixed-cue target top-1={payload.get('mixed_cue_target_top1_rate', 'n/a')}; "
                f"completion fractions={len(completion)}; "
                f"queries={payload.get('query_count', 0)}"
            )
        elif name == "retrieval_noise":
            conditions = payload.get("conditions", {})
            key_metric = ", ".join(
                f"{condition} R@1={metrics.get('recall_at_1', 'n/a')}"
                for condition, metrics in conditions.items()
            )
        elif name == "reentrant_refinement":
            conditions = payload.get("conditions", {})
            key_metric = ", ".join(
                f"{condition} MRR={metrics.get('mrr', 'n/a')}"
                for condition, metrics in conditions.items()
            )
        elif name == "polychronous_groups":
            key_metric = (
                f"structured={payload.get('structured_group_count', 'n/a')}; "
                f"shuffled_delays={payload.get('shuffled_delay_group_count', 'n/a')}; "
                f"recurrent_synapses={payload.get('recurrent_synapse_count', 'n/a')}"
            )
        elif name == "rate_matched_delay_jitter":
            conditions = payload.get("conditions", {})
            key_metric = (
                f"input-rate invariant={payload.get('input_event_rate_invariant', 'n/a')}; "
                + ", ".join(
                    f"{condition} relation={metrics.get('relation_accuracy', 'n/a')}"
                    for condition, metrics in conditions.items()
                )
            )

        explicit_status = payload.get("status")
        passed = payload.get("passed")
        if isinstance(passed, bool):
            result_status = _threshold_pass(passed)
        elif explicit_status == "NOT_VALIDATED":
            result_status = "NOT VALIDATED"
        elif explicit_status == "DIAGNOSTIC_ONLY":
            result_status = "DIAGNOSTIC"
        else:
            result_status = "REPORT"
        rows.append((name, key_metric or "no declared pass threshold", result_status))
    return rows


def _render_summary_md(manifest: Dict[str, Any], evaluations: Dict[str, Any]) -> str:
    rows = _summary_rows(evaluations)
    lines = [
        "# Full Benchmark Run",
        "",
        f"- Run ID: `{manifest['run_id']}`",
        f"- Timestamp UTC: `{manifest['timestamp_utc']}`",
        f"- Git SHA: `{manifest['git_sha']}`",
        f"- Python: `{manifest['python_version']}`",
        f"- Platform: `{manifest['platform']}`",
        "",
        "## Evaluation Summary",
        "",
        "| Evaluation | Key Metric | Result |",
        "| --- | --- | --- |",
    ]
    for name, key_metric, result in rows:
        lines.append(f"| `{name}` | {key_metric} | {result} |")
    lines.append("")
    return "\n".join(lines)


def run_full_benchmark(output_root: Path = RUN_ROOT, update_site: bool = True) -> Dict[str, Any]:
    run_id = _utc_run_id()
    run_dir = output_root / run_id
    versions_dir = run_dir / "versions"
    eval_dir = run_dir / "evaluations"
    versions_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": _git_sha(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "seed": 42,
        "use_text": True,
        "site_payload_version": "v1",
        "spec_suite_version": "v1",
        "output_root": str(output_root),
    }

    site_payload = build_site_payload()
    evaluations = build_spec_suite()
    source_file = ROOT / "spiking_multimodal_memory.py"
    manifest["source_sha256"] = hashlib.sha256(source_file.read_bytes()).hexdigest()
    evaluator_file = ROOT / "benchmark.py"
    manifest["evaluation_source_sha256"] = hashlib.sha256(evaluator_file.read_bytes()).hexdigest()
    manifest["source_hashes"] = {
        "spiking_multimodal_memory.py": manifest["source_sha256"],
        "benchmark.py": manifest["evaluation_source_sha256"],
    }
    cera_payload = evaluations.get("cera", {})
    manifest["encoder_manifest"] = cera_payload.get("encoder_manifest") if isinstance(cera_payload, dict) else None
    manifest["evaluation_claim_policy"] = "PASS/FAIL requires a declared threshold; diagnostics and unrun evidence are labeled separately"
    summary_rows = _summary_rows(evaluations)
    summary = {
        "manifest": manifest,
        "summary_rows": [
            {"evaluation": name, "key_metric": key_metric, "result": result}
            for name, key_metric, result in summary_rows
        ],
        "evaluations": evaluations,
        "site_payload_keys": list(site_payload.keys()),
    }

    _write_json(run_dir / "manifest.json", manifest)
    _write_json(run_dir / "summary.json", summary)
    _write_json(run_dir / "site_data.json", site_payload)
    save_data(site_payload, path=str(run_dir / "site_data.js"))

    for key, payload in site_payload.items():
        _write_json(versions_dir / f"{key}.json", payload)

    for name, payload in evaluations.items():
        _write_json(eval_dir / f"{name}.json", payload)

    (run_dir / "summary.md").write_text(_render_summary_md(manifest, evaluations), encoding="utf-8")
    (output_root / "LATEST.txt").write_text(str(run_dir.resolve()) + "\n", encoding="utf-8")

    if update_site:
        SITE_JSON.parent.mkdir(parents=True, exist_ok=True)
        _write_json(SITE_JSON, site_payload)
        save_data(site_payload, path=str(SITE_JS))

    return {
        "run_dir": str(run_dir),
        "manifest": manifest,
        "summary": summary,
        "site_payload": site_payload,
        "evaluations": evaluations,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full multimodal memory benchmark suite.")
    parser.add_argument("--output-root", type=Path, default=RUN_ROOT, help="Directory for versioned run artifacts.")
    parser.add_argument("--no-site-update", action="store_true", help="Do not refresh research_site/data.js.")
    args = parser.parse_args()

    result = run_full_benchmark(output_root=args.output_root, update_site=not args.no_site_update)
    print(json.dumps(_jsonable({
        "run_dir": result["run_dir"],
        "summary_rows": result["summary"]["summary_rows"],
    }), indent=2))


if __name__ == "__main__":
    main()
