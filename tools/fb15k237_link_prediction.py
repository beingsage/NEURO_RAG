"""Filtered all-entity FB15k-237 link prediction with DistMult and ComplEx."""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from tools.retrieval_schema import episode_record, query_record, write_dataset_jsonl


def _triples(path: Path) -> List[Tuple[str, str, str]]:
    rows: List[Tuple[str, str, str]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            fields = line.strip().split()
            if not fields:
                continue
            if len(fields) != 3:
                raise ValueError(f"Expected 3 columns at {path}:{line_number}, got {len(fields)}")
            rows.append((fields[0], fields[1], fields[2]))
    return rows


def _checksum(paths: Sequence[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _rank_and_topk(
    scores: np.ndarray,
    target_id: int,
    filtered_ids: Sequence[int],
    entity_names: Sequence[str],
    k: int = 10,
) -> Tuple[float, List[Tuple[int, float]]]:
    ranking_scores = np.asarray(scores, dtype=np.float64).copy()
    for candidate_id in filtered_ids:
        if int(candidate_id) != int(target_id):
            ranking_scores[int(candidate_id)] = -np.inf
    target_score = float(ranking_scores[int(target_id)])
    greater = int(np.count_nonzero(ranking_scores > target_score))
    ties = int(np.count_nonzero(ranking_scores == target_score))
    rank = float(greater + (ties + 1.0) / 2.0)
    shortlist = np.argpartition(-ranking_scores, min(k, len(ranking_scores)) - 1)[:k]
    ordered = sorted(
        (int(index) for index in shortlist),
        key=lambda index: (-float(ranking_scores[index]), str(entity_names[index])),
    )
    return rank, [(index, float(ranking_scores[index])) for index in ordered]


def _metrics(rank: float, candidate_count: int) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "rank": float(rank),
        "mrr": 1.0 / float(rank),
        "retrieval_accuracy": float(rank <= 1.0),
        "top1_accuracy": float(rank <= 1.0),
    }
    for k in (1, 3, 5, 10):
        hit = float(rank <= k)
        row[f"hits_at_{k}"] = hit
        if k in (1, 5, 10):
            row[f"recall_at_{k}"] = hit
            row[f"precision_at_{k}"] = hit / float(k)
    row["candidate_count"] = int(candidate_count)
    return row


def _aggregate(rows: Sequence[Mapping[str, Any]], fit_seconds: float) -> Dict[str, Any]:
    keys = (
        "mrr", "retrieval_accuracy", "hits_at_1", "hits_at_3", "hits_at_5", "hits_at_10",
        "recall_at_1", "recall_at_5", "recall_at_10", "precision_at_1", "precision_at_5", "precision_at_10",
        "latency_ms",
    )
    result = {
        key: float(np.mean([float(row[key]) for row in rows])) if rows else None
        for key in keys
    }
    result["query_count"] = len(rows)
    result["fit_seconds"] = float(fit_seconds)
    return result


def _filtered_rank_queries(
    model: Any,
    torch: Any,
    queries: Sequence[Mapping[str, Any]],
    entity_names: Sequence[str],
    entity_to_id: Mapping[str, int],
    relation_to_id: Mapping[str, int],
    known_tails: Mapping[Tuple[int, int], set[int]],
    known_heads: Mapping[Tuple[int, int], set[int]],
    *,
    device: str,
    model_name: str,
) -> List[Dict[str, Any]]:
    candidate_embeddings = model.candidate_matrix().detach()
    query_context: List[Tuple[Mapping[str, Any], int, str, set[int]]] = []
    for query in queries:
        head = entity_to_id[str(query["head"])]
        relation = relation_to_id[str(query["relation"])]
        tail = entity_to_id[str(query["tail"])]
        target = entity_to_id[str(query["target"])]
        if query["missing_slot"] == "tail":
            filtered = known_tails.get((head, relation), set())
            target_type = "tail"
        else:
            filtered = known_heads.get((relation, tail), set())
            target_type = "head"
        query_context.append((query, target, target_type, filtered))

    query_matrix_tensor = model.ranking_query_vectors(queries).detach()
    query_matrix = query_matrix_tensor.cpu().numpy()
    entity_weights = candidate_embeddings.cpu().numpy()
    rows: List[Dict[str, Any]] = []
    scoring_batch_size = 256
    for batch_start in range(0, len(query_context), scoring_batch_size):
        batch_stop = min(len(query_context), batch_start + scoring_batch_size)
        scoring_started = time.perf_counter()
        if device == "cuda":
            query_tensor = query_matrix_tensor[batch_start:batch_stop]
            score_tensor = query_tensor @ candidate_embeddings.T
            torch.cuda.synchronize()
            score_matrix = score_tensor.cpu().numpy()
        else:
            score_matrix = query_matrix[batch_start:batch_stop] @ entity_weights.T
        score_ms_per_query = (time.perf_counter() - scoring_started) * 1000.0 / (batch_stop - batch_start)
        for local_index, (query, target, target_type, filtered) in enumerate(query_context[batch_start:batch_stop]):
            ranking_started = time.perf_counter()
            scores = score_matrix[local_index]
            rank, top = _rank_and_topk(scores, target, filtered, entity_names)
            filtered_other_count = len(set(filtered) - {target})
            metrics = _metrics(rank, len(entity_names) - filtered_other_count)
            metrics.update({
                "query_id": str(query["query_id"]),
                "cluster_id": str(query["cluster_id"]),
                "target_entity_id": str(query["target"]),
                "missing_slot": target_type,
                "filtered_true_candidate_count": len(filtered),
                "ranked_top_10": [
                    {"episode_id": f"entity:{entity_names[index]}", "score": score, "relevant": index == target}
                    for index, score in top
                ],
                "ranked_top_10_entity_ids": [entity_names[index] for index, _ in top],
                "latency_ms": score_ms_per_query + (time.perf_counter() - ranking_started) * 1000.0,
                "method": model_name,
            })
            rows.append(metrics)
    return rows


def _build_query_sets(
    triples: Sequence[Tuple[str, str, str]],
    entity_to_id: Mapping[str, int],
    relation_to_id: Mapping[str, int],
    limit: int,
    *,
    split: str = "test",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    selected = list(triples[:limit]) if limit > 0 else list(triples)
    queries: List[Dict[str, Any]] = []
    records: List[Dict[str, Any]] = []
    for index, (head, relation, tail) in enumerate(selected):
        cluster_id = f"{split}_triple_{index}"
        for missing_slot, target in (("tail", tail), ("head", head)):
            query_id = f"{cluster_id}:{missing_slot}"
            records.append(query_record(
                query_id=query_id,
                dataset="FB15k-237",
                split=split,
                source_id=cluster_id,
                query_type=f"filtered_{missing_slot}_prediction",
                text="",
                structured_cue={"head": head if missing_slot == "tail" else None,
                                "relation": relation,
                                "tail": tail if missing_slot == "head" else None,
                                "missing_slot": missing_slot},
                graph_cue=(head, relation, None) if missing_slot == "tail" else (None, relation, tail),
                relevant_episode_ids=[f"entity:{target}"],
                relevant_graph_triples=[(head, relation, tail)],
                answerable=True,
                modalities=("knowledge_graph",),
                metadata={"cluster_id": cluster_id, "target_entity_id": target},
            ))
            queries.append({
                "query_id": query_id,
                "cluster_id": cluster_id,
                "head": head,
                "relation": relation,
                "tail": tail,
                "target": target,
                "missing_slot": missing_slot,
            })
    return queries, records


def _frequency_baseline(
    queries: Sequence[Mapping[str, Any]],
    entity_names: Sequence[str],
    entity_to_id: Mapping[str, int],
    relation_to_id: Mapping[str, int],
    train: Sequence[Tuple[str, str, str]],
    known_tails: Mapping[Tuple[int, int], set[int]],
    known_heads: Mapping[Tuple[int, int], set[int]],
) -> List[Dict[str, Any]]:
    tail_counts: Dict[int, np.ndarray] = {}
    head_counts: Dict[int, np.ndarray] = {}
    for head, relation, tail in train:
        relation_id = relation_to_id[relation]
        tail_counts.setdefault(relation_id, np.zeros(len(entity_names), dtype=np.float64))[entity_to_id[tail]] += 1.0
        head_counts.setdefault(relation_id, np.zeros(len(entity_names), dtype=np.float64))[entity_to_id[head]] += 1.0
    rows: List[Dict[str, Any]] = []
    for query in queries:
        query_started = time.perf_counter()
        relation_id = relation_to_id[str(query["relation"])]
        target = entity_to_id[str(query["target"])]
        if query["missing_slot"] == "tail":
            scores = tail_counts.get(relation_id, np.zeros(len(entity_names), dtype=np.float64)).copy()
            filtered = known_tails.get((entity_to_id[str(query["head"])], relation_id), set())
            slot = "tail"
        else:
            scores = head_counts.get(relation_id, np.zeros(len(entity_names), dtype=np.float64)).copy()
            filtered = known_heads.get((relation_id, entity_to_id[str(query["tail"])],), set())
            slot = "head"
        rank, top = _rank_and_topk(scores, target, filtered, entity_names)
        filtered_other_count = len(set(filtered) - {target})
        metrics = _metrics(rank, len(entity_names) - filtered_other_count)
        metrics.update({
            "query_id": str(query["query_id"]),
            "cluster_id": str(query["cluster_id"]),
            "target_entity_id": str(query["target"]),
            "missing_slot": slot,
            "filtered_true_candidate_count": len(filtered),
            "ranked_top_10": [
                {"episode_id": f"entity:{entity_names[index]}", "score": score, "relevant": index == target}
                for index, score in top
            ],
            "ranked_top_10_entity_ids": [entity_names[index] for index, _ in top],
            "latency_ms": (time.perf_counter() - query_started) * 1000.0,
            "method": "relation_frequency",
        })
        rows.append(metrics)
    return rows


def run_fb15k237_benchmark(
    *,
    seeds: Sequence[int] = (0, 1, 2),
    models: Sequence[str] = ("distmult",),
    eval_limit: int = 0,
    epochs: int = 20,
    dimension: int = 100,
    negative_samples: int = 16,
    batch_size: int = 1024,
    learning_rate: float = 0.001,
    output_root: Path | str = Path("outputs/public_benchmarks"),
    dataset_root: Path | str | None = None,
    select_best_epoch: bool = False,
    validation_grid: Sequence[Mapping[str, Any]] | None = None,
) -> Dict[str, Any]:
    """Train KGE models with optional validation-only epoch/config selection."""
    import torch
    from torch import nn

    from benchmark import _paired_query_comparisons, _seed_level_summary, assess_evidence_status
    from tools.public_dataset_runners import (
        DATA_ROOT,
        FB15K237Dataset,
        _cluster_bootstrap_ci,
        _evaluation_source_sha256,
        _git_sha,
    )

    if not seeds:
        raise ValueError("At least one seed is required.")
    model_names = list(dict.fromkeys(str(name).lower() for name in models))
    supported_models = {"distmult", "complex"}
    if not model_names or set(model_names) - supported_models:
        raise ValueError(f"models must be a nonempty subset of {sorted(supported_models)}")
    if eval_limit < 0 or epochs < 1 or dimension < 1 or negative_samples < 1 or batch_size < 1:
        raise ValueError("Limits, epochs, dimension, negative samples, and batch size must be positive.")
    default_configuration: Dict[str, Any] = {
        "dimension": int(dimension),
        "negative_samples": int(negative_samples),
        "batch_size": int(batch_size),
        "learning_rate": float(learning_rate),
        "epochs": int(epochs),
    }
    allowed_grid_keys = set(default_configuration)
    candidate_configurations: List[Dict[str, Any]] = [dict(default_configuration)]
    if validation_grid is not None:
        if not validation_grid:
            raise ValueError("validation_grid must contain at least one configuration")
        candidate_configurations = []
        for index, raw_configuration in enumerate(validation_grid):
            if not isinstance(raw_configuration, Mapping):
                raise ValueError(f"Validation-grid entry {index} must be an object")
            unknown = set(raw_configuration) - allowed_grid_keys
            if unknown:
                raise ValueError(f"Unknown validation-grid fields at index {index}: {sorted(unknown)}")
            configuration = {**default_configuration, **dict(raw_configuration)}
            for key in ("dimension", "negative_samples", "batch_size", "epochs"):
                if isinstance(configuration[key], bool):
                    raise ValueError(f"validation-grid {key} must be an integer at index {index}")
                try:
                    integer_value = int(configuration[key])
                    numeric_value = float(configuration[key])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"validation-grid {key} must be an integer at index {index}") from exc
                if not np.isfinite(numeric_value) or numeric_value != integer_value or integer_value < 1:
                    raise ValueError(f"validation-grid {key} must be positive at index {index}")
                configuration[key] = integer_value
            if isinstance(configuration["learning_rate"], bool):
                raise ValueError(f"validation-grid learning_rate must be numeric at index {index}")
            configuration["learning_rate"] = float(configuration["learning_rate"])
            if not np.isfinite(configuration["learning_rate"]) or configuration["learning_rate"] <= 0:
                raise ValueError(f"validation-grid learning_rate must be finite and positive at index {index}")
            candidate_configurations.append(configuration)
        signatures = [tuple(sorted(configuration.items())) for configuration in candidate_configurations]
        if len(set(signatures)) != len(signatures):
            raise ValueError("validation_grid contains duplicate configurations")
    validation_selection_enabled = bool(select_best_epoch or validation_grid is not None)
    data = FB15K237Dataset(root=Path(dataset_root) if dataset_root else DATA_ROOT / "FB15k-237")
    data.download()
    paths = [data.split_path(split) for split in ("train", "valid", "test")]
    train, valid, test = (_triples(path) for path in paths)
    if validation_selection_enabled and not valid:
        raise ValueError("Validation-based epoch/configuration selection requires a nonempty valid split.")
    entity_names = sorted({entity for rows in (train, valid, test) for triple in rows for entity in (triple[0], triple[2])})
    relation_names = sorted({relation for rows in (train, valid, test) for _, relation, _ in rows})
    entity_to_id = {name: index for index, name in enumerate(entity_names)}
    relation_to_id = {name: index for index, name in enumerate(relation_names)}
    known_tails: Dict[Tuple[int, int], set[int]] = {}
    known_heads: Dict[Tuple[int, int], set[int]] = {}
    for head, relation, tail in train + valid + test:
        h, r, t = entity_to_id[head], relation_to_id[relation], entity_to_id[tail]
        known_tails.setdefault((h, r), set()).add(t)
        known_heads.setdefault((r, t), set()).add(h)

    validation_known_tails: Dict[Tuple[int, int], set[int]] = {}
    validation_known_heads: Dict[Tuple[int, int], set[int]] = {}
    for head, relation, tail in train + valid:
        h, r, t = entity_to_id[head], relation_to_id[relation], entity_to_id[tail]
        validation_known_tails.setdefault((h, r), set()).add(t)
        validation_known_heads.setdefault((r, t), set()).add(h)

    selected_test = list(test[:eval_limit]) if eval_limit > 0 else list(test)
    query_specs, query_records = _build_query_sets(selected_test, entity_to_id, relation_to_id, 0)
    validation_query_specs, _ = _build_query_sets(
        valid, entity_to_id, relation_to_id, 0, split="valid",
    )
    candidate_records = [episode_record(
        episode_id=f"entity:{entity}",
        dataset="FB15k-237",
        split="all_entity_candidates",
        source_id="FB15k-237 entity vocabulary",
        text=entity,
        modalities=("knowledge_graph",),
        metadata={"candidate_type": "entity"},
    ) for entity in entity_names]
    if not query_specs:
        raise ValueError("The FB15k-237 test split is empty.")

    encoded_train = np.asarray([
        (entity_to_id[h], relation_to_id[r], entity_to_id[t]) for h, r, t in train
    ], dtype=np.int64)
    class DistMult(nn.Module):
        def __init__(self, model_dimension: int):
            super().__init__()
            self.entity = nn.Embedding(len(entity_names), model_dimension)
            self.relation = nn.Embedding(len(relation_names), model_dimension)
            nn.init.xavier_uniform_(self.entity.weight)
            nn.init.xavier_uniform_(self.relation.weight)

        def score(self, head, relation, tail):
            return (self.entity(head) * self.relation(relation) * self.entity(tail)).sum(dim=-1)

        def ranking_query_vectors(self, query_rows):
            heads = torch.as_tensor(
                [entity_to_id[str(query["head"])] for query in query_rows], dtype=torch.long, device=device
            )
            relations = torch.as_tensor(
                [relation_to_id[str(query["relation"])] for query in query_rows], dtype=torch.long, device=device
            )
            tails = torch.as_tensor(
                [entity_to_id[str(query["tail"])] for query in query_rows], dtype=torch.long, device=device
            )
            tail_prediction = torch.as_tensor(
                [query["missing_slot"] == "tail" for query in query_rows], dtype=torch.bool, device=device
            )
            target_entities = torch.where(tail_prediction, heads, tails)
            return self.entity(target_entities) * self.relation(relations)

        def candidate_matrix(self):
            return self.entity.weight

    class ComplEx(nn.Module):
        """ComplEx Hermitian scoring with real-valued parameter tensors."""

        def __init__(self, model_dimension: int):
            super().__init__()
            self.entity_re = nn.Embedding(len(entity_names), model_dimension)
            self.entity_im = nn.Embedding(len(entity_names), model_dimension)
            self.relation_re = nn.Embedding(len(relation_names), model_dimension)
            self.relation_im = nn.Embedding(len(relation_names), model_dimension)
            for embedding in (self.entity_re, self.entity_im, self.relation_re, self.relation_im):
                nn.init.xavier_uniform_(embedding.weight)

        def score(self, head, relation, tail):
            h_re, h_im = self.entity_re(head), self.entity_im(head)
            r_re, r_im = self.relation_re(relation), self.relation_im(relation)
            t_re, t_im = self.entity_re(tail), self.entity_im(tail)
            return (
                h_re * r_re * t_re
                + h_im * r_re * t_im
                + h_re * r_im * t_im
                - h_im * r_im * t_re
            ).sum(dim=-1)

        def ranking_query_vectors(self, query_rows):
            heads = torch.as_tensor(
                [entity_to_id[str(query["head"])] for query in query_rows], dtype=torch.long, device=device
            )
            relations = torch.as_tensor(
                [relation_to_id[str(query["relation"])] for query in query_rows], dtype=torch.long, device=device
            )
            tails = torch.as_tensor(
                [entity_to_id[str(query["tail"])] for query in query_rows], dtype=torch.long, device=device
            )
            tail_prediction = torch.as_tensor(
                [query["missing_slot"] == "tail" for query in query_rows], dtype=torch.bool, device=device
            )[:, None]
            h_re, h_im = self.entity_re(heads), self.entity_im(heads)
            t_re, t_im = self.entity_re(tails), self.entity_im(tails)
            r_re, r_im = self.relation_re(relations), self.relation_im(relations)

            # Missing-tail scores expand h*r. Missing-head scores expand
            # r*conj(t). Dot product with candidate (real, imaginary) values
            # gives the same Hermitian product used by score().
            tail_re = h_re * r_re - h_im * r_im
            tail_im = h_re * r_im + h_im * r_re
            head_re = r_re * t_re + r_im * t_im
            head_im = r_re * t_im - r_im * t_re
            query_re = torch.where(tail_prediction, tail_re, head_re)
            query_im = torch.where(tail_prediction, tail_im, head_im)
            return torch.cat([query_re, query_im], dim=1)

        def candidate_matrix(self):
            return torch.cat([self.entity_re.weight, self.entity_im.weight], dim=1)

    model_classes = {"distmult": DistMult, "complex": ComplEx}
    all_run_results: Dict[str, List[Dict[str, Any]]] = {
        **{model_name: [] for model_name in model_names},
        "relation_frequency": [],
    }
    for seed in seeds:
        np.random.seed(int(seed))
        device = "cuda" if torch.cuda.is_available() else "cpu"
        frequency_rows = _frequency_baseline(
            query_specs, entity_names, entity_to_id, relation_to_id, train, known_tails, known_heads,
        )
        all_run_results["relation_frequency"].append({
            "method": "relation_frequency",
            "seed": int(seed),
            "query_results": frequency_rows,
            "aggregate": _aggregate(frequency_rows, 0.0),
            "baseline_metadata": {
                "reproduction_status": "heuristic_control",
                "approximation_status": "frequency_only_control",
                "reference": None,
                "protocol": "train-split entity frequency conditioned on relation and prediction direction",
                "evidence_grade": "weak_control",
            },
        })

        for model_name in model_names:
            fit_started = time.perf_counter()
            candidate_results: List[Dict[str, Any]] = []
            selected_model = None
            selected_candidate: Dict[str, Any] | None = None
            for candidate_index, configuration in enumerate(candidate_configurations):
                candidate_dimension = int(configuration["dimension"])
                candidate_negative_samples = int(configuration["negative_samples"])
                candidate_batch_size = int(configuration["batch_size"])
                candidate_learning_rate = float(configuration["learning_rate"])
                candidate_epochs = int(configuration["epochs"])
                torch.manual_seed(int(seed))
                model = model_classes[model_name](candidate_dimension).to(device)
                optimizer = torch.optim.Adam(model.parameters(), lr=candidate_learning_rate)
                rng = np.random.RandomState(int(seed))
                best_candidate_validation_mrr = float("-inf")
                best_candidate_epoch = None
                best_candidate_training_loss = None
                best_model_state = None
                validation_history: List[Dict[str, Any]] = []
                losses: List[float] = []
                for epoch in range(candidate_epochs):
                    order = rng.permutation(len(encoded_train))
                    losses = []
                    model.train()
                    for start in range(0, len(order), candidate_batch_size):
                        batch = torch.as_tensor(
                            encoded_train[order[start:start + candidate_batch_size]], dtype=torch.long, device=device
                        )
                        batch_count = batch.shape[0]
                        heads, relations, tails = batch[:, 0], batch[:, 1], batch[:, 2]
                        negative_entities = torch.randint(
                            low=0,
                            high=len(entity_names),
                            size=(batch_count, candidate_negative_samples),
                            device=device,
                        )
                        corrupt_head = torch.rand((batch_count, candidate_negative_samples), device=device) < 0.5
                        neg_heads = torch.where(corrupt_head, negative_entities, heads[:, None])
                        neg_tails = torch.where(corrupt_head, tails[:, None], negative_entities)
                        repeated_relations = relations[:, None].expand(-1, candidate_negative_samples)
                        positive_scores = model.score(heads, relations, tails)
                        negative_scores = model.score(neg_heads, repeated_relations, neg_tails)
                        loss = (
                            torch.nn.functional.softplus(-positive_scores).mean()
                            + torch.nn.functional.softplus(negative_scores).mean()
                        )
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        optimizer.step()
                        losses.append(float(loss.detach().cpu()))
                    print(
                        f"[FB15k-237] {model_name} seed={seed} candidate={candidate_index + 1}/"
                        f"{len(candidate_configurations)} epoch={epoch + 1}/{candidate_epochs} "
                        f"loss={float(np.mean(losses)):.4f} device={device}",
                        flush=True,
                    )
                    if select_best_epoch:
                        model.eval()
                        with torch.inference_mode():
                            validation_rows = _filtered_rank_queries(
                                model, torch, validation_query_specs, entity_names,
                                entity_to_id, relation_to_id,
                                validation_known_tails, validation_known_heads,
                                device=device, model_name=model_name,
                            )
                        validation_mrr = float(np.mean([row["mrr"] for row in validation_rows]))
                        validation_history.append({
                            "epoch": int(epoch + 1),
                            "filtered_valid_mrr": validation_mrr,
                            "query_count": len(validation_rows),
                        })
                        if validation_mrr > best_candidate_validation_mrr:
                            best_candidate_validation_mrr = validation_mrr
                            best_candidate_epoch = int(epoch + 1)
                            best_candidate_training_loss = float(np.mean(losses)) if losses else None
                            best_model_state = {
                                key: value.detach().cpu().clone()
                                for key, value in model.state_dict().items()
                            }
                if validation_selection_enabled and not select_best_epoch:
                    print(
                        f"[FB15k-237] validating terminal candidate {candidate_index + 1}/"
                        f"{len(candidate_configurations)} seed={seed} over {len(validation_query_specs)} queries",
                        flush=True,
                    )
                    model.eval()
                    with torch.inference_mode():
                        validation_rows = _filtered_rank_queries(
                            model, torch, validation_query_specs, entity_names,
                            entity_to_id, relation_to_id,
                            validation_known_tails, validation_known_heads,
                            device=device, model_name=model_name,
                        )
                    best_candidate_validation_mrr = float(np.mean([row["mrr"] for row in validation_rows]))
                    best_candidate_epoch = candidate_epochs
                    best_candidate_training_loss = float(np.mean(losses)) if losses else None
                    validation_history.append({
                        "epoch": int(candidate_epochs),
                        "filtered_valid_mrr": best_candidate_validation_mrr,
                        "query_count": len(validation_rows),
                        "selection_checkpoint": "configured_terminal_epoch",
                    })
                    best_model_state = {
                        key: value.detach().cpu().clone()
                        for key, value in model.state_dict().items()
                    }
                    print(
                        f"[FB15k-237] candidate={candidate_index + 1} seed={seed} "
                        f"filtered_valid_mrr={best_candidate_validation_mrr:.5f}",
                        flush=True,
                    )
                if validation_selection_enabled:
                    if best_model_state is None:
                        raise RuntimeError(
                            f"No validation checkpoint was selected for {model_name} seed={seed} "
                            f"candidate={candidate_index}"
                        )
                    model.load_state_dict(best_model_state)
                    candidate_score: float | None = best_candidate_validation_mrr
                else:
                    candidate_score = None
                candidate_result = {
                    "configuration": dict(configuration),
                    "selected_epoch": best_candidate_epoch,
                    "best_filtered_valid_mrr": candidate_score,
                    "validation_history": validation_history,
                    "training_loss_at_selected_epoch": (
                        best_candidate_training_loss if validation_selection_enabled
                        else (float(np.mean(losses)) if losses else None)
                    ),
                }
                candidate_results.append(candidate_result)
                if selected_model is None or (
                    validation_selection_enabled
                    and candidate_score is not None
                    and (selected_candidate is None
                         or candidate_score > float(selected_candidate["best_filtered_valid_mrr"]))
                ):
                    selected_model = model
                    selected_candidate = candidate_result
            if selected_model is None or selected_candidate is None:
                raise RuntimeError(f"No trained candidate was available for {model_name} seed={seed}")
            model = selected_model
            fit_seconds = time.perf_counter() - fit_started
            model.eval()
            with torch.inference_mode():
                rows = _filtered_rank_queries(
                    model, torch, query_specs, entity_names, entity_to_id, relation_to_id,
                    known_tails, known_heads, device=device, model_name=model_name,
                )
            all_run_results[model_name].append({
                "method": model_name,
                "seed": int(seed),
                "query_results": rows,
                "aggregate": _aggregate(rows, fit_seconds),
                "training_loss": selected_candidate["training_loss_at_selected_epoch"],
                "validation_selection": {
                    "enabled": validation_selection_enabled,
                    "selected_configuration": selected_candidate["configuration"],
                    "selected_epoch": selected_candidate["selected_epoch"],
                    "best_validation_mrr": selected_candidate["best_filtered_valid_mrr"],
                    "candidate_results": candidate_results,
                    "selection_metric": "filtered_valid_mrr" if validation_selection_enabled else None,
                    "validation_filter_splits": ["train", "valid"] if validation_selection_enabled else [],
                    "test_split_used_for_selection": False,
                },
                "baseline_metadata": {
                    "reproduction_status": "published_score_function_with_local_training_protocol",
                    "approximation_status": "partial_reproduction",
                    "reference": (
                        "https://proceedings.mlr.press/v48/trouillon16.html"
                        if model_name == "complex" else "https://arxiv.org/abs/1412.6575"
                    ),
                    "protocol": "published scoring function; local uniform negative sampling and logistic softplus training objective",
                    "evidence_grade": "partial_replication",
                },
            })

    stats = _paired_query_comparisons(
        all_run_results,
        reference_method="distmult" if "distmult" in model_names else model_names[0],
        seed=41,
        bootstrap_samples=2000,
        permutation_samples=1000,
    )
    data_sha = _checksum(paths)
    metadata = {
        "dataset": "FB15k-237",
        "dataset_source": data.url,
        "dataset_version": "official train/valid/test text splits; combined split checksum recorded",
        "dataset_sha256": data_sha,
        "dataset_license_status": (
            "License terms were not verified in the download source; consult the original dataset "
            "and Freebase attribution terms before redistribution or publication."
        ),
        "data_content_provenance": (
            "Structured triples use the published FB15k-237 train/valid/test split files downloaded "
            "from the configured ConvE repository URL; the combined split checksum is recorded."
        ),
        "text_dependency": (
            "The reported DistMult/ComplEx link-prediction task consumes triples and entity/relation IDs "
            "only; no text is used. A separate retrieval adapter may template text from triples, but "
            "such text is not independent evidence and is not part of this score."
        ),
        "train_triples": len(train),
        "valid_triples": len(valid),
        "test_triples": len(test),
        "evaluated_test_triples": len(selected_test),
        "evaluated_fraction": float(len(selected_test) / max(1, len(test))),
        "full_split_evaluated": len(selected_test) == len(test),
        "independent_cluster_count": len(selected_test),
        "entity_count": len(entity_names),
        "relation_count": len(relation_names),
        "query_count": len(query_specs),
        "validation_query_count": len(validation_query_specs),
        "seeds": [int(seed) for seed in seeds],
        "split": "train for fitting; valid and test positives included only in filtered candidate removal; test for reported ranks",
        "epoch_selection": {
            "enabled": validation_selection_enabled,
            "metric": "filtered valid MRR" if validation_selection_enabled else None,
            "filter_splits": ["train", "valid"] if validation_selection_enabled else [],
            "test_split_used_for_selection": False,
        },
        "validation_hyperparameter_search": {
            "enabled": validation_grid is not None,
            "candidate_configurations": candidate_configurations if validation_grid is not None else [],
            "selection_metric": "filtered valid MRR" if validation_grid is not None else None,
            "filter_splits": ["train", "valid"] if validation_grid is not None else [],
            "evaluation_policy": (
                "one full filtered validation ranking after each candidate's configured terminal epoch"
                if validation_grid is not None and not select_best_epoch
                else "full filtered validation ranking at every epoch within each candidate"
                if validation_grid is not None and select_best_epoch
                else None
            ),
            "test_split_used_for_selection": False,
        },
        "ranking_protocol": "all-entity head and tail prediction; filter every other known true triple across train, valid, and test; preserve target candidate",
        "rank_tie_policy": "midrank among exactly tied scores",
        "models": {
            model_name: {
                "name": "ComplEx" if model_name == "complex" else "DistMult",
                "dimension": int(dimension),
                "epochs": int(epochs),
                "negative_samples": int(negative_samples),
                "batch_size": int(batch_size),
                "evaluation_batch_size": 256,
                "learning_rate": float(learning_rate),
                "optimizer": "Adam",
                "training_objective": "uniform head/tail negative sampling with logistic softplus loss",
                "reproduction_status": "published_score_function_with_local_training_protocol",
                "reference": (
                    "https://proceedings.mlr.press/v48/trouillon16.html"
                    if model_name == "complex" else "https://arxiv.org/abs/1412.6575"
                ),
            }
            for model_name in model_names
        },
        # Preserve the former single-model metadata key for downstream tools.
        "model": {
            "name": "ComplEx" if model_names[0] == "complex" else "DistMult",
            "dimension": int(dimension),
            "epochs": int(epochs),
            "negative_samples": int(negative_samples),
            "batch_size": int(batch_size),
            "evaluation_batch_size": 256,
            "learning_rate": float(learning_rate),
            "optimizer": "Adam",
        },
        "methods": model_names + ["relation_frequency"],
        "statistics": "per-query 95% bootstrap intervals and paired triple-cluster sign-flip tests; BH correction across shared ranking metrics",
        "per_query_results_file": "rankings.jsonl",
        "code_revision": _git_sha(),
        "evaluation_source_sha256": _evaluation_source_sha256(),
    }
    metric_keys = (
        "mrr", "retrieval_accuracy", "hits_at_1", "hits_at_3", "hits_at_10",
        "recall_at_1", "recall_at_5", "recall_at_10",
        "precision_at_1", "precision_at_5", "precision_at_10",
    )
    summary: Dict[str, Any] = {
        "metadata": metadata,
        "results": all_run_results,
        "statistical_comparisons": stats,
        "evidence_status": assess_evidence_status(
            {"metadata": metadata, "results": all_run_results},
            minimum_seed_count=3,
            minimum_candidate_count=0,
            require_public_dataset=True,
            minimum_query_count=100,
            minimum_independent_cluster_count=10,
            require_full_split=True,
        ),
        "seed_level_summary": _seed_level_summary(all_run_results, metric_keys),
    }
    summary["metadata"]["evidence_status"] = summary["evidence_status"]
    summary["absolute_confidence_intervals"] = {
        method: {
            metric: _cluster_bootstrap_ci(runs, metric, seed=47 + index, samples=5000)
            for index, metric in enumerate(metric_keys)
        }
        for method, runs in all_run_results.items()
    }
    output_dir = Path(output_root) / "fb15k237" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output_dir.mkdir(parents=True, exist_ok=False)
    episode_jsonl, query_jsonl = write_dataset_jsonl(output_dir, candidate_records, query_records)
    rankings_path = output_dir / "rankings.jsonl"
    with rankings_path.open("w", encoding="utf-8") as handle:
        for method, runs in all_run_results.items():
            for run in runs:
                for row in run["query_results"]:
                    record = {"method": method, "seed": int(run["seed"]), **row}
                    handle.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")

    # Keep the human/machine summary small and leave the lossless query-level
    # rankings in JSONL. Indenting hundreds of thousands of rows inside the
    # summary bloats a five-seed full-split report beyond a gigabyte.
    summary_export = dict(summary)
    summary_export["results"] = {
        method: [
            {key: value for key, value in run.items() if key != "query_results"}
            for run in runs
        ]
        for method, runs in all_run_results.items()
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary_export, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# FB15k-237 Filtered Link Prediction",
        "",
        f"- Entities: `{len(entity_names)}`; relations: `{len(relation_names)}`; train/valid/test triples: `{len(train)}/{len(valid)}/{len(test)}`",
        f"- Test triples evaluated: `{len(selected_test)}` (both head and tail queries); seeds: `{list(seeds)}`",
        f"- Filtered protocol: `{metadata['ranking_protocol']}`",
        f"- Training settings: `{metadata['models']}`",
        f"- Dataset source: `{metadata['dataset_source']}`",
        f"- License: {metadata['dataset_license_status']}",
        f"- Data provenance: {metadata['data_content_provenance']}",
        f"- Text dependency: {metadata['text_dependency']}",
        f"- Dataset SHA-256: `{data_sha}`",
        "",
        f"- Validation-only KGE grid: `{metadata['validation_hyperparameter_search']['enabled']}`",
        f"- Test split used for selection: `{metadata['validation_hyperparameter_search']['test_split_used_for_selection']}`",
        "",
        "MRR, Hits@K, Recall@K, and Precision@K are calculated from filtered all-entity ranks. Intervals resample held-out triples; paired tests cluster the head and tail prediction from the same triple.",
        "Per-query metrics and ranked top-10 candidates are stored in `rankings.jsonl`; `summary.json` contains compact seed and method aggregates.",
        "",
        "| Method | MRR | Hits@1 | Hits@3 | Hits@10 | R@1 | R@5 | R@10 | P@1 | P@5 | P@10 | Query ms | Fit sec |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method, runs in all_run_results.items():
        values = []
        for metric in ("mrr", "hits_at_1", "hits_at_3", "hits_at_10", "recall_at_1", "recall_at_5", "recall_at_10", "precision_at_1", "precision_at_5", "precision_at_10"):
            seed_values = [run["aggregate"].get(metric) for run in runs]
            mean = float(np.mean([value for value in seed_values if value is not None]))
            ci = summary["absolute_confidence_intervals"][method].get(metric)
            values.append(f"{mean:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else f"{mean:.3f}")
        query_ms = float(np.mean([run["aggregate"]["latency_ms"] for run in runs]))
        fit_seconds = float(np.mean([run["aggregate"]["fit_seconds"] for run in runs]))
        lines.append(f"| `{method}` | " + " | ".join(values) + f" | {query_ms:.2f} | {fit_seconds:.2f} |")
    if validation_selection_enabled:
        lines.extend([
            "",
            "## Validation-selected KGE configurations",
            "",
            "| Model | Seed | Dimension | Negatives | Batch size | Learning rate | Epochs | Selected epoch | Validation MRR |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for model_name in model_names:
            for run in all_run_results[model_name]:
                selected = run["validation_selection"]
                configuration = selected["selected_configuration"]
                validation_mrr = selected["best_validation_mrr"]
                validation_display = f"{validation_mrr:.4f}" if validation_mrr is not None else "n/a"
                lines.append(
                    f"| `{model_name}` | {run['seed']} | {configuration['dimension']} | "
                    f"{configuration['negative_samples']} | {configuration['batch_size']} | "
                    f"{configuration['learning_rate']:.6g} | {configuration['epochs']} | "
                    f"{selected['selected_epoch']} | {validation_display} |"
                )
    lines.extend(["", "## Between-seed variation", "", "Per-seed values and mean ± sample SD show run-to-run variation. The confidence intervals above resample held-out triples.", ""])
    lines.extend(["| Method | Metric | Per-seed values | Mean ± SD |", "| --- | --- | --- | ---: |"])
    for method, method_metrics in summary["seed_level_summary"].items():
        for metric in ("mrr", "recall_at_1", "hits_at_10"):
            item = method_metrics.get(metric, {})
            if not item.get("per_seed"):
                continue
            values = ", ".join(f"{value:.4f}" for value in item["per_seed"])
            lines.append(f"| `{method}` | `{metric}` | `{values}` | {item['mean']:.4f} ± {item['std']:.4f} |")
    reference_name = "distmult" if "distmult" in model_names else model_names[0]
    lines.extend(["", f"## Paired significance versus {reference_name}", ""])
    for method, metric_results in stats.get("comparisons", {}).items():
        for metric, result in metric_results.items():
            lines.append(
                f"- `{method}` vs {reference_name}, `{metric}`: delta {result['mean_delta']:.4f}, "
                f"95% CI {result.get('ci95')}, p={result.get('p_value')}, "
                f"BH-adjusted p={result.get('p_value_bh')}; {result.get('n_paired_clusters')} test triples."
            )
    lines.append("")
    (output_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    (output_dir / "manifest.json").write_text(json.dumps({
        "run_dir": str(output_dir.resolve()),
        "metadata": metadata,
        "files": ["summary.json", "summary.md", rankings_path.name, episode_jsonl.name, query_jsonl.name],
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    Path(output_root).mkdir(parents=True, exist_ok=True)
    (Path(output_root) / "FB15K237_LATEST.txt").write_text(str(output_dir.resolve()) + "\n", encoding="utf-8")
    summary["run_dir"] = str(output_dir.resolve())
    return summary
