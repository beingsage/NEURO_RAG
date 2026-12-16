#!/usr/bin/env python3
"""Evaluate retrieval systems with one pinned extractive QA reader.

Input JSONL records have ``query_id``, ``split`` (validation/test), ``question``,
``answerable``, ``gold_answers`` and a ``retrievals`` mapping from method name to
ranked ``[{episode_id, text, score}]`` contexts. A validation-only threshold is
selected for each retrieval method; the held-out test split is scored once.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import string
import sys
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _normalize_answer(text: str) -> str:
    lowered = str(text).lower()
    no_punctuation = "".join(ch for ch in lowered if ch not in string.punctuation)
    no_articles = re.sub(r"\b(a|an|the)\b", " ", no_punctuation)
    return " ".join(no_articles.split())


def _token_f1(prediction: str, gold: str) -> float:
    predicted = _normalize_answer(prediction).split()
    expected = _normalize_answer(gold).split()
    if not predicted or not expected:
        return float(predicted == expected)
    common: Dict[str, int] = defaultdict(int)
    for token in predicted:
        common[token] += 1
    overlap = 0
    for token in expected:
        if common[token] > 0:
            overlap += 1
            common[token] -= 1
    if overlap == 0:
        return 0.0
    precision = overlap / len(predicted)
    recall = overlap / len(expected)
    return float(2.0 * precision * recall / (precision + recall))


def _best_answer_f1(prediction: str, gold_answers: Sequence[str]) -> float:
    return max((_token_f1(prediction, answer) for answer in gold_answers), default=0.0)


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _pair_fingerprint(question: str, context: str) -> str:
    digest = hashlib.sha256()
    digest.update(str(question).encode("utf-8"))
    digest.update(b"\0")
    digest.update(str(context).encode("utf-8"))
    return digest.hexdigest()


def _load_rows(path: Path) -> List[Dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"No QA records found in {path}")
    query_ids = set()
    cluster_splits: Dict[str, str] = {}
    for row in rows:
        split = str(row.get("split", "")).lower()
        if split not in {"validation", "valid", "dev", "test"}:
            raise ValueError("Every row must declare split=validation/dev or split=test")
        if not row.get("query_id") or not row.get("question"):
            raise ValueError("Each QA row needs query_id and question")
        query_id = str(row["query_id"])
        if query_id in query_ids:
            raise ValueError(f"Duplicate QA query_id: {query_id}")
        query_ids.add(query_id)
        if not isinstance(row.get("retrievals"), Mapping):
            raise ValueError(f"QA row {row.get('query_id')} is missing its retrievals mapping")
        cluster = str(row.get("cluster_id") or query_id)
        normalized_split = "validation" if split in {"validation", "valid", "dev"} else "test"
        previous_split = cluster_splits.setdefault(cluster, normalized_split)
        if previous_split != normalized_split:
            raise ValueError(
                f"Cluster {cluster!r} appears in both validation and test; split whole source clusters"
            )
        gold_answers = row.get("gold_answers") or []
        if not isinstance(gold_answers, list):
            raise ValueError(f"gold_answers for {query_id} must be a list")
        for method, contexts in row["retrievals"].items():
            if not isinstance(contexts, list):
                raise ValueError(f"Contexts for method {method!r} on {query_id} must be a ranked list")
            if any(not isinstance(context, Mapping) for context in contexts):
                raise ValueError(f"Every retrieved context for {method!r} on {query_id} must be an object")
    return rows


class PinnedExtractiveReader:
    """A fixed Hugging Face extractive reader with an immutable revision."""

    def __init__(self, model_name: str, revision: str, device: int = -1,
                 batch_size: int = 16, torch_threads: int = 4,
                 quantization: str = "none"):
        if not revision or len(revision) < 7:
            raise ValueError("Pass an immutable model revision (commit hash) to --revision")
        if int(batch_size) <= 0:
            raise ValueError("batch_size must be positive")
        if int(torch_threads) <= 0:
            raise ValueError("torch_threads must be positive")
        if quantization not in {"none", "dynamic_int8"}:
            raise ValueError("quantization must be 'none' or 'dynamic_int8'")
        try:
            import torch
            from transformers import AutoModelForQuestionAnswering, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Install the optional 'transformers' dependency for fixed-reader QA") from exc
        torch.set_num_threads(int(torch_threads))
        tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision, use_fast=True)
        model = AutoModelForQuestionAnswering.from_pretrained(model_name, revision=revision)
        if int(device) < 0:
            self.device = torch.device("cpu")
        else:
            if not torch.cuda.is_available():
                raise RuntimeError("A CUDA reader device was requested but CUDA is unavailable")
            self.device = torch.device(f"cuda:{int(device)}")
        if quantization == "dynamic_int8":
            if self.device.type != "cpu":
                raise ValueError("dynamic_int8 inference is supported on CPU only")
            model = torch.ao.quantization.quantize_dynamic(
                model, {torch.nn.Linear}, dtype=torch.qint8,
            )
        self.model = model.to(self.device)
        self.model.eval()
        self.tokenizer = tokenizer
        self.torch = torch
        self.max_length = min(384, int(getattr(tokenizer, "model_max_length", 384)))
        if self.max_length < 64:
            self.max_length = 384
        self.stride = min(128, max(16, self.max_length // 3))
        self.max_answer_tokens = 30
        self.model_name = model_name
        self.revision = revision
        self.batch_size = int(batch_size)
        self.torch_threads = int(torch_threads)
        self.quantization = quantization

    def answer(self, question: str, contexts: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        candidates = self.answer_many([
            (str(question), context, rank)
            for rank, context in enumerate(contexts)
            if str(context.get("text") or "").strip()
        ])
        if not candidates:
            return {"answer": "", "score": 0.0, "episode_id": None, "context_rank": None}
        candidates.sort(key=lambda row: (-row["score"], row["context_rank"]))
        return candidates[0]

    def answer_many(self, items: Sequence[Tuple[str, Mapping[str, Any], int]]) -> List[Dict[str, Any]]:
        """Run a batch of question/context pairs through the same pinned reader."""
        if not items:
            return []
        best_margin = [float("-inf")] * len(items)
        best_text = [""] * len(items)
        best_probability = [0.0] * len(items)
        for batch_start in range(0, len(items), self.batch_size):
            batch_items = items[batch_start:batch_start + self.batch_size]
            questions = [str(question) for question, _, _ in batch_items]
            contexts = [str(context.get("text") or "") for _, context, _ in batch_items]
            encoded = self.tokenizer(
                questions,
                contexts,
                truncation="only_second",
                max_length=self.max_length,
                stride=self.stride,
                return_overflowing_tokens=True,
                return_offsets_mapping=True,
                padding=True,
                return_tensors="pt",
            )
            feature_to_item = encoded.pop("overflow_to_sample_mapping").cpu().tolist()
            offsets = encoded.pop("offset_mapping").cpu().numpy()
            sequence_ids = [encoded.sequence_ids(feature_index) for feature_index in range(len(feature_to_item))]
            model_inputs = {
                key: value.to(self.device)
                for key, value in encoded.items()
                if key in {"input_ids", "attention_mask", "token_type_ids"}
            }
            with self.torch.inference_mode():
                model_output = self.model(**model_inputs)
            start_logits = model_output.start_logits.detach().float().cpu().numpy()
            end_logits = model_output.end_logits.detach().float().cpu().numpy()
            input_ids = model_inputs["input_ids"].detach().cpu().numpy()
            for feature_index, item_index in enumerate(feature_to_item):
                local_index = batch_start + int(item_index)
                offsets_for_feature = offsets[feature_index]
                context_positions = [
                    token_index for token_index, sequence_id in enumerate(sequence_ids[feature_index])
                    if sequence_id == 1
                    and int(offsets_for_feature[token_index][1]) > int(offsets_for_feature[token_index][0])
                ]
                if not context_positions:
                    continue
                cls_id = self.tokenizer.cls_token_id
                cls_positions = np.flatnonzero(input_ids[feature_index] == cls_id) if cls_id is not None else np.asarray([0])
                cls_position = int(cls_positions[0]) if len(cls_positions) else 0
                null_score = float(start_logits[feature_index, cls_position]
                                   + end_logits[feature_index, cls_position])
                context_indices = np.asarray(context_positions, dtype=np.int64)
                start_values = start_logits[feature_index, context_indices]
                end_values = end_logits[feature_index, context_indices]
                window_width = min(self.max_answer_tokens, len(context_indices))
                end_windows = np.full((len(context_indices), window_width), -np.inf, dtype=np.float32)
                for offset in range(window_width):
                    end_windows[:len(context_indices) - offset, offset] = end_values[offset:]
                best_end_offsets = np.argmax(end_windows, axis=1)
                best_span_scores = start_values + end_windows[np.arange(len(context_indices)), best_end_offsets]
                best_start_local = int(np.argmax(best_span_scores))
                best_span_score = float(best_span_scores[best_start_local])
                best_start = int(context_indices[best_start_local])
                best_end = int(context_indices[best_start_local + int(best_end_offsets[best_start_local])])
                margin = best_span_score - null_score
                if margin <= best_margin[local_index]:
                    continue
                context_text = contexts[int(item_index)]
                char_start = int(offsets_for_feature[best_start][0])
                char_end = int(offsets_for_feature[best_end][1])
                answer = context_text[char_start:char_end].strip()
                if not answer:
                    continue
                clipped_margin = max(-50.0, min(50.0, margin))
                probability = 1.0 / (1.0 + float(np.exp(-clipped_margin)))
                best_margin[local_index] = margin
                best_text[local_index] = answer
                best_probability[local_index] = probability

        candidates = []
        for index, (_, context, rank) in enumerate(items):
            candidates.append({
                "answer": best_text[index],
                "score": best_probability[index],
                "episode_id": context.get("episode_id"),
                "context_rank": int(rank + 1),
            })
        return candidates


def _prepare_predictions(rows: Sequence[Mapping[str, Any]], reader: PinnedExtractiveReader,
                         top_k: int, *, checkpoint_path: Path | None = None,
                         checkpoint_identity: Mapping[str, Any] | None = None,
                         checkpoint_batch_size: int = 128) -> Dict[str, Dict[str, Dict[str, Any]]]:
    predictions: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    unique_requests: List[Tuple[str, Mapping[str, Any], int]] = []
    unique_index: Dict[Tuple[str, str], int] = {}
    unique_fingerprints: List[str] = []
    candidates_by_method_query: Dict[Tuple[str, str], List[Tuple[int, Mapping[str, Any], int]]] = defaultdict(list)
    for row in rows:
        split = str(row["split"]).lower()
        if split == "valid":
            split = "validation"
        if split == "dev":
            split = "validation"
        for method, contexts in row["retrievals"].items():
            ranked = list(contexts or [])[:max(1, int(top_k))]
            method_name = str(method)
            query_id = str(row["query_id"])
            for rank, context in enumerate(ranked):
                context_text = str(context.get("text") or "").strip()
                if not context_text:
                    continue
                key = (str(row["question"]), context_text)
                index = unique_index.get(key)
                if index is None:
                    index = len(unique_requests)
                    unique_index[key] = index
                    unique_requests.append((str(row["question"]), context, rank))
                    unique_fingerprints.append(_pair_fingerprint(*key))
                candidates_by_method_query[(method_name, query_id)].append((index, context, rank))
            predictions[method_name][query_id] = {
                "answer": "",
                "score": 0.0,
                "episode_id": None,
                "context_rank": None,
                "split": split,
            }

    if checkpoint_batch_size <= 0:
        raise ValueError("checkpoint_batch_size must be positive")
    cached_predictions: Dict[str, Dict[str, Any]] = {}
    if checkpoint_path is not None and checkpoint_path.is_file():
        saved = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if saved.get("identity") != dict(checkpoint_identity or {}):
            raise ValueError(
                f"Reader checkpoint identity mismatch in {checkpoint_path}; use a fresh checkpoint path"
            )
        cached_predictions = {
            str(key): dict(value) for key, value in (saved.get("predictions") or {}).items()
        }
    expected_fingerprints = set(unique_fingerprints)
    unexpected = set(cached_predictions) - expected_fingerprints
    if unexpected:
        raise ValueError(f"Reader checkpoint contains {len(unexpected)} predictions absent from this input")
    missing_indices = [
        index for index, fingerprint in enumerate(unique_fingerprints)
        if fingerprint not in cached_predictions
    ]
    initial_cached = len(cached_predictions)
    for chunk_start in range(0, len(missing_indices), checkpoint_batch_size):
        chunk_indices = missing_indices[chunk_start:chunk_start + checkpoint_batch_size]
        chunk_items = [unique_requests[index] for index in chunk_indices]
        chunk_predictions = reader.answer_many(chunk_items)
        for index, prediction in zip(chunk_indices, chunk_predictions):
            cached_predictions[unique_fingerprints[index]] = {
                "answer": str(prediction["answer"]),
                "score": float(prediction["score"]),
            }
        if checkpoint_path is not None:
            _atomic_json(checkpoint_path, {
                "schema_version": 1,
                "identity": dict(checkpoint_identity or {}),
                "predictions": cached_predictions,
            })
        print(
            f"[fixed-reader] checkpointed {min(chunk_start + len(chunk_indices), len(missing_indices))} "
            f"new pairs; cached={len(cached_predictions)}/{len(unique_requests)}",
            flush=True,
        )
    reader.unique_context_pair_count = len(unique_requests)
    reader.new_context_pair_count = len(missing_indices)
    reader.resumed_context_pair_count = initial_cached
    for (method_name, query_id), refs in candidates_by_method_query.items():
        candidates = []
        for index, context, rank in refs:
            answer = cached_predictions[unique_fingerprints[index]]
            candidates.append({
                "answer": answer["answer"],
                "score": answer["score"],
                "episode_id": context.get("episode_id"),
                "context_rank": int(rank + 1),
            })
        candidates.sort(key=lambda row: (-row["score"], row["context_rank"]))
        predictions[method_name][query_id].update(candidates[0])
    return predictions


def _score_rows(rows: Sequence[Mapping[str, Any]], predictions: Mapping[str, Mapping[str, Mapping[str, Any]]],
                method: str, threshold: float) -> Dict[str, Any]:
    em_values: List[float] = []
    f1_values: List[float] = []
    answerable = answered = abstained = 0
    unanswerable = false_answers = 0
    correct_abstentions = 0
    for row in rows:
        prediction = predictions[method][str(row["query_id"])]
        raw_answer = str(prediction.get("answer") or "")
        answer = raw_answer if float(prediction.get("score", 0.0)) >= threshold else ""
        golds = [str(value) for value in (row.get("gold_answers") or []) if str(value).strip()]
        is_answerable = bool(row.get("answerable", bool(golds))) and bool(golds)
        if is_answerable:
            answerable += 1
            if answer:
                answered += 1
            else:
                abstained += 1
            em_values.append(float(any(_normalize_answer(answer) == _normalize_answer(gold) for gold in golds)))
            f1_values.append(_best_answer_f1(answer, golds))
        else:
            unanswerable += 1
            if answer:
                false_answers += 1
                em_values.append(0.0)
                f1_values.append(0.0)
            else:
                correct_abstentions += 1
                em_values.append(1.0)
                f1_values.append(1.0)
    total = len(rows)
    return {
        "query_count": int(total),
        "answerable_count": int(answerable),
        "unanswerable_count": int(unanswerable),
        "exact_match_including_abstention": float(sum(em_values) / max(1, total)),
        "token_f1_including_abstention": float(sum(f1_values) / max(1, total)),
        "answerable_coverage": float(answered / max(1, answerable)),
        "abstention_rate_on_answerable": float(abstained / max(1, answerable)),
        "false_answer_rate_on_unanswerable": float(false_answers / max(1, unanswerable)),
        "correct_abstention_rate_on_unanswerable": float(correct_abstentions / max(1, unanswerable)),
        "abstention_threshold": float(threshold),
    }


def _calibrate_threshold(rows: Sequence[Mapping[str, Any]],
                         predictions: Mapping[str, Mapping[str, Any]], method: str) -> float:
    validation_query_ids = [str(row["query_id"]) for row in rows]
    scores = sorted({
        float(predictions[method][query_id].get("score", 0.0))
        for query_id in validation_query_ids
    })
    candidates = sorted({0.0, 1.0, *scores})
    best_threshold = 0.0
    best_key: Tuple[float, float] = (-1.0, -1.0)
    for threshold in candidates:
        report = _score_rows(rows, predictions, method, threshold)
        key = (report["exact_match_including_abstention"], float(threshold))
        if key > best_key:
            best_key = key
            best_threshold = float(threshold)
    return best_threshold


def evaluate_fixed_reader_qa(rows: Sequence[Mapping[str, Any]], reader: PinnedExtractiveReader,
                             *, top_k: int = 5, checkpoint_path: Path | None = None,
                             checkpoint_identity: Mapping[str, Any] | None = None,
                             checkpoint_batch_size: int = 128) -> Dict[str, Any]:
    validation = [row for row in rows if str(row["split"]).lower() in {"validation", "valid", "dev"}]
    test = [row for row in rows if str(row["split"]).lower() == "test"]
    if not validation or not test:
        raise ValueError("Reader evaluation requires nonempty validation and test splits")
    if not any(bool(row.get("answerable", False)) and bool(row.get("gold_answers")) for row in validation):
        raise ValueError("Validation split must contain at least one answerable question for threshold calibration")
    predictions = _prepare_predictions(
        rows, reader, top_k,
        checkpoint_path=checkpoint_path,
        checkpoint_identity=checkpoint_identity,
        checkpoint_batch_size=checkpoint_batch_size,
    )
    methods = sorted({str(method) for row in rows for method in row["retrievals"]})
    result: Dict[str, Any] = {}
    for method in methods:
        threshold = _calibrate_threshold(validation, predictions, method)
        result[method] = {
            "validation": _score_rows(validation, predictions, method, threshold),
            "test": _score_rows(test, predictions, method, threshold),
            "threshold_selected_on": "validation",
        }
    return {
        "protocol": "one immutable extractive reader shared across retrieval methods; threshold candidates and selection use validation queries only, then freeze for test",
        "reader": {
            "model": reader.model_name,
            "revision": reader.revision,
            "batch_size": reader.batch_size,
            "torch_threads": reader.torch_threads,
            "quantization": reader.quantization,
            "implementation": "batched extractive QA head with sliding context windows and null-answer margin",
        },
        "top_k_contexts": int(top_k),
        "query_rows": {
            "total": len(rows),
            "validation": len(validation),
            "test": len(test),
            "unique_question_context_pairs_inferred": int(getattr(reader, "unique_context_pair_count", 0)),
            "new_pairs_in_this_run": int(getattr(reader, "new_context_pair_count", 0)),
            "resumed_pairs_from_checkpoint": int(getattr(reader, "resumed_context_pair_count", 0)),
        },
        "retrieval_methods": result,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="JSONL with validation/test QA and per-method contexts")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True, help="Fixed extractive QA model identifier")
    parser.add_argument("--revision", required=True, help="Immutable model commit hash")
    parser.add_argument("--device", type=int, default=-1, help="Transformers device index; -1 selects CPU")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16,
                        help="Batched question/context inference size; reduce if model memory is limited")
    parser.add_argument("--torch-threads", type=int, default=4,
                        help="CPU intra-op threads used by the pinned reader")
    parser.add_argument("--quantization", choices=("none", "dynamic_int8"), default="none",
                        help="Optional CPU dynamic-int8 linear layers for faster extractive inference")
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="Atomic prediction checkpoint; compatible incomplete files resume automatically")
    parser.add_argument("--checkpoint-batch-size", type=int, default=128,
                        help="Unique context pairs processed before each durable checkpoint")
    args = parser.parse_args()
    rows = _load_rows(args.input)
    input_sha = _sha256(args.input)
    reader_source_sha = _sha256(Path(__file__).resolve())
    reader = PinnedExtractiveReader(
        args.model, args.revision, args.device, args.batch_size, args.torch_threads, args.quantization,
    )
    checkpoint_path = args.checkpoint or args.output.with_suffix(".predictions.checkpoint.json")
    checkpoint_identity = {
        "input_sha256": input_sha,
        "model": args.model,
        "revision": args.revision,
        "top_k": int(args.top_k),
        "device": int(args.device),
        "batch_size": int(args.batch_size),
        "torch_threads": int(args.torch_threads),
        "quantization": args.quantization,
        "reader_source_sha256": reader_source_sha,
    }
    report = evaluate_fixed_reader_qa(
        rows, reader, top_k=args.top_k,
        checkpoint_path=checkpoint_path,
        checkpoint_identity=checkpoint_identity,
        checkpoint_batch_size=args.checkpoint_batch_size,
    )
    report["input_sha256"] = input_sha
    report["input_path"] = str(args.input.resolve())
    report["reader_source_sha256"] = reader_source_sha
    report["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    report["prediction_checkpoint"] = {
        "path": str(checkpoint_path.resolve()),
        "sha256": _sha256(checkpoint_path),
        "cached_pair_count": int(reader.unique_context_pair_count),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _atomic_json(args.output, report)
    print(json.dumps({"output": str(args.output.resolve()), "methods": sorted(report["retrieval_methods"])}))


if __name__ == "__main__":
    main()
