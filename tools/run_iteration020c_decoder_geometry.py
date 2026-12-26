#!/usr/bin/env python3
"""Iteration 020C: decoder geometry and mask-conditioned associative reconstruction."""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.run_iteration018_associative_study import _ridge
from tools.run_iteration019_capacity_binding import (
    MODALITIES,
    MODALITY_WIDTH,
    _encode_one,
    _fit_development,
    _make_rows,
    _observation,
)

REPRESENTATIONS = ("maskaware_raw", "random_fourier", "learned_sparse_competitive")
DECODERS = (
    "complete_view_ridge",
    "multiview_ridge",
    "sequential_rls",
    "normalized_lms",
    "kernel_ridge",
    "canonical_completion",
    "mask_specific_ridge",
    "mask_conditioned_ridge",
    "nearest_neighbor_candidate",
    "true_complete_code_oracle",
)
EXPOSURES = (1, 2, 4, 8, 16)
COHORTS = ("complete_clean", "identifying_partial_clean", "identifying_partial_corrupted", "fundamentally_ambiguous", "valid_unstored", "conflicting")


def _json_write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    temporary.replace(path)


def _nre(prediction: np.ndarray, target: np.ndarray) -> float:
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    return float(np.linalg.norm(prediction - target) / max(np.linalg.norm(target), 1e-12))


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))


def _make_payload(seed: int, load: int) -> np.ndarray:
    rng = np.random.RandomState(seed * 100003 + 20020)
    payload = rng.normal(0.0, 0.5, size=(load, 24))
    category = rng.randint(0, 6, size=load)
    payload[:, :6] = 0.0
    payload[np.arange(load), category] = 1.0
    payload[:, 6:] = np.clip(payload[:, 6:], -1.0, 1.0)
    return payload


def _mask_key(observation: Mapping[str, object]) -> str:
    return ''.join('1' if observation['values'][modality] is not None else '0' for modality in MODALITIES)


def _corrupt(observation: Mapping[str, object], rng: np.random.RandomState, intensity: float) -> dict[str, object]:
    result = {"values": {}, "context": None}
    for modality in MODALITIES:
        value = observation['values'][modality]
        if value is None:
            result['values'][modality] = None
            continue
        value = np.asarray(value, dtype=np.float64).copy()
        count = int(round(intensity * len(value)))
        if count:
            value[rng.choice(len(value), size=count, replace=False)] *= -1.0
        result['values'][modality] = value
    return result


def _nested_views(rows: Sequence[Mapping[str, object]], seed: int, max_exposure: int, intensity: float = 0.15) -> np.ndarray:
    rng = np.random.RandomState(seed * 65537 + 20)
    output = np.empty((len(rows), max_exposure), dtype=object)
    for episode, row in enumerate(rows):
        for view in range(max_exposure):
            present = [modality for modality in MODALITIES if rng.rand() >= 0.30]
            if not present:
                present = [MODALITIES[view % len(MODALITIES)]]
            observation = _observation(row, present)
            if view % 2:
                observation = _corrupt(observation, rng, intensity)
            output[episode, view] = observation
    return output


def _cohort_observations(rows: Sequence[Mapping[str, object]], seed: int, intensity: float) -> dict[str, list[dict[str, object]]]:
    rng = np.random.RandomState(seed * 1009 + 20)
    result = {cohort: [] for cohort in COHORTS}
    for index, row in enumerate(rows):
        complete = _observation(row, MODALITIES)
        partial = _observation(row, ('age', 'graph'))
        result['complete_clean'].append({'observation': complete, 'target': index})
        result['identifying_partial_clean'].append({'observation': partial, 'target': index})
        result['identifying_partial_corrupted'].append({'observation': _corrupt(partial, rng, intensity), 'target': index})
        result['fundamentally_ambiguous'].append({'observation': _observation(row, ('role', 'graph')), 'target': None})
        values = {modality: rng.choice((-1.0, 1.0), size=MODALITY_WIDTH) for modality in MODALITIES}
        result['valid_unstored'].append({'observation': {'values': values, 'context': None}, 'target': None})
        result['conflicting'].append({'observation': {'values': {
            'age': np.zeros(MODALITY_WIDTH),
            'role': rows[(index + 1) % len(rows)]['modalities']['role'].copy(),
            'graph': rows[(index + 2) % len(rows)]['modalities']['graph'].copy(),
        }, 'context': None}, 'target': None})
    return result


def _candidate_audit(rows: Sequence[Mapping[str, object]], queries: Sequence[Mapping[str, object]], corrupted: bool = False, intensity: float = 0.15) -> dict[str, object]:
    counts = []
    for query in queries:
        matches = []
        for index, row in enumerate(rows):
            compatible = True
            for modality in MODALITIES:
                value = query['observation']['values'][modality]
                if value is None:
                    continue
                target_value = row['modalities'][modality]
                differences = int(np.count_nonzero(np.asarray(value) != np.asarray(target_value)))
                if corrupted:
                    allowed = int(round(intensity * MODALITY_WIDTH))
                    if differences > allowed:
                        compatible = False
                        break
                elif differences:
                    compatible = False
                    break
            if compatible:
                matches.append(index)
        counts.append(len(matches))
    return {"query_count": len(counts), "candidate_count_mean": float(np.mean(counts)) if counts else 0.0,
            "candidate_count_histogram": {str(count): int(sum(value == count for value in counts)) for count in sorted(set(counts))},
            "unique_candidate_rate": float(np.mean([count == 1 for count in counts])) if counts else 0.0,
            "zero_candidate_rate": float(np.mean([count == 0 for count in counts])) if counts else 0.0}


def _encode(observation: Mapping[str, object], representation: str, dimension: int, learned: Mapping[str, np.ndarray], dev_seed: int) -> np.ndarray:
    from tools.run_iteration019_capacity_binding import _random_config
    config = _random_config(representation, dimension, dev_seed, learned)
    return _encode_one(observation, representation, dimension, config)


def _rls(train_x: np.ndarray, train_y: np.ndarray, delta: float = 1e-6) -> np.ndarray:
    inverse_covariance = np.eye(train_x.shape[1]) / delta
    weights = np.zeros((train_x.shape[1], train_y.shape[1]))
    for cue, target in zip(train_x, train_y):
        gain = inverse_covariance @ cue / (1.0 + cue @ inverse_covariance @ cue)
        weights += np.outer(gain, target - cue @ weights)
        inverse_covariance -= np.outer(gain, cue @ inverse_covariance)
    return weights


def _lms(train_x: np.ndarray, train_y: np.ndarray, eta: float = 0.5, exposures: int = 1) -> np.ndarray:
    weights = np.zeros((train_x.shape[1], train_y.shape[1]))
    for _ in range(exposures):
        for cue, target in zip(train_x, train_y):
            weights += eta * np.outer(cue, target - cue @ weights) / max(float(cue @ cue), 1e-12)
    return weights


def _kernel_ridge(train_x: np.ndarray, train_y: np.ndarray, query_x: np.ndarray, alpha: float = 1e-3, sigma: float = 1.0) -> np.ndarray:
    train_x = np.asarray(train_x, dtype=np.float64)
    query_x = np.asarray(query_x, dtype=np.float64)
    train_norm = np.sum(train_x * train_x, axis=1)
    gram = np.exp(-(train_norm[:, None] + train_norm[None, :] - 2 * train_x @ train_x.T) / (2 * sigma * sigma))
    coefficients = np.linalg.solve(gram + alpha * np.eye(len(train_x)), train_y)
    query_norm = np.sum(query_x * query_x, axis=1)
    kernel = np.exp(-(query_norm[:, None] + train_norm[None, :] - 2 * query_x @ train_x.T) / (2 * sigma * sigma))
    return kernel @ coefficients


def _predict_ridge(weights: np.ndarray, cue: np.ndarray) -> np.ndarray:
    return np.r_[cue, 1.0] @ weights


def _calibrate_threshold(dev_rows: Sequence[Mapping[str, object]], representation: str, dimension: int, learned: Mapping[str, np.ndarray], dev_seed: int) -> float:
    complete = np.stack([_encode(_observation(row, MODALITIES), representation, dimension, learned, dev_seed) for row in dev_rows])
    rng = np.random.RandomState(dev_seed * 3331)
    margins = []
    for row in dev_rows:
        partial = _observation(row, ('age', 'graph'))
        cue = _encode(partial, representation, dimension, learned, dev_seed)
        margins.append(float(np.sort(complete @ cue)[-1] - np.sort(complete @ cue)[-2]))
    for _ in range(len(dev_rows)):
        cue = _encode({'values': {'age': rng.choice((-1.0, 1.0), size=MODALITY_WIDTH), 'role': rng.choice((-1.0, 1.0), size=MODALITY_WIDTH), 'graph': rng.choice((-1.0, 1.0), size=MODALITY_WIDTH)}, 'context': None}, representation, dimension, learned, dev_seed)
        margins.append(float(np.sort(complete @ cue)[-1] - np.sort(complete @ cue)[-2]))
    return float(np.quantile(margins[:len(dev_rows)], 0.05))


def _pairwise(values: Sequence[float]) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    if not values.size:
        return {'mean': 0.0, 'ci95_low': 0.0, 'ci95_high': 0.0}
    mean = float(np.mean(values))
    se = float(np.std(values, ddof=1) / np.sqrt(len(values))) if len(values) > 1 else 0.0
    return {'mean': mean, 'ci95_low': mean - 1.96 * se, 'ci95_high': mean + 1.96 * se}


def _metrics(predictions: Sequence[np.ndarray], targets: Sequence[np.ndarray]) -> dict[str, float]:
    nres = [_nre(prediction, target) for prediction, target in zip(predictions, targets)]
    cosines = [_cosine(prediction, target) for prediction, target in zip(predictions, targets)]
    return {"mean_nre": float(np.mean(nres)), "mean_cosine": float(np.mean(cosines))}


def _run_condition(seed: int, dev_seed: int, load: int, dimension: int, corruption_intensity: float) -> dict[str, object]:
    started = time.perf_counter()
    rows = _make_rows(seed, load, 17020)
    payload = _make_payload(seed, load)
    learned = _fit_development(dev_seed, 17020)
    complete_observations = [_observation(row, MODALITIES) for row in rows]
    nested = _nested_views(rows, seed, 16, 0.15)
    cohorts = _cohort_observations(rows, seed + 1000, corruption_intensity)
    output = {"seed": seed, "development_seed": dev_seed, "load": load, "dimension": dimension,
              "corruption_intensity": corruption_intensity, "recurrence_scale": 0.0, "mirp_enabled": False,
              "representations": {}, "identifiability_audit": {}}

    dev_rows = _make_rows(dev_seed, 32, 17020)
    for cohort in COHORTS:
        corrupted = cohort == "identifying_partial_corrupted"
        output["identifiability_audit"][cohort] = _candidate_audit(rows, cohorts[cohort], corrupted, corruption_intensity)

    for representation in REPRESENTATIONS:
        stored_complete = np.stack([_encode(observation, representation, dimension, learned, dev_seed) for observation in complete_observations])
        complete_ridge = _ridge(stored_complete, payload, alpha=1e-3)
        threshold = _calibrate_threshold(dev_rows, representation, dimension, learned, dev_seed)
        singular = np.linalg.svd(stored_complete - np.mean(stored_complete, axis=0), compute_uv=False)
        representation_output = {"exposure_results": {}, "spectrum": {"singular_values": singular[:min(16, len(singular))].tolist(),
                                                                        "effective_rank": float(np.sum(singular) ** 2 / max(float(np.sum(singular ** 2)), 1e-12)),
                                                                        "complete_ridge_operator_norm": float(np.linalg.norm(complete_ridge, ord=2)),
                                                                        "development_confidence_threshold": threshold},
                                 "persistent_model_bytes": int(stored_complete.nbytes + complete_ridge.nbytes)}

        for exposure in EXPOSURES:
            flat_observations = [observation for episode in range(load) for observation in nested[episode, :exposure]]
            flat_codes = np.stack([_encode(observation, representation, dimension, learned, dev_seed) for observation in flat_observations])
            repeated_payload = np.repeat(payload, exposure, axis=0)

            multiview_ridge = _ridge(flat_codes, repeated_payload, alpha=1e-3)
            rls_weights = _rls(flat_codes, repeated_payload)
            lms_weights = _lms(flat_codes, repeated_payload, eta=0.5)
            canonical_mapping = _ridge(flat_codes, np.repeat(stored_complete, exposure, axis=0), alpha=1e-3)

            mask_codes = {}
            mask_payload_indices = {}
            for episode in range(load):
                for observation in nested[episode, :exposure]:
                    key = _mask_key(observation)
                    mask_codes.setdefault(key, []).append(_encode(observation, representation, dimension, learned, dev_seed))
                    mask_payload_indices.setdefault(key, []).append(payload[episode])

            mask_ridge = {}
            for key, codes in mask_codes.items():
                mask_ridge[key] = _ridge(np.stack(codes), np.stack(mask_payload_indices[key]), alpha=1e-3)

            mask_features = []
            for observation in flat_observations:
                key = _mask_key(observation)
                mask_features.append([1.0 if key == candidate else 0.0 for candidate in ('111', '110', '101', '011', '100', '010', '001')])
            conditioned_training = np.c_[flat_codes, np.asarray(mask_features, dtype=np.float64)]
            mask_conditioned_ridge = _ridge(conditioned_training, repeated_payload, alpha=1e-3)

            kernel_predictions = {}
            decoder_output = {}
            for decoder in DECODERS:
                decoder_output[decoder] = {cohort: {"predictions": [], "targets": [], "nres": [], "cosines": [], "accepted": [], "recall": [], "stored_code_similarity": [], "competing_code_similarity": [], "cue_distance": [], "cue_cosine": [], "complete_code_error": [], "cue_mismatch_error": [], "decoder_operator_norm": None} for cohort in COHORTS}

            kernel_fitted_predictions = {}
            all_queries = []
            for cohort in COHORTS:
                all_queries.extend((cohort, query) for query in cohorts[cohort])
            query_codes = np.stack([_encode(query['observation'], representation, dimension, learned, dev_seed) for _, query in all_queries])
            kernel_values = _kernel_ridge(flat_codes, repeated_payload, query_codes)

            for query_index, (cohort, query) in enumerate(all_queries):
                cue = query_codes[query_index]
                target = query['target']
                complete_code = stored_complete[target] if target is not None else None
                scores = stored_complete @ cue
                margin = float(np.sort(scores)[-1] - np.sort(scores)[-2]) if len(scores) > 1 else 0.0
                accepted = bool(margin >= threshold)
                rank = int(np.argsort(-scores, kind='stable')[0])

                complete_prediction = _predict_ridge(complete_ridge, complete_code) if complete_code is not None else None
                complete_error = _nre(complete_prediction, payload[target]) if target is not None and complete_code is not None else None

                predictions = {
                    'complete_view_ridge': _predict_ridge(complete_ridge, cue),
                    'multiview_ridge': _predict_ridge(multiview_ridge, cue),
                    'sequential_rls': cue @ rls_weights,
                    'normalized_lms': cue @ lms_weights,
                    'kernel_ridge': kernel_values[query_index],
                    'nearest_neighbor_candidate': payload[rank],
                    'true_complete_code_oracle': complete_prediction if complete_prediction is not None else payload[rank],
                }
                canonical_completed = np.r_[cue, 1.0] @ canonical_mapping
                predictions['canonical_completion'] = _predict_ridge(complete_ridge, canonical_completed)

                key = _mask_key(query['observation'])
                predictions['mask_specific_ridge'] = _predict_ridge(mask_ridge[key], cue) if key in mask_ridge else _predict_ridge(mask_ridge.get('111', multiview_ridge), cue)
                key_index = ('111', '110', '101', '011', '100', '010', '001').index(key) if key in ('111', '110', '101', '011', '100', '010', '001') else 0
                conditioned_cue = np.r_[cue, np.asarray([1.0 if index == key_index else 0.0 for index in range(7)]), 1.0]
                predictions['mask_conditioned_ridge'] = conditioned_cue @ mask_conditioned_ridge

                for decoder, prediction in predictions.items():
                    metric = decoder_output[decoder][cohort]
                    if target is not None:
                        nre = _nre(prediction, payload[target])
                        cosine = _cosine(prediction, payload[target])
                        metric['nres'].append(nre)
                        metric['cosines'].append(cosine)
                        metric['recall'].append(float(rank == target))
                        metric['stored_code_similarity'].append(float(scores[target]))
                        metric['competing_code_similarity'].append(float(np.max(np.delete(scores, target))) if len(scores) > 1 else float(scores[target]))
                        metric['cue_distance'].append(float(np.linalg.norm(cue - stored_complete[target])))
                        metric['cue_cosine'].append(float(_cosine(cue, stored_complete[target])))
                        metric['complete_code_error'].append(complete_error)
                        mismatch = prediction - _predict_ridge(complete_ridge, cue)
                        metric['cue_mismatch_error'].append(float(np.linalg.norm(mismatch)))
                    metric['accepted'].append(float(accepted))

            for decoder in DECODERS:
                weights = {
                    'complete_view_ridge': complete_ridge,
                    'multiview_ridge': multiview_ridge,
                    'sequential_rls': rls_weights,
                    'normalized_lms': lms_weights,
                    'kernel_ridge': None,
                    'canonical_completion': complete_ridge,
                    'mask_specific_ridge': list(mask_ridge.values())[0] if mask_ridge else multiview_ridge,
                    'mask_conditioned_ridge': mask_conditioned_ridge,
                    'nearest_neighbor_candidate': None,
                    'true_complete_code_oracle': complete_ridge,
                }[decoder]
                decoder_output[decoder]['operator_norm'] = float(np.linalg.norm(weights, ord=2)) if weights is not None else 0.0

            exposure_metrics = {}
            for decoder in DECODERS:
                cohort_metrics = {}
                for cohort in COHORTS:
                    values = decoder_output[decoder][cohort]
                    labelled = bool(values['nres'])
                    accepted_correct = [1.0 for nre, was_accepted in zip(values['nres'], values['accepted']) if was_accepted and nre is not None]
                    cohort_metrics[cohort] = {
                        'query_count': len(cohorts[cohort]),
                        'mean_nre': float(np.mean(values['nres'])) if labelled else None,
                        'mean_cosine': float(np.mean(values['cosines'])) if labelled else None,
                        'identifying_recall_at_1': float(np.mean(values['recall'])) if labelled else None,
                        'accepted_rate': float(np.mean(values['accepted'])) if values['accepted'] else 0.0,
                        'accepted_correct_rate': float(np.mean([row for row in accepted_correct])) if accepted_correct else 0.0,
                        'mean_stored_code_similarity': float(np.mean(values['stored_code_similarity'])) if values['stored_code_similarity'] else None,
                        'mean_competing_code_similarity': float(np.mean(values['competing_code_similarity'])) if values['competing_code_similarity'] else None,
                        'mean_cue_distance': float(np.mean(values['cue_distance'])) if values['cue_distance'] else None,
                        'mean_cue_cosine': float(np.mean(values['cue_cosine'])) if values['cue_cosine'] else None,
                        'mean_complete_code_error': float(np.mean(values['complete_code_error'])) if values['complete_code_error'] else None,
                        'mean_cue_mismatch_error': float(np.mean(values['cue_mismatch_error'])) if values['cue_mismatch_error'] else None,
                        'decoder_operator_norm': decoder_output[decoder]['operator_norm'],
                    }
                exposure_metrics[decoder] = cohort_metrics

            representation_output['exposure_results'][str(exposure)] = exposure_metrics
        output['representations'][representation] = representation_output

    output['elapsed_seconds'] = float(time.perf_counter() - started)
    output['process_peak_rss_bytes'] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    return output


def _aggregate(records: Sequence[Mapping[str, object]]) -> dict[str, object]:
    aggregate = {}
    for representation in REPRESENTATIONS:
        aggregate[representation] = {}
        for exposure in EXPOSURES:
            aggregate[representation][str(exposure)] = {}
            for decoder in DECODERS:
                cohort_values = {cohort: [] for cohort in COHORTS}
                recall_values = {cohort: [] for cohort in COHORTS}
                for record in records:
                    for cohort in COHORTS:
                        metrics = record['representations'][representation]['exposure_results'][str(exposure)][decoder][cohort]
                        if metrics['mean_nre'] is not None:
                            cohort_values[cohort].append(metrics['mean_nre'])
                        if metrics['identifying_recall_at_1'] is not None:
                            recall_values[cohort].append(metrics['identifying_recall_at_1'])
                aggregate[representation][str(exposure)][decoder] = {
                    cohort: {"nre": _pairwise(cohort_values[cohort]), "recall": _pairwise(recall_values[cohort])}
                    for cohort in COHORTS
                }
    return aggregate


def _render(summary: Mapping[str, object]) -> str:
    lines = ["# NEURO-RAG Iteration 020C run summary", "", f"Run: `{summary['run_id']}`", "", "Recurrence scale is 0.0. MIRP is disabled.", "", "## Clean identifying partial NRE"]
    lines.append("| Representation | Decoder | 1 view | 4 view | 16 view |")
    lines.append("|---|---|---:|---:|---:|")
    for representation in REPRESENTATIONS:
        for decoder in DECODERS:
            def mean(exposure: str) -> float:
                return summary['aggregate'][representation][exposure][decoder]['identifying_partial_clean']['nre']['mean']
            lines.append(f"| {representation} | {decoder} | {mean('1'):.4f} | {mean('4'):.4f} | {mean('16'):.4f} |")
    lines.extend(["", "## Scope", "", "All decoders are aggregated independently. Oracle complete-code and candidate-bank entries are diagnostic baselines only."])
    return '\n'.join(lines) + '\n'


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/iteration020c_decoder_geometry.example.json')
    parser.add_argument('--profile', choices=('smoke', 'confirmatory', 'full'), default='smoke')
    parser.add_argument('--output-root', default='outputs/iteration020c_decoder_geometry')
    args = parser.parse_args()
    config = json.loads((ROOT / args.config).read_text(encoding='utf-8'))
    profile = config['profiles'][args.profile]

    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    run_dir = ROOT / args.output_root / stamp
    run_dir.mkdir(parents=True, exist_ok=True)

    records = []
    combinations = [(seed, dev_seed, load, dimension) for seed, dev_seed in zip(profile['evaluation_seeds'], profile['development_seeds']) for load in profile['loads'] for dimension in profile['dimensions']]
    for seed, dev_seed, load, dimension in combinations:
        record = _run_condition(seed, dev_seed, load, dimension, profile['corruption_intensity'])
        records.append(record)
        _json_write(run_dir / f'seed_{seed}_load_{load}_dim_{dimension}.json', record)

    summary = {'run_id': f'iteration020c-{args.profile}-{stamp}', 'profile': args.profile,
               'recurrence_scale': 0.0, 'mirp_enabled': False,
               'aggregate': _aggregate(records),
               'records': [str(run_dir / f'seed_{seed}_load_{load}_dim_{dimension}.json') for seed, dev_seed, load, dimension in combinations]}
    _json_write(run_dir / 'summary.json', summary)
    (run_dir / 'summary.md').write_text(_render(summary), encoding='utf-8')
    print(run_dir / 'summary.json')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
