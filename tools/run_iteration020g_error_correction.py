#!/usr/bin/env python3
"""Iteration 020G: error-correcting associative binding and membership verification."""
from __future__ import annotations

import argparse
import json
import math
import pickle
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
    _random_config,
)
from tools.run_iteration020d_bank_free_memory import _make_payload, _nre

REPRESENTATIONS = ("maskaware_raw", "random_fourier", "learned_sparse_competitive")


def _json_write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    temporary.replace(path)


def _codebook_distance_analysis(rows: Sequence[Mapping[str, object]]) -> dict[str, object]:
    output = {}
    for modality in MODALITIES:
        codes = np.stack([np.asarray(row['modalities'][modality], dtype=np.float64) for row in rows])
        distances = []
        nearest = []
        second_nearest = []
        for index, code in enumerate(codes):
            current = np.count_nonzero(codes != code, axis=1)
            current[index] = MODALITY_WIDTH + 1
            ordered = np.sort(current)
            nearest.append(int(ordered[0]))
            second_nearest.append(int(ordered[1]))
        for index in range(len(codes)):
            for other in range(index + 1, len(codes)):
                distances.append(int(np.count_nonzero(codes[index] != codes[other])))
        distance_array = np.asarray(distances, dtype=np.int64)
        minimum = int(distance_array.min()) if distance_array.size else MODALITY_WIDTH
        histogram = {str(distance): int(np.count_nonzero(distance_array == distance)) for distance in sorted(set(distance_array.tolist()))}
        output[modality] = {
            'vocabulary_size': len(codes),
            'representation_width': MODALITY_WIDTH,
            'minimum_hamming_distance': minimum,
            'nearest_codeword_distances': nearest,
            'second_nearest_codeword_distances': second_nearest,
            'nearest_minimum': int(min(nearest)),
            'second_nearest_minimum': int(min(second_nearest)),
            'guaranteed_error_correction_radius': int(max(0, (minimum - 1) // 2)),
            'pairwise_hamming_histogram': histogram,
            'pair_count': int(distance_array.size),
            'collision_probability': float(np.mean([1.0 if distance == 0 else 0.0 for distance in distance_array])),
            'mean_hamming_distance': float(distance_array.mean()) if distance_array.size else 0.0,
        }
    return output


def _corruption_channel_likelihood(difference: int, width: int, intensity: float) -> float:
    difference = int(difference)
    if difference > width:
        return 0.0
    return float(math.comb(width, difference) * (intensity ** difference) * ((1.0 - intensity) ** (width - difference)))


def _nearest_codeword_correction(observation: Mapping[str, object], rows: Sequence[Mapping[str, object]]) -> dict[str, object]:
    corrected = {'values': {}, 'context': None}
    for modality in MODALITIES:
        observed = observation['values'][modality]
        if observed is None:
            corrected['values'][modality] = None
            continue
        observed = np.asarray(observed, dtype=np.float64)
        codes = np.stack([np.asarray(row['modalities'][modality], dtype=np.float64) for row in rows])
        distances = np.count_nonzero(codes != observed, axis=1)
        corrected['values'][modality] = codes[int(np.argmin(distances))].copy()
    context = observation.get('context')
    corrected['context'] = None if context is None else np.asarray(context, dtype=np.float64).copy()
    return corrected


def _oracle_observation_correction(observation: Mapping[str, object], target_row: Mapping[str, object]) -> dict[str, object]:
    corrected = {'values': {}, 'context': None}
    for modality in MODALITIES:
        observed = observation['values'][modality]
        corrected['values'][modality] = None if observed is None else np.asarray(target_row['modalities'][modality], dtype=np.float64).copy()
    context = observation.get('context')
    corrected['context'] = None if context is None else np.asarray(context, dtype=np.float64).copy()
    return corrected


def _corruption_compatible_oracle(query: Mapping[str, object], rows: Sequence[Mapping[str, object]], intensity: float,
                                  unsupported_prior: float = 0.10) -> dict[str, object]:
    observed = query['observation'] if 'observation' in query else query
    expected_flips = int(round(intensity * MODALITY_WIDTH))
    candidates = []
    likelihoods = []
    for index, row in enumerate(rows):
        compatible = True
        likelihood = 1.0
        for modality in MODALITIES:
            value = observed['values'][modality]
            if value is None:
                continue
            difference = int(np.count_nonzero(np.asarray(value, dtype=np.float64) != np.asarray(row['modalities'][modality], dtype=np.float64)))
            if difference != expected_flips:
                compatible = False
                break
            likelihood *= _corruption_channel_likelihood(difference, MODALITY_WIDTH, intensity)
        if compatible:
            candidates.append(index)
            likelihoods.append(likelihood)
    if not candidates:
        return {'candidate_indices': [], 'posterior': [unsupported_prior], 'candidate_count': 0,
                'supported': False, 'unsupported_probability': 1.0,
                'maximum_identity_accuracy': 0.0, 'oracle_risk_coverage': 0.0}

    supported_prior = 1.0 - unsupported_prior
    posterior = np.asarray(likelihoods, dtype=np.float64)
    posterior /= posterior.sum()
    posterior *= supported_prior
    posterior = np.concatenate((posterior, np.asarray([unsupported_prior])))
    return {'candidate_indices': candidates, 'posterior': posterior.tolist(),
            'candidate_count': len(candidates), 'supported': True,
            'unsupported_probability': unsupported_prior,
            'maximum_identity_accuracy': float(np.max(posterior[:-1])),
            'oracle_risk_coverage': 1.0 - unsupported_prior}


def _encode(observation: Mapping[str, object], representation: str, dimension: int,
            learned: Mapping[str, np.ndarray], seed: int) -> np.ndarray:
    config = _random_config(representation, dimension, seed, learned)
    return _encode_one(observation, representation, dimension, config)


def _corrupt_observation(observation: Mapping[str, object], rng: np.random.RandomState, intensity: float) -> dict[str, object]:
    result = {'values': {}, 'context': None}
    count = int(round(intensity * MODALITY_WIDTH))
    for modality in MODALITIES:
        value = observation['values'][modality]
        if value is None:
            result['values'][modality] = None
            continue
        copied = np.asarray(value, dtype=np.float64).copy()
        if count:
            indices = rng.choice(len(copied), size=min(count, len(copied)), replace=False)
            copied[indices] *= -1.0
        result['values'][modality] = copied
    return result


def _risk_metrics(labelled: Sequence[Mapping[str, object]]) -> dict[str, object]:
    positives = [row for row in labelled if row['target'] is not None]
    negatives = [row for row in labelled if row['target'] is None]
    accepted_correct = [row for row in labelled if row['accepted'] and row['target'] is not None and row['correct']]
    return {
        'identifying_coverage': float(np.mean([row['accepted'] for row in positives])) if positives else 0.0,
        'accepted_correct_rate': float(len(accepted_correct) / len(positives)) if positives else 0.0,
        'false_acceptance_rate': float(np.mean([row['accepted'] for row in negatives])) if negatives else 0.0,
    }


def _serialization_name(run_id: str, representation: str, decoder: str, seed: int, load: int,
                        dimension: int, corruption: float, exposure: int) -> str:
    return f"model_{run_id}_{representation}_{decoder}_seed{seed}_load{load}_dim{dimension}_corr{corruption:.2f}_exp{exposure}.pkl"


def _run_seed(seed: int, development_seed: int, load: int, dimension: int,
              corruption_intensity: float, run_id: str, run_dir: Path) -> dict[str, object]:
    started = time.perf_counter()
    rows = _make_rows(seed, load)
    development_rows = _make_rows(development_seed, 32)
    payload = _make_payload(seed, load)
    development_payload = _make_payload(development_seed, 32)
    learned = _fit_development(development_seed)

    clean_identifying = np.stack([_encode(_observation(row, ('age', 'graph')), 'maskaware_raw', dimension, learned, development_seed) for row in rows])

    output = {'seed': seed, 'development_seed': development_seed, 'load': load,
              'dimension': dimension, 'corruption_intensity': corruption_intensity,
              'recurrence_scale': 0.0, 'mirp_enabled': False,
              'codebook': _codebook_distance_analysis(rows), 'representations': {}}

    for representation in REPRESENTATIONS:
        complete_codes = np.stack([_encode(_observation(row, MODALITIES), representation, dimension, learned, development_seed) for row in rows])
        complete_weights = _ridge(complete_codes, payload, alpha=1e-3)

        clean_codes = np.stack([_encode(_observation(row, ('age', 'graph')), representation, dimension, learned, development_seed) for row in rows])
        clean_weights = _ridge(clean_codes, payload, alpha=1e-3)

        rng = np.random.RandomState(seed * 7717 + int(corruption_intensity * 1000))
        augmented_codes = []
        augmented_payload = []
        for episode_index, row in enumerate(rows):
            for repeat in range(4):
                observation = _observation(row, ('age', 'graph'))
                corrupted = _corrupt_observation(observation, rng, corruption_intensity)
                augmented_codes.append(_encode(corrupted, representation, dimension, learned, development_seed))
                augmented_payload.append(payload[episode_index])
        augmented_weights = _ridge(np.stack(augmented_codes), np.stack(augmented_payload), alpha=1e-3)

        covariance = clean_codes.T @ clean_codes / max(len(clean_codes), 1)
        inverse_covariance = np.linalg.pinv(covariance + 1e-3 * np.eye(covariance.shape[0]))

        stage_output = {}
        query_rng = np.random.RandomState(seed * 991 + 20)
        for index, row in enumerate(rows):
            clean_observation = _observation(row, ('age', 'graph'))
            corrupted_observation = _corrupt_observation(clean_observation, query_rng, corruption_intensity)
            oracle_observation = _oracle_observation_correction(corrupted_observation, row)
            nearest_observation = _nearest_codeword_correction(corrupted_observation, rows)

            stage_observations = {
                'complete': _observation(row, MODALITIES),
                'clean_identifying': clean_observation,
                'corrupted_identifying': corrupted_observation,
                'oracle_corrected': oracle_observation,
                'nearest_codeword_corrected': nearest_observation,
            }

            stage_predictions = {}
            stage_nres = {}
            for stage_name, observation in stage_observations.items():
                cue = _encode(observation, representation, dimension, learned, development_seed)
                prediction = np.r_[cue, 1.0] @ augmented_weights
                stage_predictions[stage_name] = prediction.tolist()
                stage_nres[stage_name] = _nre(prediction, payload[index])

            target_recovery = {}
            for stage_name in ('corrupted_identifying', 'oracle_corrected', 'nearest_codeword_corrected'):
                target_recovery[stage_name] = _nre(
                    np.asarray(stage_predictions[stage_name]), payload[index]
                )

            stage_output[str(index)] = {
                'training_overlap': bool(np.array_equal(clean_observation['values']['age'], row['modalities']['age'])),
                'nre': stage_nres,
                'target_recovery_nre': target_recovery,
            }

        oracle = []
        unstored = []
        valid_unstored = {'values': {'age': np.zeros(MODALITY_WIDTH),
                                     'role': np.zeros(MODALITY_WIDTH),
                                     'graph': np.zeros(MODALITY_WIDTH)}, 'context': None}
        for index, row in enumerate(rows):
            corrupted = _corrupt_observation(_observation(row, ('age', 'graph')), query_rng, corruption_intensity)
            oracle.append(_corruption_compatible_oracle(corrupted, rows, corruption_intensity))

        negative_matches = []
        for index, row in enumerate(rows):
            negative_matches.append(sum(
                np.array_equal(valid_unstored['values'][modality], stored['modalities'][modality])
                for modality in MODALITIES
                for stored in rows
            ))

        covariance_scores = []
        for row in rows:
            cue = _encode(_observation(row, ('age', 'graph')), representation, dimension, learned, development_seed)
            covariance_scores.append(float(cue @ inverse_covariance @ cue))

        model = {
            'schema_version': 'neuro-rag-020g-v1',
            'representation': representation,
            'decoder': 'corruption_augmented_identifying_ridge',
            'run_id': run_id,
            'seed': seed,
            'load': load,
            'dimension': dimension,
            'feature_dimension': dimension,
            'exposure': 16,
            'encoder': {'kind': representation, 'dimension': dimension, 'development_seed': development_seed},
            'feature_expansion': {'kind': 'identity', 'dimension': dimension},
            'decoder_parameters': {'weights': augmented_weights},
            'confidence_parameters': {'covariance_inverse': inverse_covariance,
                                      'covariance_threshold': float(np.quantile(covariance_scores, 0.05))},
        }
        filename = _serialization_name(run_id, representation, 'augmented_identifying_ridge', seed,
                                        load, dimension, corruption_intensity, 16)
        path = run_dir / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL))

        reloaded = pickle.loads(path.read_bytes())
        parity = True
        for index, row in enumerate(rows[:5]):
            cue = _encode(_observation(row, ('age', 'graph')), representation, dimension, learned, development_seed)
            original = np.r_[cue, 1.0] @ model['decoder_parameters']['weights']
            restored = np.r_[cue, 1.0] @ reloaded['decoder_parameters']['weights']
            parity = parity and bool(np.allclose(original, restored))

        mean_clean = float(np.mean([item['nre']['clean_identifying'] for item in stage_output.values()]))
        mean_corrupted = float(np.mean([item['nre']['corrupted_identifying'] for item in stage_output.values()]))
        mean_oracle = float(np.mean([item['nre']['oracle_corrected'] for item in stage_output.values()]))
        mean_nearest = float(np.mean([item['nre']['nearest_codeword_corrected'] for item in stage_output.values()]))

        output['representations'][representation] = {
            'stagewise': stage_output,
            'summary': {
                'clean_identifying_mean_nre': mean_clean,
                'corrupted_identifying_mean_nre': mean_corrupted,
                'oracle_corrected_mean_nre': mean_oracle,
                'nearest_codeword_corrected_mean_nre': mean_nearest,
                'oracle_recovery_improvement': mean_corrupted - mean_oracle,
                'nearest_recovery_improvement': mean_corrupted - mean_nearest,
            },
            'oracle': {
                'mean_candidate_count': float(np.mean([item['candidate_count'] for item in oracle])),
                'unsupported_count': sum(not item['supported'] for item in oracle),
                'mean_maximum_identity_accuracy': float(np.mean([item['maximum_identity_accuracy'] for item in oracle])),
                'mean_risk_coverage': float(np.mean([item['oracle_risk_coverage'] for item in oracle])),
            },
            'membership': {
                'covariance_scores': covariance_scores,
                'cached_inverse_covariance_shape': list(inverse_covariance.shape),
                'valid_unstored_exact_match_count': int(sum(negative_matches)),
            },
            'serialization': {
                'path': str(path),
                'bytes': int(path.stat().st_size),
                'full_prediction_parity': parity,
            },
        }

    output['elapsed_seconds'] = float(time.perf_counter() - started)
    output['process_peak_rss_bytes'] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    return output


def _render(summary: Mapping[str, object]) -> str:
    lines = ['# NEURO-RAG Iteration 020G summary', '', f"Run: `{summary['run_id']}`", '',
             'Recurrence scale is 0.0. MIRP is disabled.', '',
             '## Stage-wise reconstruction', '',
             '| Representation | Clean NRE | Corrupted NRE | Oracle-corrected NRE | Nearest-corrected NRE |',
             '|---|---:|---:|---:|---:|']
    for record in summary['records']:
        for representation, result in record['representations'].items():
            stage = result['summary']
            lines.append(f"| {representation} | {stage['clean_identifying_mean_nre']:.4f} | {stage['corrupted_identifying_mean_nre']:.4f} | {stage['oracle_corrected_mean_nre']:.4f} | {stage['nearest_codeword_corrected_mean_nre']:.4f} |")
    lines.extend(['', '## Status', '',
                  'If oracle correction closes the corrupted-cue gap, investigate correction. Otherwise localize the failure to representation or decoder capacity.'])
    return '\n'.join(lines) + '\n'


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/iteration020g_error_correction.example.json')
    parser.add_argument('--profile', choices=('smoke', 'confirmatory'), default='smoke')
    parser.add_argument('--output-root', default='outputs/iteration020g_error_correction')
    args = parser.parse_args()
    config = json.loads((ROOT / args.config).read_text(encoding='utf-8'))
    profile = config['profiles'][args.profile]
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    run_id = f"iteration020g-{args.profile}-{stamp}"
    run_dir = ROOT / args.output_root / stamp
    run_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for seed, development_seed in zip(profile['evaluation_seeds'], profile['development_seeds']):
        for load in profile['loads']:
            for dimension in profile['dimensions']:
                for corruption_intensity in profile['corruption_intensities']:
                    record = _run_seed(seed, development_seed, load, dimension,
                                       corruption_intensity, run_id, run_dir)
                    records.append(record)
                    name = f"seed{seed}_dev{development_seed}_load{load}_dim{dimension}_corr{corruption_intensity:.2f}.json"
                    _json_write(run_dir / name, record)

    summary = {'run_id': run_id, 'profile': args.profile,
               'recurrence_scale': 0.0, 'mirp_enabled': False,
               'gate_targets': config['gate_targets'], 'records': records}
    _json_write(run_dir / 'summary.json', summary)
    (run_dir / 'summary.md').write_text(_render(summary), encoding='utf-8')
    print(run_dir / 'summary.json')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
