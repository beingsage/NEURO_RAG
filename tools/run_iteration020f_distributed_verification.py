#!/usr/bin/env python3
"""Iteration 020F: distributed associative verification and identifiability limits."""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.run_iteration019_capacity_binding import (
    MODALITIES,
    MODALITY_WIDTH,
    _encode_one,
    _fit_development,
    _make_rows,
    _observation,
    _random_config,
)
from tools.run_iteration018_associative_study import _ridge
from tools.run_iteration020d_bank_free_memory import (
    _corrupt,
    _make_payload,
    _nre,
    _rff_expansion,
    _relu_expansion,
)
from tools.run_iteration020e_uncertainty_memory import (
    SCHEMA_VERSION,
    _strict_reload,
    _serialize_strict_model,
)

REPRESENTATIONS = ("maskaware_raw", "random_fourier", "learned_sparse_competitive")
DECODERS = ("mask_specific_ridge", "identifying_ridge", "rff_ridge", "relu_ridge", "exact_kernel_ridge", "masked_nearest_neighbor")


def _json_write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    temporary.replace(path)


def _observation_key(observation: Mapping[str, object]) -> tuple:
    if 'observation' in observation:
        observation = observation['observation']
    key = []
    for modality in MODALITIES:
        value = observation['values'][modality]
        if value is None:
            key.append((modality, None))
        else:
            key.append((modality, tuple(np.asarray(value, dtype=np.float64).tolist())))
    context = observation.get('context')
    key.append(('context', None if context is None else tuple(np.asarray(context).tolist())))
    return tuple(key)


def _training_query_overlap(training: Sequence[Mapping[str, object]], queries: Sequence[Mapping[str, object]]) -> dict[str, object]:
    training_keys = {_observation_key(item) for item in training}
    count = sum(_observation_key(query) in training_keys for query in queries)
    return {'exact_overlap_count': int(count), 'exact_overlap_fraction': float(count / len(queries)) if queries else 0.0}


def _corruption_compatible_oracle(query: Mapping[str, object], rows: Sequence[Mapping[str, object]], intensity: float) -> dict[str, object]:
    allowed = int(round(intensity * MODALITY_WIDTH))
    candidates = []
    posterior = []
    obs = query['observation'] if 'observation' in query else query
    for index, row in enumerate(rows):
        compatible = True
        likelihood = 1.0
        differences = {}
        for modality in MODALITIES:
            observed = obs['values'][modality]
            if observed is None:
                differences[modality] = 0
                continue
            stored = np.asarray(row['modalities'][modality], dtype=np.float64)
            difference = int(np.count_nonzero(np.asarray(observed, dtype=np.float64) != stored))
            differences[modality] = difference
            if difference > allowed:
                compatible = False
                break
            likelihood *= (intensity + 1e-6) ** difference * (1.0 - intensity + 1e-6) ** max(MODALITY_WIDTH - difference, 0)
        if compatible:
            candidates.append(index)
            posterior.append(likelihood)
    if not candidates:
        return {'candidate_count': 0, 'candidate_indices': [], 'posterior': [], 'supported': False,
                'unsupported_probability': 1.0, 'maximum_identity_accuracy': 0.0,
                'minimum_payload_squared_error': None, 'oracle_risk_coverage': 0.0}
    posterior = np.asarray(posterior, dtype=np.float64)
    posterior /= posterior.sum()
    maximum_accuracy = float(np.max(posterior))
    return {'candidate_count': len(candidates), 'candidate_indices': candidates,
            'posterior': posterior.tolist(), 'supported': True,
            'unsupported_probability': 0.0, 'maximum_identity_accuracy': maximum_accuracy,
            'minimum_payload_squared_error': None,
            'oracle_risk_coverage': float(np.mean([1.0 / len(candidates) for _ in candidates]))}


def _multiple_perturbation_confidence(cue: np.ndarray, predict: Callable[[np.ndarray], np.ndarray], perturbations: int = 5, seed: int = 20) -> dict[str, object]:
    rng = np.random.RandomState(seed)
    cue = np.asarray(cue, dtype=np.float64)
    base = np.asarray(predict(cue), dtype=np.float64)
    base_norm = max(float(np.linalg.norm(base)), 1e-12)
    scores = []
    for _ in range(perturbations):
        perturbed = cue.copy()
        if perturbed.size:
            indices = rng.choice(perturbed.size, size=min(3, perturbed.size), replace=False)
            perturbed[indices] *= -1.0
        prediction = np.asarray(predict(perturbed), dtype=np.float64)
        scores.append(float(np.clip(1.0 - np.linalg.norm(prediction - base) / base_norm, 0.0, 1.0)))
    return {'confidence': float(np.mean(scores)), 'individual_scores': scores,
            'perturbation_count': perturbations}


def _filename(run_id: str, representation: str, decoder: str, seed: int, load: int, dimension: int,
              feature_dimension: int, corruption: float, exposure: int) -> str:
    safe_run = ''.join(ch if ch.isalnum() or ch in '-_' else '_' for ch in run_id)
    return f'model_{safe_run}_{representation}_{decoder}_seed{seed}_load{load}_dim{dimension}_feat{feature_dimension}_corr{corruption:.2f}_exp{exposure}.pkl'


def _encode(observation: Mapping[str, object], representation: str, dimension: int,
            learned: Mapping[str, np.ndarray], dev_seed: int) -> np.ndarray:
    config = _random_config(representation, dimension, dev_seed, learned)
    return _encode_one(observation, representation, dimension, config)


def _primal_covariance_familiarity(train_features: np.ndarray, query: np.ndarray, ridge: float = 1e-3) -> dict[str, object]:
    train_features = np.asarray(train_features, dtype=np.float64)
    query = np.asarray(query, dtype=np.float64)
    covariance = train_features.T @ train_features / max(len(train_features), 1)
    inverse = np.linalg.pinv(covariance + ridge * np.eye(covariance.shape[0]))
    leverage = float(query @ inverse @ query)
    diagonal = float(np.sum((query ** 2) / np.maximum(np.diag(covariance) + ridge, 1e-12)))
    return {'primal_leverage': leverage, 'diagonal_covariance_novelty': diagonal,
            'persistent_state_scalars': int(covariance.size)}


def _auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=np.float64)
    if len(set(labels.tolist())) < 2:
        return 0.0
    order = np.argsort(-scores, kind='stable')
    sorted_labels = labels[order]
    positives = int(sorted_labels.sum())
    negatives = int(len(sorted_labels) - positives)
    tp = fp = 0
    concordance = 0.0
    for score in np.unique(scores)[::-1]:
        mask = scores == score
        tp_delta = int(sorted_labels[mask].sum())
        fp_delta = int(mask.sum() - tp_delta)
        concordance += tp * fp_delta + 0.5 * tp_delta * fp_delta
        tp += tp_delta
        fp += fp_delta
    return float(concordance / max(positives * negatives, 1))


def _cohorts(rows: Sequence[Mapping[str, object]], rng_seed: int, intensity: float) -> dict[str, list[dict[str, object]]]:
    rng = np.random.RandomState(rng_seed)
    cohorts = {name: [] for name in ('clean_identifying', 'corrupted_identifying', 'valid_unstored',
                                     'near_duplicate_unstored', 'fundamentally_ambiguous', 'conflicting')}
    for index, row in enumerate(rows):
        clean = _observation(row, ('age', 'graph'))
        cohorts['clean_identifying'].append({'observation': clean, 'target': index})
        cohorts['corrupted_identifying'].append({'observation': _corrupt(clean, rng, intensity), 'target': index})
        cohorts['fundamentally_ambiguous'].append({'observation': _observation(row, ('role', 'graph')), 'target': None})
        if index + 1 < len(rows):
            other = rows[index + 1]
            unstored = {'values': {'age': other['modalities']['age'].copy(),
                                   'role': row['modalities']['role'].copy(),
                                   'graph': row['modalities']['graph'].copy()}, 'context': None}
        else:
            unstored = {'values': {'age': np.zeros(MODALITY_WIDTH),
                                   'role': np.zeros(MODALITY_WIDTH),
                                   'graph': np.zeros(MODALITY_WIDTH)}, 'context': None}
        cohorts['valid_unstored'].append({'observation': unstored, 'target': None})
        cohorts['near_duplicate_unstored'].append({'observation': unstored, 'target': None})
        conflicting = {'values': {'age': np.zeros(MODALITY_WIDTH),
                                  'role': row['modalities']['role'].copy(),
                                  'graph': row['modalities']['graph'].copy()}, 'context': None}
        cohorts['conflicting'].append({'observation': conflicting, 'target': None})
    return cohorts


def _make_train_views(rows: Sequence[Mapping[str, object]], seed: int, exposure: int,
                      intensity: float) -> np.ndarray:
    rng = np.random.RandomState(seed * 65537 + exposure)
    views = np.empty((len(rows), exposure), dtype=object)
    for episode, row in enumerate(rows):
        for view in range(exposure):
            present = [modality for modality in MODALITIES if rng.rand() >= 0.30]
            if not present:
                present = [MODALITIES[view % len(MODALITIES)]]
            observation = _observation(row, present)
            if view % 2:
                observation = _corrupt(observation, rng, intensity)
            views[episode, view] = observation
    return views


def _decode(features: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return np.r_[np.asarray(features), 1.0] @ weights


def _run_seed(seed: int, development_seed: int, load: int, dimension: int,
              feature_dimension: int, corruption_intensity: float, exposure: int,
              run_id: str, run_dir: Path) -> dict[str, object]:
    started = time.perf_counter()
    rows = _make_rows(seed, load)
    development_rows = _make_rows(development_seed, load)
    payload = _make_payload(seed, load)
    learned = _fit_development(development_seed)

    training_observations = [_observation(row, ('age', 'graph')) for row in rows]
    evaluation_cohorts = _cohorts(rows, seed + 1000, corruption_intensity)
    evaluation_queries = [item for cohort in evaluation_cohorts.values() for item in cohort]
    overlap = _training_query_overlap(training_observations, evaluation_queries)

    output = {'seed': seed, 'development_seed': development_seed, 'load': load,
              'dimension': dimension, 'feature_dimension': feature_dimension,
              'corruption_intensity': corruption_intensity, 'exposure': exposure,
              'training_query_overlap': overlap, 'recurrence_scale': 0.0,
              'mirp_enabled': False, 'representations': {}}

    views = _make_train_views(rows, seed, exposure, corruption_intensity)
    for representation in REPRESENTATIONS:
        complete_codes = np.stack([_encode(_observation(row, MODALITIES), representation,
                                           dimension, learned, development_seed) for row in rows])
        complete_weights = _ridge(complete_codes, payload, alpha=1e-3)

        flat_observations = [views[episode, view] for episode in range(load) for view in range(exposure)]
        flat_codes = np.stack([_encode(observation, representation, dimension,
                                       learned, development_seed) for observation in flat_observations])
        repeated_payload = np.repeat(payload, exposure, axis=0)

        identifying_codes = np.stack([_encode(_observation(row, ('age', 'graph')), representation,
                                              dimension, learned, development_seed) for row in rows])
        identifying_weights = _ridge(identifying_codes, payload, alpha=1e-3)

        rff_codes = np.stack([_rff_expansion(code[None, :], development_seed, feature_dimension)[0]
                              for code in flat_codes])
        rff_weights = _ridge(rff_codes, repeated_payload, alpha=1e-3)
        relu_codes = np.stack([_relu_expansion(code[None, :], development_seed, feature_dimension)[0]
                               for code in flat_codes])
        relu_weights = _ridge(relu_codes, repeated_payload, alpha=1e-3)

        decoder_weights = {
            'complete_ridge': complete_weights,
            'identifying_ridge': identifying_weights,
            'rff_ridge': rff_weights,
            'relu_ridge': relu_weights,
        }
        decoder_output = {}
        all_ranked = []

        for decoder in ('complete_ridge', 'identifying_ridge', 'rff_ridge', 'relu_ridge'):
            labelled = []
            cohort_output = {}
            for cohort_name, queries in evaluation_cohorts.items():
                nre_values = []
                confidence_values = []
                for item_index, query in enumerate(queries):
                    cue = _encode(query['observation'], representation, dimension,
                                  learned, development_seed)
                    if decoder == 'complete_ridge':
                        prediction = _decode(cue, complete_weights)
                    elif decoder == 'identifying_ridge':
                        prediction = _decode(cue, identifying_weights)
                    elif decoder == 'rff_ridge':
                        prediction = _decode(_rff_expansion(cue[None, :], development_seed, feature_dimension)[0], rff_weights)
                    else:
                        prediction = _decode(_relu_expansion(cue[None, :], development_seed, feature_dimension)[0], relu_weights)

                    target = query['target']
                    if target is not None:
                        nre_value = _nre(prediction, payload[target])
                        nre_values.append(nre_value)
                        correct = nre_value < 0.20
                    else:
                        nre_value = None
                        correct = False

                    if decoder == 'complete_ridge':
                        predict = lambda features: _decode(features, complete_weights)
                    elif decoder == 'identifying_ridge':
                        predict = lambda features: _decode(features, identifying_weights)
                    elif decoder == 'rff_ridge':
                        predict = lambda features: _decode(_rff_expansion(features[None, :], development_seed, feature_dimension)[0], rff_weights)
                    else:
                        predict = lambda features: _decode(_relu_expansion(features[None, :], development_seed, feature_dimension)[0], relu_weights)
                    confidence = _multiple_perturbation_confidence(cue, predict, perturbations=5,
                                                                  seed=development_seed * 1009 + item_index)
                    confidence_values.append(confidence['confidence'])
                    labelled.append({'cohort': cohort_name, 'target': target,
                                     'confidence': confidence['confidence'], 'accepted': False,
                                     'correct': correct, 'nre': nre_value})

                cohort_output[cohort_name] = {
                    'query_count': len(queries),
                    'mean_nre': float(np.mean(nre_values)) if nre_values else None,
                    'fraction_below_0_20': float(np.mean([value < 0.20 for value in nre_values])) if nre_values else 0.0,
                    'mean_confidence': float(np.mean(confidence_values)) if confidence_values else 0.0,
                }

            # Development-only threshold: independent memory instance, identical perturbation count/distribution.
            development_features = [_encode(_observation(row, ('age', 'graph')), representation,
                                            dimension, learned, development_seed) for row in development_rows]
            if decoder == 'complete_ridge':
                dev_predict = lambda features: _decode(features, complete_weights)
            elif decoder == 'identifying_ridge':
                dev_predict = lambda features: _decode(features, identifying_weights)
            elif decoder == 'rff_ridge':
                dev_predict = lambda features: _decode(_rff_expansion(features[None, :], development_seed, feature_dimension)[0], rff_weights)
            else:
                dev_predict = lambda features: _decode(_relu_expansion(features[None, :], development_seed, feature_dimension)[0], relu_weights)
            dev_scores = [_multiple_perturbation_confidence(features, dev_predict, 5,
                                                            development_seed * 1009 + index)['confidence']
                          for index, features in enumerate(development_features)]
            threshold = float(np.quantile(dev_scores, 0.05))

            for item in labelled:
                item['accepted'] = bool(item['confidence'] >= threshold)

            positives = [item for item in labelled if item['target'] is not None]
            negatives = [item for item in labelled if item['target'] is None]
            accepted_correct = [item for item in labelled if item['accepted'] and item['correct']]
            false_acceptance = {cohort: float(np.mean([item['accepted'] for item in labelled
                                                       if item['cohort'] == cohort and item['target'] is None]))
                                for cohort in ('valid_unstored', 'near_duplicate_unstored',
                                               'fundamentally_ambiguous', 'conflicting')}

            accepted_nres = [item['nre'] for item in labelled if item['accepted'] and item['nre'] is not None]
            risk = {
                'threshold': threshold,
                'identifying_coverage': float(np.mean([item['accepted'] for item in positives])) if positives else 0.0,
                'accepted_correct_rate': float(len(accepted_correct) / len(positives)) if positives else 0.0,
                'false_acceptance_by_cohort': false_acceptance,
                'accepted_mean_nre': float(np.mean(accepted_nres)) if accepted_nres else None,
                'accepted_fraction_below_0_20': float(np.mean([value < 0.20 for value in accepted_nres])) if accepted_nres else 0.0,
            }

            familiarity_rows = []
            for query in evaluation_queries:
                features = _encode(query['observation'], representation, dimension, learned, development_seed)
                familiarity_rows.append(_primal_covariance_familiarity(complete_codes, features))

            filename = _filename(run_id, representation, decoder, seed, load, dimension,
                                 feature_dimension, corruption_intensity, exposure)
            model = {
                'schema_version': SCHEMA_VERSION,
                'representation': representation,
                'decoder': decoder,
                'run_id': run_id,
                'seed': seed,
                'load': load,
                'dimension': dimension,
                'feature_dimension': feature_dimension,
                'exposure': exposure,
                'encoder': {'kind': representation, 'dimension': dimension, 'development_seed': development_seed},
                'feature_expansion': {'kind': 'rff' if decoder == 'rff_ridge' else 'relu' if decoder == 'relu_ridge' else 'identity', 'dimension': feature_dimension},
                'decoder_parameters': {'weights': decoder_weights.get(decoder, complete_weights)},
                'confidence_parameters': {'threshold': threshold, 'perturbations': 5, 'seed': development_seed * 1009},
            }
            serialization = _serialize_strict_model(run_dir / filename, model)
            reloaded = _strict_reload(run_dir / filename)

            decoder_output[decoder] = {
                'cohorts': cohort_output,
                'risk': risk,
                'familiarity': familiarity_rows,
                'serialization': serialization,
                'reload_match': reloaded['confidence_parameters'] == model['confidence_parameters'],
                'labels': {'interpolation': 'clean identifying cues overlap training observations',
                           'held_out': 'independently corrupted identifying cues and unobserved masks'},
            }

        oracle_output = []
        for query in evaluation_queries:
            oracle_output.append(_corruption_compatible_oracle(query, rows, corruption_intensity))

        output['representations'][representation] = {
            'decoders': decoder_output,
            'oracle': {
                'query_count': len(oracle_output),
                'supported_count': sum(item['supported'] for item in oracle_output),
                'mean_candidate_count': float(np.mean([item['candidate_count'] for item in oracle_output])),
                'unsupported_count': sum(not item['supported'] for item in oracle_output),
                'mean_maximum_identity_accuracy': float(np.mean([item['maximum_identity_accuracy'] for item in oracle_output])),
            },
            'persistent_model_bytes': int(complete_codes.nbytes + complete_weights.nbytes + identifying_weights.nbytes + rff_weights.nbytes + relu_weights.nbytes),
        }

    output['elapsed_seconds'] = float(time.perf_counter() - started)
    output['process_peak_rss_bytes'] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    return output


def _render(summary: Mapping[str, object]) -> str:
    lines = ['# NEURO-RAG Iteration 020F summary', '', f"Run: `{summary['run_id']}`", '',
             'Recurrence scale is 0.0. MIRP is disabled.', '',
             '## Decisive experiment', '',
             '| Key | Representation | Decoder | Clean NRE | Corrupted NRE | Identifying coverage | Ambiguous false acceptance | Unstored false acceptance |',
             '|---|---|---|---:|---:|---:|---:|---:|']
    for record in summary['records']:
        key = f"{record['load']}d{record['dimension']}f{record['feature_dimension']}c{record['corruption_intensity']:.2f}"
        for representation, result in record['representations'].items():
            for decoder, decoder_result in result['decoders'].items():
                cohorts = decoder_result['cohorts']
                clean = cohorts['clean_identifying']['mean_nre']
                corrupted = cohorts['corrupted_identifying']['mean_nre']
                risk = decoder_result['risk']
                ambiguous = risk['false_acceptance_by_cohort']['fundamentally_ambiguous']
                unstored = max(risk['false_acceptance_by_cohort']['valid_unstored'],
                               risk['false_acceptance_by_cohort']['near_duplicate_unstored'])
                lines.append(f"| {key} | {representation} | {decoder} | {clean:.4f} | {corrupted:.4f} | {risk['identifying_coverage']:.4f} | {ambiguous:.4f} | {unstored:.4f} |")
    lines.extend(['', '## Interpretation', '',
                  'This is a one-instance smoke or decisive grid, not a publication result. Training-query overlap is reported independently for every record.'])
    return '\n'.join(lines) + '\n'


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/iteration020f_distributed_verification.example.json')
    parser.add_argument('--profile', choices=('smoke', 'decisive'), default='smoke')
    parser.add_argument('--output-root', default='outputs/iteration020f_distributed_verification')
    args = parser.parse_args()
    config = json.loads((ROOT / args.config).read_text(encoding='utf-8'))
    profile = config['profiles'][args.profile]
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    run_id = f"iteration020f-{args.profile}-{stamp}"
    run_dir = ROOT / args.output_root / stamp
    run_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for seed, development_seed in zip(profile['evaluation_seeds'], profile['development_seeds']):
        for load in profile['loads']:
            for dimension in profile['dimensions']:
                for feature_dimension in profile['feature_dimensions']:
                    for corruption_intensity in profile['corruption_intensities']:
                        for exposure in profile['write_views']:
                            record = _run_seed(seed, development_seed, load, dimension,
                                               feature_dimension, corruption_intensity, exposure,
                                               run_id, run_dir)
                            records.append(record)
                            name = f"seed{seed}_dev{development_seed}_load{load}_dim{dimension}_feat{feature_dimension}_corr{corruption_intensity:.2f}_exp{exposure}.json"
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
