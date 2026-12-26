import numpy as np

from tools.run_iteration016_identifiability_study import (
    COHORTS,
    _candidate_set,
    _evaluate_stream,
    _k_wta,
    _make_stream,
    _sparse_ca3_fit,
)


def test_cohort_labels_and_ceilings_come_from_observable_cues():
    data = _make_stream(seed=37, load=64)
    cues = np.asarray(data["cues"])
    cohorts = data["cohorts"]

    assert set(cohorts) == set(COHORTS)
    assert len(cohorts["unique_partial"]) == 64
    assert len(cohorts["corrupted_identifying"]) == 64
    assert len(cohorts["unstored_or_contradictory"]) == 64
    for query in cohorts["fundamentally_ambiguous"]:
        compatible = _candidate_set(query["cue"], query["mask"], cues, query["radius"])
        assert len(compatible) == 4
        assert query["target"] in compatible
    for query in cohorts["temporal_context_resolvable"]:
        target = query["target"]
        compatible = [
            index
            for index in range(int(data["ambiguous_n"]))
            if np.array_equal(cues[index, :16], query["cue"][:16])
            and np.array_equal(data["contexts"][index], query["context"])
        ]
        assert compatible == [target]


def test_streams_are_prefix_stable_and_temporal_context_is_a_prior_public_cue():
    short = _make_stream(seed=41, load=16)
    long = _make_stream(seed=41, load=256)

    assert np.array_equal(short["cues"], long["cues"][:16])
    assert np.array_equal(short["payloads"], long["payloads"][:16])
    assert np.array_equal(short["contexts"], long["contexts"][:16])
    for query in short["cohorts"]["temporal_context_resolvable"]:
        target = query["target"]
        assert np.array_equal(query["context"], long["cues"][(target - 1) % 256])


def test_k_wta_has_fixed_activity_and_ca3_v2_mechanisms_are_distinct():
    values = np.arange(1, 33, dtype=np.float64)
    assert np.count_nonzero(_k_wta(values, 5)) == 5

    cues = np.random.RandomState(3).randint(0, 2, size=(12, 48))
    baseline, baseline_weights, _ = _sparse_ca3_fit(cues, seed=3, ablation="baseline")
    competitive, _, competitive_stats = _sparse_ca3_fit(cues, seed=3, ablation="combined")
    sparse, sparse_weights, _ = _sparse_ca3_fit(cues, seed=3, ablation="sparse_update")

    assert np.all(np.count_nonzero(competitive, axis=1) <= 8)
    assert not np.array_equal(baseline, competitive)
    assert np.count_nonzero(sparse_weights) < np.count_nonzero(baseline_weights)
    assert sparse.shape == baseline.shape
    assert competitive_stats["recurrence_enabled"] is False


def test_temporal_context_baseline_resolves_ambiguity_without_changing_cue_ceiling():
    result = _evaluate_stream(seed=20, load=16)
    ambiguous = result["cohorts"]["fundamentally_ambiguous"]["method_metrics"]
    temporal = result["cohorts"]["temporal_context_resolvable"]["method_metrics"]

    assert ambiguous["exact_lookup"]["accepted"] == 0.0
    assert ambiguous["exact_lookup"]["correct"] == 0.0
    assert temporal["temporal_context_exact"]["accepted"] == 1.0
    assert temporal["temporal_context_exact"]["correct"] == 1.0
    assert temporal["exact_lookup"]["accepted"] == 0.0
    assert result["resources"]["process_peak_rss_bytes"] > 0
    assert result["resources"]["estimated_persistent_array_bytes"] > 0
    assert result["resources"]["mean_query_latency_seconds"] > 0
