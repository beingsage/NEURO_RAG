import numpy as np

from tools.run_sequential_associative_study import (
    SparseAssociativeStore,
    _candidate_values,
    _margin,
    _query_patterns,
    _winner_set,
)


def test_candidate_values_map_full_output_to_payload_candidates():
    full_scores = np.asarray([0.1, 0.2, 0.7, 0.4])
    candidate_payloads = [2, 0, 3]

    values = _candidate_values(full_scores, candidate_payloads)

    assert values.tolist() == [0.7, 0.1, 0.4]


def test_margin_works_with_full_output_and_candidate_labels():
    scores = np.asarray([0.1, 0.2, 0.7, 0.4])

    margin = _margin(scores, [2, 0, 3], target_payload=2)

    assert np.isclose(margin, 0.3)


def test_winner_set_uses_candidate_payload_labels():
    scores = np.asarray([0.1, 0.2, 0.7, 0.4])

    winners = _winner_set(scores, [2, 0, 3])

    assert winners == {2}


def test_sparse_store_and_query_patterns_remain_tied():
    data = _query_patterns(seed=7, count=16, overlap_count=4, erased_count=4)
    store = SparseAssociativeStore(feature_dim=4096, output_dim=16, fanout=4, seed=7)

    first_query = data["query_features"][0]
    scores = store.score(first_query)

    assert scores.shape == (16,)
    assert np.isfinite(scores).all()
