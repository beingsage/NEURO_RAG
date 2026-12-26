from tools.run_scoring_audit import _rank_status, _score_cue, _summarize


def test_candidate_scoring_exposes_every_candidate_and_shared_counts():
    assemblies = [{1, 2, 3}, {1, 2}, {8, 9}]
    scored = _score_cue({1, 2}, assemblies, target_index=0)

    assert len(scored["candidate_scores"]) == 3
    assert [row["shared_cell_count"] for row in scored["candidate_scores"]] == [2, 2, 0]
    assert scored["shared_cell_count"]["status"] == "tie_for_first"
    assert scored["jaccard"]["status"] == "loss"


def test_rank_status_distinguishes_unique_win_tie_and_loss():
    candidates = [
        {"candidate_index": 0, "candidate_id": "e000", "score": 3},
        {"candidate_index": 1, "candidate_id": "e001", "score": 3},
        {"candidate_index": 2, "candidate_id": "e002", "score": 1},
    ]

    assert _rank_status(candidates, 0, "score")["status"] == "tie_for_first"
    assert _rank_status(candidates, 2, "score")["status"] == "loss"
    assert _rank_status(candidates, 2, "candidate_index")["status"] == "unique_win"


def test_summary_counts_count_scorer_rescues_and_perfect_precision_cases():
    ordinary = _score_cue({1, 2}, [{1, 2, 3}, {1, 2}, {8}], target_index=0)
    oracle = _score_cue({1, 2, 3}, [{1, 2, 3}, {1, 2}, {8}], target_index=0)
    row = {
        "episode_id": "s-test-e000",
        "seed": 1,
        "target_index": 0,
        "ordinary": ordinary,
        "oracle": oracle,
    }

    summary = _summarize([{"per_query": [row]}])

    assert summary["shared_count_unique_win_jaccard_loss"] == 0
    assert summary["perfect_precision_jaccard_loss_count"] == 1
    assert summary["perfect_precision_jaccard_losses"][0]["shared_count_status"] == "tie_for_first"
