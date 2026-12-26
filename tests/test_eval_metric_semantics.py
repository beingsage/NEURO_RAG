from tools.generate_evals_report import _benchmark_metrics, render_report


def test_stage_coverage_report_labels_are_not_recall_at_one():
    summary = {
        "run_id": "stage-run",
        "status": "COVERAGE_CONTROLLED_DIAGNOSTIC",
        "aggregate": {
            "ordinary": {
                    "ca3_cue_target_recall": 0.9,
                    "ca3_cue_target_precision": 0.6,
                    "ca3_cue_target_jaccard": 0.55,
                    "ca3_final_window_target_recall": 0.5,
                    "ca3_final_window_target_precision": 0.8,
                    "ca3_final_window_target_jaccard": 0.45,
                "ca1_recall_at_1": 0.2,
                "ca1_reciprocal_rank": 0.4,
            },
            "oracle_by_coverage": {
                "0.5": {
                    "ca3_active_target_fraction": 0.5,
                    "ca3_final_window_target_recall": 0.5,
                    "ca3_final_window_target_precision": 1.0,
                    "ca3_final_window_target_jaccard": 0.5,
                    "ca3_final_window_active_count": 4,
                    "ca1_recall_at_1": 0.75,
                    "ca1_reciprocal_rank": 0.8,
                }
            },
        },
    }

    rows = _benchmark_metrics(summary)
    report = render_report([("stage_recruitment_study", __import__("pathlib").Path("outputs/fake/summary.json"), summary)])

    assert any("cue precision" == row[2] for row in rows)
    assert "Measurement" in report
    assert "Recall@1 | MRR | Mean query latency" not in report


def test_recurrence_report_exposes_candidate_rank_metrics():
    summary = {
        "run_id": "recurrence-run",
        "status": "IDENTITY_RECURRENT_DIAGNOSTIC",
        "aggregate": {
            "0.5": {
                "final_window": {"recall_at_1": 0.25, "mrr": 0.4, "target_margin": -0.1},
                "ca1_readout": {"recall_at_1": 0.5, "mrr": 0.6, "target_margin": 0.05},
            }
        },
    }

    rows = _benchmark_metrics(summary)

    assert ("scale=0.5|final_window", "0.25", "0.4", "-0.1") in rows
    assert ("scale=0.5|ca1_readout", "0.5", "0.6", "0.05") in rows


def test_ca1_learning_report_shows_retrieval_error_rank_and_unique_wins():
    summary = {
        "run_id": "ca1-learning",
        "status": "CA1_LEARNING_RETENTION_DIAGNOSTIC",
        "aggregate": {
            "models": {
                "normalized_rate/batch_ridge": {
                    "final_independent_query_mse": {"mean": 0.065},
                    "final_current_pool_target_rank": {"mean": 1.5},
                    "final_current_pool_unique_query_wins_total": 31,
                }
            }
        },
    }

    rows = _benchmark_metrics(summary)
    report = render_report([
        ("iteration013_ca1_learning", __import__("pathlib").Path("outputs/fake/summary.json"), summary)
    ])

    assert rows == [("normalized_rate/batch_ridge", "0.065", "1.5", "31")]
    assert "Independent-query MSE" in report
    assert "Unique target wins" in report


def test_iteration014_report_shows_hidden_payload_recovery_metrics():
    summary = {
        "run_id": "alignment",
        "status": "CROSS_MODAL_ALIGNMENT_HIDDEN_PAYLOAD_DIAGNOSTIC",
        "aggregate": {
            "models": {
                "ec/masked_write/batch_ridge": {
                    "conditions": {
                        "clean": {
                            "city_exact": {"mean": 0.75},
                            "department_exact": {"mean": 0.5},
                            "salary_absolute_error": {"mean": 1234.5},
                        }
                    }
                }
            }
        },
    }

    rows = _benchmark_metrics(summary)
    report = render_report([
        ("iteration014_alignment", __import__("pathlib").Path("outputs/fake/summary.json"), summary)
    ])

    assert rows == [("ec/masked_write/batch_ridge", "0.75", "0.5", "1,234")]
    assert "City exact" in report
    assert "Salary MAE" in report


def test_iteration015_report_shows_ca3_identity_and_margin():
    summary = {
        "run_id": "ca3-study",
        "status": "CA3_CAUSAL_INFORMATION_PRESERVATION_DIAGNOSTIC",
        "aggregate": {
            "identity": {
                "clean/dg_ca3/recurrence_1.0/ca3_native": {
                    "cosine": {
                        "unique_win_rate": {"mean": 0.6},
                        "mean_target_rank": {"mean": 1.8},
                        "mean_target_margin": {"mean": 0.12},
                    }
                },
                "clean/dg_ca3/recurrence_1.0/ca3_native_projections": {
                    "signed_hash_64": {
                        "unique_win_rate": {"mean": 0.5},
                        "mean_target_rank": {"mean": 2.0},
                        "mean_target_margin": {"mean": 0.1},
                    }
                },
            }
        },
    }

    rows = _benchmark_metrics(summary)
    report = render_report([
        ("iteration015_ca3", __import__("pathlib").Path("outputs/fake/summary.json"), summary)
    ])

    assert rows == [
        ("clean/dg_ca3/recurrence_1.0/ca3_native", "0.6", "1.8", "0.12"),
        ("clean/dg_ca3/recurrence_1.0/ca3_native_projections|signed_hash_64", "0.5", "2", "0.1"),
    ]
    assert "Target margin" in report
