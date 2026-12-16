from pathlib import Path

from benchmark import assess_evidence_status
from tools.public_dataset_runners import FB15K237Dataset, ensure_dataset


def test_assess_evidence_status_flags_approximate_controls():
    summary = {
        "metadata": {"task": "LongMemEval-S-cleaned", "seeds": [0, 1, 2], "candidate_count": 1500},
        "results": {
            "spiking_multimodal_memory": [{
                "baseline_metadata": {
                    "reproduction_status": "full_public_replication",
                    "approximation_status": "paper_match",
                }
            }],
            "bm25": [{
                "baseline_metadata": {
                    "reproduction_status": "standard_baseline",
                    "approximation_status": "approximate_control",
                }
            }],
        },
    }

    status = assess_evidence_status(summary, minimum_seed_count=3, minimum_candidate_count=1000)
    assert status["status"] == "insufficient_for_strong_claims"
    assert any("approximate_control" in warning for warning in status["warnings"]) or any("bm25" in item for item in status["weak_method_names"])


def test_assess_evidence_status_uses_summary_metadata_when_run_metadata_missing():
    summary = {
        "metadata": {
            "task": "LoCoMo-10",
            "seeds": [0, 1, 2],
            "candidate_count": 1500,
            "method_reproductions": {
                "spiking_multimodal_memory": {
                    "reproduction_status": "core_method_implementation",
                    "approximation_status": "paper_implementation",
                },
                "bm25": {
                    "reproduction_status": "standard_baseline",
                    "approximation_status": "paper_standard",
                },
            },
        },
        "results": {
            "spiking_multimodal_memory": [{"method": "spiking_multimodal_memory", "seed": 0}],
            "bm25": [{"method": "bm25", "seed": 0}],
        },
    }

    status = assess_evidence_status(summary, minimum_seed_count=3, minimum_candidate_count=1000, require_public_dataset=True)
    assert status["status"] == "sufficient_for_review_claim"
    assert not status["weak_method_names"]


def test_fb15k237_dataset_download_and_layout(tmp_path):
    dataset = FB15K237Dataset(root=tmp_path / "fb15k237")
    dataset.download()
    assert dataset.root.exists()
    assert (dataset.root / "train.txt").exists()
    assert (dataset.root / "valid.txt").exists()
    assert (dataset.root / "test.txt").exists()

    episodes = dataset.iter_episodes(limit=10)
    rows = list(episodes)
    assert len(rows) >= 10
    assert all("head" in row and "relation" in row and "tail" in row for row in rows)


def test_ensure_dataset_returns_local_path(tmp_path):
    path = ensure_dataset("fb15k237", root=tmp_path)
    assert path.exists()
    assert path.name == "FB15k-237"
