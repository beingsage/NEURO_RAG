import json

import pytest

from tools import run_novelty_diagnostics as diagnostics


def test_diagnostic_runner_preserves_completed_results_on_interrupt(tmp_path, monkeypatch):
    original_build_spec_suite = diagnostics.build_spec_suite

    def interrupt_after_first_evaluation(selected):
        if selected == ["synaptic_kernel"]:
            raise KeyboardInterrupt
        return original_build_spec_suite(selected)

    monkeypatch.setattr(diagnostics, "build_spec_suite", interrupt_after_first_evaluation)

    with pytest.raises(KeyboardInterrupt):
        diagnostics.run_diagnostics(
            ["conductance_synapse", "synaptic_kernel"],
            tmp_path,
        )

    run_dir = next(tmp_path.iterdir())
    manifest = json.loads((run_dir / "manifest.json").read_text())
    summary = json.loads((run_dir / "summary.json").read_text())

    assert manifest["run_complete"] is False
    assert manifest["completed_evaluations"] == ["conductance_synapse"]
    assert summary["complete"] is False
    assert summary["completed_evaluation_count"] == 1
    assert (run_dir / "conductance_synapse.json").is_file()
    assert len(manifest["source_sha256"]) == 3


def test_diagnostic_runner_resumes_only_unfinished_evaluations(tmp_path, monkeypatch):
    original_build_spec_suite = diagnostics.build_spec_suite
    calls = []
    interrupted = False

    def interrupt_after_first_evaluation(selected):
        nonlocal interrupted
        calls.append(list(selected))
        if selected == ["synaptic_kernel"] and not interrupted:
            interrupted = True
            raise KeyboardInterrupt
        return original_build_spec_suite(selected)

    monkeypatch.setattr(diagnostics, "build_spec_suite", interrupt_after_first_evaluation)
    with pytest.raises(KeyboardInterrupt):
        diagnostics.run_diagnostics(
            ["conductance_synapse", "synaptic_kernel"],
            tmp_path,
        )

    run_dir = next(tmp_path.iterdir())
    calls.clear()
    result = diagnostics.run_diagnostics(
        ["conductance_synapse", "synaptic_kernel"],
        tmp_path,
        resume_run=run_dir,
    )

    assert calls == [["synaptic_kernel"]]
    assert result["summary"]["complete"] is True
    assert result["summary"]["completed_evaluation_count"] == 2


def test_diagnostic_runner_rejects_resume_after_source_change(tmp_path, monkeypatch):
    original_build_spec_suite = diagnostics.build_spec_suite

    def interrupt_after_first_evaluation(selected):
        if selected == ["synaptic_kernel"]:
            raise KeyboardInterrupt
        return original_build_spec_suite(selected)

    monkeypatch.setattr(diagnostics, "build_spec_suite", interrupt_after_first_evaluation)
    with pytest.raises(KeyboardInterrupt):
        diagnostics.run_diagnostics(
            ["conductance_synapse", "synaptic_kernel"],
            tmp_path,
        )
    run_dir = next(tmp_path.iterdir())
    original_sha256 = diagnostics._sha256
    monkeypatch.setattr(diagnostics, "_sha256", lambda path: "changed")

    with pytest.raises(ValueError, match="source hashes differ"):
        diagnostics.run_diagnostics(
            ["conductance_synapse", "synaptic_kernel"],
            tmp_path,
            resume_run=run_dir,
        )

    monkeypatch.setattr(diagnostics, "_sha256", original_sha256)
