import json

import pytest

from tools.audit_locomo_run import _first_relevant_rank, _read_jsonl, _tokens


def test_token_overlap_is_case_insensitive_and_unique():
    assert _tokens("Caroline went to support, SUPPORT group!") == {
        "caroline", "went", "to", "support", "group"
    }


def test_first_relevant_rank_uses_candidate_order():
    assert _first_relevant_rank([
        {"relevant": False},
        {"relevant": True},
        {"relevant": True},
    ]) == 2
    assert _first_relevant_rank([{"relevant": False}]) is None


def test_read_jsonl_rejects_malformed_records(tmp_path):
    path = tmp_path / "records.jsonl"
    path.write_text(json.dumps(["not", "an", "object"]) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Expected a JSON object"):
        _read_jsonl(path)
