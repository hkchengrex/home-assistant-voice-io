"""The contract fixtures stay valid; producers call the same assertions in their tests."""

import json
from pathlib import Path

import pytest

from response_contract import assert_check_result, assert_workspace

FIXTURES = Path(__file__).parent / "fixtures" / "response_pipeline"


def _load(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def test_workspace_fixture_matches_contract():
    assert_workspace(_load("workspace_v2.json"))


@pytest.mark.parametrize("name", ["state.json", "state_checker_unavailable.json"])
def test_state_fixtures_match_contract(name):
    assert_workspace(_load(name), snapshot=True)


@pytest.mark.parametrize("name", sorted(_load("checks.json")))
def test_check_examples_match_contract(name):
    assert_check_result(_load("checks.json")[name], name)


def test_contract_rejects_drift():
    state = _load("state.json")
    state["candidates"][0]["score"] = 1
    with pytest.raises(AssertionError, match="unexpected"):
        assert_workspace(state, snapshot=True)
    check = _load("checks.json")["missing_end"]
    check["status"] = "pass"
    with pytest.raises(AssertionError, match="worst issue"):
        assert_check_result(check)
    check = _load("checks.json")["nonverbal"]
    check["diff"][0]["issue"] = None
    with pytest.raises(AssertionError, match="point at its issue"):
        assert_check_result(check)
    state = _load("state.json")
    for job in state["jobs"]:
        if job["status"] == "queued":
            job["status"] = "running"
    with pytest.raises(AssertionError, match="more than one running job"):
        assert_workspace(state, snapshot=True)
