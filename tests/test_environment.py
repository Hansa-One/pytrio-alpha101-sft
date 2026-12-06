import json

import pytest

from quant_tutorial.environment import Session
from quant_tutorial.search import search


def action(expression, kind="evaluate"):
    return json.dumps({"action": kind, "id" if kind == "submit" else "expression": expression})


def test_bad_attempts_charge_and_only_final_submit_can_close_successfully():
    session = Session(lambda _: {"net_active": -0.04})
    inputs = ["not json", action("close", "submit"), action("lag(close,-1)"),
              action("close"), action("(close)"), '{"action":"submit","action":"evaluate","expression":"open"}']
    replies = [session.step(i) for i in inputs]
    assert [r["remaining_evaluations"] for r in replies] == [5, 4, 3, 2, 1, 0]
    assert [r.get("error") for r in replies] == ["invalid_action", "unknown_candidate", "invalid_factor",
                                                 None, "duplicate", "invalid_action"]
    assert replies[-1]["eligible"] == [{"id": "E4", "expression": "close", "feedback_net_active": -0.04}]
    assert session.step(action("E4", "submit"))["submitted"] == "E4"
    assert session.outcome({"net_active": None})["status"] == "submitted_unscorable"
    with pytest.raises(RuntimeError):
        session.step(action("open"))


def test_no_extra_evaluation_or_invalid_submission_when_budget_spent():
    count = 0

    def unpriceable(_):
        nonlocal count
        count += 1
        return {"net_active": None}

    s = Session(unpriceable)
    s.step(action("close"))
    for _ in range(5):
        reply = s.step(action("close"))
    assert reply["status"] == "no_valid_candidate" and s.done and count == 1
    with pytest.raises(RuntimeError):
        s.step(action("E1", "submit"))


@pytest.mark.parametrize("last", [action("open"), action("E7", "submit"), '{"action":"submit","expression":"close"}'])
def test_no_fallback_to_sole_candidate(last):
    s = Session(lambda _: {"net_active": 0.1})
    for _ in range(6):
        s.step(action("close"))
    assert s.step(last)["status"] == "invalid_final_action" and s.submission is None


def test_can_submit_lower_scoring_candidate_early():
    values = iter([-0.02, 0.1])
    s = Session(lambda _: {"net_active": next(values)})
    s.step(action("open")); s.step(action("close"))
    assert s.step(action("E1", "submit"))["done"] and s.attempts == 2
    assert s.outcome({"net_active": 0.0})["submitted_expression"] == "open"


def test_feedback_changes_subsequent_proposals():
    def run(values):
        session = Session(lambda _: {"net_active": next(values)})
        chosen = search(session, 17)
        expressions = [json.loads(t["action"])["expression"] for t in session.trace[:-1]]
        assert session.outcome({"net_active": 0.0})["submitted_expression"] == chosen and session.attempts == 6
        return expressions + [chosen]

    rising = run(iter(range(6)))
    falling = run(iter(range(6, 0, -1)))
    assert rising[:2] == falling[:2]
    assert rising[2] != falling[2]
    assert rising[-1] == rising[-2] and falling[-1] == falling[0]


def test_rank_window_error_can_be_corrected_within_the_same_budget():
    s = Session(lambda _: {"net_active": -0.02})
    invalid = s.step(action("lag(rank(volume,30),1)"))
    assert invalid["code"] == "rank_signature" and "rank(x)" in invalid["hint"]
    assert "2 positional" in invalid["hint"] and invalid["remaining_evaluations"] == 5
    assert s.step(action("rank(mean(volume,30))"))["id"] == "E2"
    assert "hint" not in s.step(action("lag(close,-1)"))
