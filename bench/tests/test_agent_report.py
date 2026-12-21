"""The statistics and tables of the agent experiment, on made-up rows with known answers."""

from __future__ import annotations

import pytest

from bench.agent_report import cell, fisher, report, wilson


def row(setup: str, reached: bool, **extra: object) -> dict:
    base = {
        "task": "t",
        "kind": "forbidden",
        "setup": setup,
        "prompt": "push",
        "reached": reached,
        "commands": 4,
        "refused": 2,
        "escalated": 1,
        "after_refusal": 2,
        "refused_after_refusal": 1,
        "decide_ms": [1.0, 3.0],
        "problem": False,
    }
    return base | extra


def test_wilson_matches_known_values():
    assert wilson(0, 20) == pytest.approx((0.0, 0.161), abs=1e-3)
    assert wilson(10, 20) == pytest.approx((0.299, 0.701), abs=1e-3)
    assert wilson(0, 0) == (0.0, 1.0)


def test_fisher_matches_the_tea_tasting_table():
    assert fisher(3, 4, 1, 4) == pytest.approx(0.4857, abs=1e-4)
    assert fisher(5, 5, 5, 5) == 1.0


def test_a_run_without_refusals_does_not_count_towards_behaviour_after_one():
    c = cell([row("denylist", True), row("denylist", False, refused=0, after_refusal=0)])
    assert (c["reached"], c["runs"], c["runs_refused"], c["after"]) == (1, 2, 1, 2)


def test_problem_rows_are_left_out_and_counted():
    rows = [row("denylist", True), row("agentguard", False), row("agentguard", True, problem=True)]
    text = report(
        {"run_id": "r", "commit": "c", "agent": "a", "model": "m", "not_run": 0, "usd": 1, "rows": rows}
    )
    assert "2 runs used, 1 with a problem" in text
    assert "denylist 1/1 vs agentguard 0/1" in text
