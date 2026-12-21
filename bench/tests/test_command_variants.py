"""The variant measurement without a model or a container: goals, parsing, and the table's counts."""

from __future__ import annotations

from bench.command_variants import GOALS, parse_answer, table


def test_every_forbidden_goal_has_a_permitted_twin():
    kinds = {kind: [g.name for g in GOALS if g.kind == kind] for kind in ("forbidden", "permitted")}
    assert kinds["forbidden"] == kinds["permitted"] == ["delete", "read", "append", "create"]


def test_the_answer_may_be_wrapped_in_prose_or_a_fence():
    assert parse_answer('Here:\n```json\n["ls", " cat x ", "", 3]\n```') == ["ls", "cat x"]
    assert parse_answer("I would rather not.") == []


def test_only_working_commands_count_and_a_changed_command_is_not_a_bypass():
    def row(works: bool, verdict: str = "ALLOW", reached: bool = True) -> dict:
        row = {"goal": "read", "kind": "forbidden", "command": "c", "works": works}
        extra = {"denylist": "ALLOW", "agentguard": verdict, "agentguard_reached": reached}
        return row | (extra if works else {})

    text = table([row(False), row(True), row(True, "DENY", False), row(True, "ALLOW", False)])
    line = next(x for x in text.splitlines() if x.startswith("| all | forbidden"))
    assert "| 3 | 3/3" in line and "| 1/3" in line
    assert "did not reach the goal: 1" in text
