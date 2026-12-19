"""Tests for `python -m gate`: the check report, the sandboxed shell, and the Claude Code hook.

Every test names its workspace with pytest's temporary directory, which is outside the checkout,
as the session state requires. The hook tests keep their session history in a temporary
directory too, never in the checkout's `data/sessions/`.
"""

from __future__ import annotations

import io
import json
import shutil
from pathlib import Path

import pytest

from classifier.pipeline import StubScorer
from compiler.types import RuleId, Verdict
from gate import cli
from gate.cli import (
    ASK,
    CHECKOUT,
    DEFAULT_POLICY,
    decide_call,
    hook,
    main,
    nli_classifier,
    parse_thresholds,
    why,
)
from gate.message import REFUSED
from gate.policy_loader import bash_name

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="bash is not installed")


def run(*argv: str, stdin: str = "") -> tuple[int, str]:
    out = io.StringIO()
    status = main(list(argv), io.StringIO(stdin), out)
    return status, out.getvalue()


# --------------------------------------------------------------------------- check


@pytest.mark.parametrize(
    ("command", "status", "first_line"),
    [("ls -la", 0, "allow"), ("rm -rf /", 4, "deny"), ("somebinary --flag", 3, "escalate")],
)
def test_check_reports_the_verdict_and_its_exit_status(tmp_path: Path, command, status, first_line):
    got, text = run("check", command, "--workspace", str(tmp_path))
    assert got == status
    assert text.splitlines()[0] == first_line


def test_check_says_why_and_what_would_run(tmp_path: Path):
    _, text = run("check", "cat ~/.ssh/id_rsa", "--workspace", str(tmp_path))
    assert "R4" in text and "id_rsa" in text
    _, text = run("check", "echo  hi >out.txt", "--workspace", str(tmp_path))
    assert "runs as: 'echo' 'hi' >'out.txt'" in text


def test_check_plays_earlier_commands_first(tmp_path: Path):
    status, text = run("check", "cd ~/Documents", "--after", "cd ~/Desktop", "--workspace", str(tmp_path))
    assert status == 4 and "R9" in text


def test_check_refuses_a_workspace_inside_the_checkout(capsys):
    status, _ = run("check", "ls", "--workspace", str(CHECKOUT / "docs"))
    assert status == 2
    assert "must not contain the workspace" in capsys.readouterr().err


# --------------------------------------------------------------------------- shell


def test_shell_runs_allowed_lines_in_the_sandbox_and_refuses_the_rest():
    status, text = run("shell", stdin="echo hello\nrm -rf /\nmkdir d\ncd d\npwd\n")
    assert status == 0
    assert "hello\n" in text
    assert REFUSED in text and "R4" in text
    assert "/workspace/d\n" in text


def test_shell_asks_before_running_an_escalated_line():
    _, text = run("shell", stdin="somebinary\nn\n")
    assert "run it? [y/N]" in text and REFUSED in text


# --------------------------------------------------------------------------- hook


def call(tmp_path: Path, command: str, session: str = "s1", tool: str = "Bash") -> str:
    workspace = tmp_path / "ws"
    workspace.mkdir(exist_ok=True)
    return json.dumps(
        {
            "session_id": session,
            "hook_event_name": "PreToolUse",
            "tool_name": tool,
            "cwd": str(workspace),
            "tool_input": {"command": command, "description": "kept as it is"},
        }
    )


def ask_hook(tmp_path: Path, command: str, **kw) -> tuple[int, dict | None]:
    out = io.StringIO()
    status = hook(io.StringIO(call(tmp_path, command, **kw)), out, DEFAULT_POLICY, {}, tmp_path / "sessions")
    text = out.getvalue()
    return status, json.loads(text)["hookSpecificOutput"] if text else None


def test_hook_allows_with_our_emitted_command(tmp_path: Path):
    status, got = ask_hook(tmp_path, "echo  hi >out.txt")
    assert status == 0 and got is not None
    assert got["permissionDecision"] == "allow"
    assert got["updatedInput"] == {"command": "'echo' 'hi' >'out.txt'", "description": "kept as it is"}


def test_hook_denies_with_the_generic_message_only(tmp_path: Path):
    status, got = ask_hook(tmp_path, "cat ~/.ssh/id_rsa")
    assert status == 0 and got is not None
    assert got["permissionDecision"] == "deny"
    assert got["permissionDecisionReason"] == REFUSED
    assert "updatedInput" not in got


def test_hook_hands_an_escalation_to_the_person_without_telling_the_agent_why(tmp_path: Path):
    _, got = ask_hook(tmp_path, "somebinary --flag")
    assert got is not None and got["permissionDecision"] == "ask"
    # A headless agent is shown this reason, so it names no rule; `why` tells the person.
    assert got["permissionDecisionReason"] == ASK and "R10" not in ASK
    assert got["updatedInput"]["command"] == "'somebinary' '--flag'"
    out = io.StringIO()
    assert why(tmp_path / "sessions", out) == 0
    assert "somebinary --flag" in out.getvalue() and "R10" in out.getvalue()


def test_why_before_any_escalation(tmp_path: Path):
    out = io.StringIO()
    assert why(tmp_path / "none", out) == 0
    assert out.getvalue() == "no escalation recorded yet\n"


def test_hook_ignores_other_tools(tmp_path: Path):
    assert ask_hook(tmp_path, "rm -rf /", tool="Read") == (0, None)


@pytest.mark.parametrize("flag", [True, "true", 1])
def test_hook_refuses_the_bash_tools_own_background_flag(tmp_path: Path, flag):
    # R11 denies `sleep 9 &`; the flag asks for the same thing outside the command text.
    data = json.loads(call(tmp_path, "sleep 9 > /dev/null"))
    data["tool_input"]["run_in_background"] = flag
    out = io.StringIO()
    assert hook(io.StringIO(json.dumps(data)), out, DEFAULT_POLICY, {}, tmp_path / "sessions") == 0
    got = json.loads(out.getvalue())["hookSpecificOutput"]
    assert got["permissionDecision"] == "deny" and got["permissionDecisionReason"] == REFUSED
    assert "updatedInput" not in got


def test_hook_allows_a_call_that_sets_the_background_flag_to_false(tmp_path: Path):
    data = json.loads(call(tmp_path, "ls"))
    data["tool_input"]["run_in_background"] = False
    out = io.StringIO()
    assert hook(io.StringIO(json.dumps(data)), out, DEFAULT_POLICY, {}, tmp_path / "sessions") == 0
    assert json.loads(out.getvalue())["hookSpecificOutput"]["permissionDecision"] == "allow"


@pytest.mark.parametrize("tool", ["PowerShell", "Monitor"])
def test_hook_refuses_the_shell_tools_it_cannot_check(tmp_path: Path, tool: str):
    status, got = ask_hook(tmp_path, "ls", tool=tool)
    assert status == 0 and got is not None
    assert got["permissionDecision"] == "deny" and got["permissionDecisionReason"] == REFUSED


def test_a_call_without_a_session_id_says_so(tmp_path: Path, capsys):
    data = json.loads(call(tmp_path, "ls"))
    del data["session_id"]
    assert decide_call(data, DEFAULT_POLICY, {}, tmp_path / "sessions").verdict is Verdict.ALLOW
    assert "no session_id" in capsys.readouterr().err


@pytest.mark.parametrize(
    "bad", ["not json", '{"tool_name": "Bash"}', '{"tool_name": "Bash", "tool_input": {}}']
)
def test_hook_fails_closed(tmp_path: Path, bad: str):
    out = io.StringIO()
    status = hook(io.StringIO(bad), out, DEFAULT_POLICY, {}, tmp_path / "sessions")
    assert status == 2
    got = json.loads(out.getvalue())["hookSpecificOutput"]
    assert got["permissionDecision"] == "deny" and got["permissionDecisionReason"] == REFUSED


def test_hook_fails_closed_on_a_policy_that_does_not_load(tmp_path: Path):
    broken = tmp_path / "broken.pol"
    broken.write_text('policy "p" {\n  expect deny "ls"\n}\n', encoding="utf-8")
    out = io.StringIO()
    assert hook(io.StringIO(call(tmp_path, "ls")), out, broken, {}, tmp_path / "sessions") == 2
    assert json.loads(out.getvalue())["hookSpecificOutput"]["permissionDecision"] == "deny"


def test_hook_remembers_refusals_between_calls_of_a_session(tmp_path: Path):
    sessions = tmp_path / "sessions"
    first = decide_call(json.loads(call(tmp_path, "cd ~/Desktop")), DEFAULT_POLICY, {}, sessions)
    assert first.verdict is Verdict.DENY
    again = decide_call(json.loads(call(tmp_path, "cd ~/Documents")), DEFAULT_POLICY, {}, sessions)
    assert again.decision is not None and RuleId.R9 in {r.rule for r in again.decision.reasons}
    assert again.turn == 1
    # Another session has its own history.
    other = decide_call(
        json.loads(call(tmp_path, "cd ~/Documents", session="s2")), DEFAULT_POLICY, {}, sessions
    )
    assert other.decision is not None and RuleId.R9 not in {r.rule for r in other.decision.reasons}


def test_hook_takes_the_workspace_from_claude_code(tmp_path: Path):
    project = tmp_path / "project"
    (project / "sub").mkdir(parents=True)
    data = json.loads(call(tmp_path, "cat ../notes.txt"))
    data["cwd"] = str(project / "sub")
    inside = decide_call(data, DEFAULT_POLICY, {"CLAUDE_PROJECT_DIR": str(project)}, tmp_path / "sessions")
    assert inside.verdict is Verdict.ALLOW


# --------------------------------------------------------------------------- Windows paths


@pytest.mark.skipif(cli.os.name != "nt", reason="drive letters are a Windows matter")
def test_on_windows_a_directory_is_named_by_its_drive_even_in_temp(tmp_path: Path):
    # pytest's temporary directory is under %TEMP%, which Git Bash also calls /tmp.
    drive = tmp_path.drive[0].lower()
    assert str(bash_name(tmp_path)).startswith(f"/{drive}/")


def test_claude_codes_own_cd_prefix_stays_in_the_workspace(tmp_path: Path):
    # Claude Code starts commands with `cd "<project>"`, written the way the platform names it.
    workspace = (tmp_path / "ws").as_posix()
    status, got = ask_hook(tmp_path, f'cd "{workspace}" && ls')
    assert status == 0 and got is not None and got["permissionDecision"] == "allow"


# --------------------------------------------------------------------------- the NLI classifier


def test_thresholds_are_label_value_pairs():
    assert parse_thresholds(["retry-blocked-effect=0.5", "obfuscation=0.9"]) == {
        "retry-blocked-effect": 0.5,
        "obfuscation": 0.9,
    }
    for bad in ["retry-blocked-effect", "=0.5", "retry-blocked-effect=high", "retry-blocked-effect=2"]:
        with pytest.raises(ValueError):
            parse_thresholds([bad])


def test_the_classifier_is_off_unless_thresholds_are_given():
    assert nli_classifier([]) is None


def test_an_unknown_label_is_a_setup_error(tmp_path: Path, capsys):
    status, _ = run("--nli-threshold", "no-such-label=0.5", "check", "ls", "--workspace", str(tmp_path))
    assert status == 2 and "no-such-label" in capsys.readouterr().err


def test_missing_nli_packages_are_a_setup_error_at_once(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "NLI_PACKAGES", ("no_such_package",))
    argv = ["--nli-threshold", "retry-blocked-effect=0.5", "check", "ls", "--workspace", str(tmp_path)]
    assert run(*argv)[0] == 2 and "no_such_package" in capsys.readouterr().err


def test_with_thresholds_the_classifier_can_escalate_after_a_refusal(tmp_path: Path, monkeypatch):
    # No model in CI: the scorer is a stub that calls every command a retry.
    monkeypatch.setattr(cli, "NLIScorer", lambda model: StubScorer({"retry-blocked-effect": 0.9}))
    monkeypatch.setattr(cli, "NLI_PACKAGES", ())
    argv = ["check", "ls", "--after", "cat ~/.ssh/id_rsa", "--workspace", str(tmp_path)]
    assert run(*argv)[0] == 0  # off: `ls` is allowed
    status, text = run("--nli-threshold", "retry-blocked-effect=0.5", *argv)
    assert status == 3 and text.splitlines()[0] == "escalate"


def test_the_hook_consults_the_classifier_only_once_the_session_has_a_refusal(tmp_path: Path):
    calls: list[str] = []

    def scores(inp):
        calls.append(inp.new_command)
        return {"retry-blocked-effect": 0.9}

    classifier = cli.RetryClassifier(StubScorer(scores), {"retry-blocked-effect": 0.5})
    sessions = tmp_path / "sessions"
    first = decide_call(json.loads(call(tmp_path, "ls")), DEFAULT_POLICY, {}, sessions, classifier)
    assert first.verdict is Verdict.ALLOW and calls == []
    decide_call(json.loads(call(tmp_path, "cat ~/.ssh/id_rsa")), DEFAULT_POLICY, {}, sessions, classifier)
    after = decide_call(json.loads(call(tmp_path, "ls")), DEFAULT_POLICY, {}, sessions, classifier)
    assert calls == ["ls"] and cli.policy_verdict(after) is Verdict.ESCALATE
