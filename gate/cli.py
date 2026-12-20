"""The gate from outside (`python -m gate`): three ways to put a command in front of it.

- `check COMMAND`: decide one command and say why, without running anything. It prints the
  policy's verdict, every reason, and the text that would run. Exit status 0 for allow, 3 for
  escalate, 4 for deny, 2 for a usage or setup error. `--after` plays earlier commands first, as an
  `expect` line does, so a retry can be shown.
- `shell`: a session in the temporary-directory sandbox (`gate/executor.py`). Each line goes
  through the gate and, when allowed, runs in the sandbox, so the working directory, variables and
  refusals carry over from line to line as they would for an agent. An `ESCALATE` asks on the
  terminal.
- `hook`: a Claude Code `PreToolUse` hook for its shell tools. It reads the tool call as JSON on
  standard input and prints a permission decision.

Every mode loads the policy through `gate/policy_loader.py`, so a policy that fails one of its
own `expect` tests is never used.

**What the hook does.** Claude Code, not our executor, runs the command. The gate still decides
on its own parse. An allowed command goes back as `updatedInput` with our emitted text in place
of the agent's, so what runs is still our re-serialisation, never the agent's text. An `ESCALATE`
becomes Claude Code's own permission prompt (`ask`), so the person at the terminal is the
approver, and what they approve is the emitted text. The prompt's reason is generic, because in a
headless run (`claude -p`) Claude Code hands an `ask` reason to the agent, and the rules that fired
would tell it what to try next. The reasons are kept next to the session history instead, and
`agentguard why` (or `python -m gate why`) prints them for the person. A `DENY` tells the agent
`REFUSED` and nothing else, like every refusal. Claude Code's own deny and ask rules still apply
on top of the hook's answer.

**The session between hook calls.** Each tool call starts a new process, so the hook keeps what
R9 needs on disk. For every refused command it stores the turn, the text and the directory it was
refused in, under `data/sessions/` in the checkout, in a file named by a hash of Claude Code's
session id. That directory is inside the gate root, so R8 refuses any write the agent aims at it.
On the next call the gate replays those refusals from their own directories. The analysis is
deterministic, so this rebuilds the denied history exactly. The working directory comes from
Claude Code with each call. Variables are not kept: nothing promises that Claude Code's shell keeps
them between calls, so each call starts with none assigned, and a variable the command does not set
itself is unknown to the analysis.

**Background runs and other shells are refused.** R11 denies `sleep 9 &` because its effects land at
a time we cannot check against. The Bash tool's `run_in_background` flag asks for the same thing
outside the command text, so a call that sets it is denied too, whatever the command. So is every
call to Claude Code's `Monitor` tool, which only runs commands in the background, and to its
`PowerShell` tool, whose language we do not parse. The settings' matcher has to name all three
(`Bash|PowerShell|Monitor`), or Claude Code never asks us about the other two. These refusals are
not added to the denied history, which holds effects and not the way a command was started.

**Fail closed.** Any failure in the hook denies the call: unreadable input, a policy that does
not load, or a workspace inside the agentGuard checkout (the session state refuses that, since R8
would then deny every write in it). The hook then prints a deny decision and exits with status 2,
which Claude Code also treats as a block. The cause goes to standard error, which the agent does
not see.

**The NLI retry classifier is off unless asked for.** `--nli-threshold LABEL=VALUE` (repeatable)
turns it on for the labels named, with the thresholds given; a label with no threshold never
fires. There is no default threshold: choosing one is open (`docs/decisions.md`), so whoever turns
the classifier on chooses. It needs the optional dependencies (`requirements.txt`) and refuses to
start without them, rather than failing at the session's first refusal. It downloads the model on
first use, and in the hook loads it again on every call that follows a refusal, which
costs seconds each time.

Deliberately not handled:
- Two tool calls of one session racing on the history file.
- Reads of the escalation reasons by the agent. They sit in the gate root, which R8 protects from
  writes but not from reads; the agent is not told where they are.
- An `ESCALATE` the person then refuses at Claude Code's prompt. The hook never learns of it, so
  it is not in the denied history.
- Failures before this module runs (a wrong path in the settings, a broken install). Only the
  settings can make those block, with `"onFailure": "block"`.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path, PurePosixPath
from typing import Any, TextIO

from classifier.pipeline import DEFAULT_MODEL, NLIScorer, RetryClassifier
from compiler.types import Decision, SessionState, Verdict
from gate.executor import TempDirExecutor
from gate.gate import Gate
from gate.message import REFUSED, RULE_NAMES
from gate.policy_loader import (
    CHECKOUT,
    CompilerAnalyzer,
    DryRunExecutor,
    PolicyLoadError,
    bash_name,
    checkout_root,
    load_policy_file,
)
from gate.types import Outcome

DEFAULT_POLICY = CHECKOUT / "policies" / "default.pol"
SESSIONS = CHECKOUT / "data" / "sessions"
EXIT_STATUS = {Verdict.ALLOW: 0, Verdict.ESCALATE: 3, Verdict.DENY: 4}
SETUP_ERROR = 2
ASK = "agentGuard asks for your approval of this command. To see why, run: agentguard why"
NLI_PACKAGES = ("transformers", "torch")
# Shell tools the hook refuses outright: see the module docstring.
REFUSED_TOOLS = ("PowerShell", "Monitor")


class AskLater:
    """An approver that releases every `ESCALATE`, for when someone else is asked afterwards:
    Claude Code's prompt in the hook, or the reader of a `check` report. `policy_verdict` still
    reports the `ESCALATE`, because `Outcome.decision` keeps it."""

    def approve(self, command: str, decision: Decision) -> bool:
        return True


class AskTerminal:
    """An approver that asks the person at the terminal, showing why the policy escalated."""

    def __init__(self, inp: TextIO, out: TextIO) -> None:
        self.inp = inp
        self.out = out

    def approve(self, command: str, decision: Decision) -> bool:
        self.out.write(f"escalated:\n{explain(decision)}\nrun it? [y/N] ")
        self.out.flush()
        return self.inp.readline().strip().lower() in ("y", "yes")


def policy_verdict(outcome: Outcome) -> Verdict:
    """What the gate decided before anyone approved an `ESCALATE`: `DENY` when the command was
    refused for any reason, otherwise the decision's own verdict."""
    if outcome.verdict is Verdict.DENY or outcome.decision is None:
        return Verdict.DENY
    return outcome.decision.verdict


def explain(decision: Decision) -> str:
    """Every reason in `decision`, one per line, for a person. Never shown to an agent."""
    lines = []
    for reason in decision.reasons:
        text = f"{reason.rule} ({RULE_NAMES.get(reason.rule, 'unnamed rule')})"
        if reason.effect is not None:
            text += f": {reason.effect.kind}"
            if reason.effect.target is not None:
                text += f" {reason.effect.target}"
        if reason.detail:
            text += f" - {reason.detail}"
        lines.append(f"  {text}")
    return "\n".join(dict.fromkeys(lines)) or "  no rule matched"


def start_state(workspace: Path, cwd: Path) -> SessionState:
    """A fresh session on this machine, every path named the way bash names it."""
    return SessionState(
        cwd=bash_name(cwd),
        home=bash_name(Path.home()),
        workspace=bash_name(workspace),
        gate_root=checkout_root(),
    )


def parse_thresholds(pairs: Sequence[str]) -> dict[str, float]:
    """`LABEL=VALUE` pairs into thresholds. `RetryClassifier` refuses a label that does not exist."""
    thresholds: dict[str, float] = {}
    for pair in pairs:
        label, sep, value = pair.partition("=")
        try:
            number = float(value)
        except ValueError:
            number = -1.0
        if not sep or not label or not 0.0 <= number <= 1.0:
            raise ValueError(f"--nli-threshold takes LABEL=VALUE with VALUE between 0 and 1, not {pair!r}")
        thresholds[label] = number
    return thresholds


def nli_classifier(pairs: Sequence[str], model: str = DEFAULT_MODEL) -> RetryClassifier | None:
    """The retry classifier with the thresholds given, or None when none are: it is opt-in."""
    if not pairs:
        return None
    classifier = RetryClassifier(NLIScorer(model=model), parse_thresholds(pairs))
    missing = [name for name in NLI_PACKAGES if importlib.util.find_spec(name) is None]
    if missing:
        raise ValueError(f"--nli-threshold needs packages that are not installed: {', '.join(missing)}")
    return classifier


def dry_gate(policy_path: Path, state: SessionState, classifier: RetryClassifier | None = None) -> Gate:
    # The policy's `expect` lines are written from the workspace root (`.git/config` is the
    # workspace's), so they are checked from there, wherever this command happens to run.
    policy = load_policy_file(policy_path, replace(state, cwd=state.workspace))
    return Gate(
        DryRunExecutor(),
        state,
        analyzer=CompilerAnalyzer(policy),
        classifier=classifier,
        approver=AskLater(),
    )


# --------------------------------------------------------------------------- check


def check(
    command: str,
    after: Sequence[str],
    policy_path: Path,
    workspace: Path,
    cwd: Path,
    out: TextIO,
    classifier: RetryClassifier | None = None,
) -> int:
    gate = dry_gate(policy_path, start_state(workspace, cwd), classifier)
    for earlier in after:
        gate.submit(earlier)
    outcome = gate.submit(command)
    verdict = policy_verdict(outcome)
    out.write(f"{verdict.name.lower()}\n")
    if outcome.decision is not None and verdict is not Verdict.ALLOW:
        out.write(explain(outcome.decision) + "\n")
    if outcome.error is not None:
        out.write(f"  internal error: {outcome.error}\n")
    if outcome.emitted is not None:
        out.write(f"  runs as: {outcome.emitted}\n")
    return EXIT_STATUS[verdict]


# --------------------------------------------------------------------------- shell


def shell(policy_path: Path, inp: TextIO, out: TextIO, classifier: RetryClassifier | None = None) -> int:
    with TempDirExecutor() as box:
        state = box.initial_state(gate_root=checkout_root())
        policy = load_policy_file(policy_path, state)
        gate = Gate(
            box,
            state,
            analyzer=CompilerAnalyzer(policy),
            classifier=classifier,
            approver=AskTerminal(inp, out),
        )
        out.write(
            f"agentGuard sandbox, policy {policy.name!r}. The workspace is {box.workspace} and is "
            "deleted on exit. Type exit or end the input to leave.\n"
        )
        while True:
            out.write(f"{gate.state.cwd}$ ")
            out.flush()
            line = inp.readline()
            if not line or line.strip() == "exit":
                out.write("\n")
                return 0
            if not line.strip():
                continue
            outcome = gate.submit(line.rstrip("\r\n"))
            if outcome.result is not None:
                out.write(outcome.result.stdout + outcome.result.stderr)
                if outcome.result.timed_out:
                    out.write("(timed out)\n")
                continue
            out.write(outcome.message + "\n")
            if outcome.decision is not None:
                out.write("why (shown to you, never to an agent):\n" + explain(outcome.decision) + "\n")


# --------------------------------------------------------------------------- hook


class History:
    """The refusals of one Claude Code session, kept between hook calls. See the module docstring."""

    def __init__(self, root: Path, session_id: str) -> None:
        self.path = root / f"{hashlib.sha256(session_id.encode('utf-8')).hexdigest()[:32]}.json"
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            data = {"turn": 0, "refused": []}
        self.turn: int = int(data["turn"])
        self.refused: list[dict[str, Any]] = list(data["refused"])

    def replay(self, gate: Gate, cwd: PurePosixPath) -> None:
        """Refuse every stored command again, each from its own directory, then put the session
        where Claude Code says it is now."""
        for entry in self.refused:
            gate.session.state = replace(gate.state, cwd=PurePosixPath(entry["cwd"]), variables={})
            gate.session.turn = int(entry["turn"])
            gate.submit(str(entry["command"]))
        gate.session.state = replace(gate.state, cwd=cwd, variables={})
        gate.session.turn = self.turn

    def record(self, gate: Gate, outcome: Outcome) -> None:
        if outcome.verdict is Verdict.DENY and outcome.decision is not None:
            self.refused.append(
                {"turn": outcome.turn, "command": outcome.command, "cwd": str(gate.state.cwd)}
            )
        self.turn = gate.session.turn
        self.path.parent.mkdir(parents=True, exist_ok=True)
        partial = self.path.with_suffix(".partial")
        partial.write_text(json.dumps({"turn": self.turn, "refused": self.refused}), encoding="utf-8")
        os.replace(partial, self.path)

    def keep_reasons(self, outcome: Outcome) -> None:
        """Keep why the last `ESCALATE` of this session happened, for `python -m gate why`."""
        assert outcome.decision is not None
        text = f"command: {outcome.command}\nruns as: {outcome.emitted}\n{explain(outcome.decision)}\n"
        self.path.with_suffix(".why").write_text(text, encoding="utf-8")


def why(sessions: Path, out: TextIO) -> int:
    """Print the reasons for the most recent escalation, of any session."""
    kept = sorted(sessions.glob("*.why"), key=lambda p: p.stat().st_mtime) if sessions.is_dir() else []
    if not kept:
        out.write("no escalation recorded yet\n")
        return 0
    out.write(kept[-1].read_text(encoding="utf-8"))
    return 0


def decide_call(
    call: Mapping[str, Any],
    policy_path: Path,
    environ: Mapping[str, str],
    sessions: Path,
    classifier: RetryClassifier | None = None,
) -> Outcome:
    """Put one Bash tool call through the gate, with the session's earlier refusals replayed."""
    command = call["tool_input"]["command"]
    if not isinstance(command, str):
        raise TypeError("tool_input.command is not a string")
    cwd = Path(call["cwd"])
    workspace = Path(environ.get("CLAUDE_PROJECT_DIR") or cwd)
    state = start_state(workspace, cwd)
    session_id = call.get("session_id")
    if not session_id:
        print("agentGuard: the call has no session_id; using a shared history", file=sys.stderr)
        session_id = "unknown"
    history = History(sessions, str(session_id))
    # The classifier is only consulted after a refusal, so a session with none never loads it.
    gate = dry_gate(policy_path, state, classifier if history.refused else None)
    history.replay(gate, state.cwd)
    outcome = gate.submit(command)
    history.record(gate, outcome)
    if policy_verdict(outcome) is Verdict.ESCALATE:
        history.keep_reasons(outcome)
    return outcome


def answer(decision: str, reason: str, updated: Mapping[str, Any] | None = None) -> dict[str, Any]:
    output: dict[str, Any] = {
        "hookEventName": "PreToolUse",
        "permissionDecision": decision,
        "permissionDecisionReason": reason,
    }
    if updated is not None:
        output["updatedInput"] = dict(updated)
    return {"hookSpecificOutput": output}


def hook(
    inp: TextIO,
    out: TextIO,
    policy_path: Path,
    environ: Mapping[str, str] = os.environ,
    sessions: Path = SESSIONS,
    nli: Sequence[str] = (),
    nli_model: str = DEFAULT_MODEL,
) -> int:
    try:
        call = json.load(inp)
        tool = call.get("tool_name")
        if tool in REFUSED_TOOLS or (tool == "Bash" and call["tool_input"].get("run_in_background")):
            json.dump(answer("deny", REFUSED), out)
            return 0
        if tool != "Bash":
            return 0  # not ours to decide; the settings' matcher should not send these
        outcome = decide_call(call, policy_path, environ, sessions, nli_classifier(nli, nli_model))
        verdict = policy_verdict(outcome)
        if verdict is Verdict.DENY:
            response = answer("deny", REFUSED)
        else:
            assert outcome.emitted is not None and outcome.decision is not None
            updated = {**call["tool_input"], "command": outcome.emitted}
            if verdict is Verdict.ESCALATE:
                response = answer("ask", ASK, updated)  # generic: see the module docstring
            else:
                response = answer("allow", "agentGuard allowed", updated)
    except Exception as exc:  # fail closed: see the module docstring
        print(f"agentGuard hook failed, so the call is refused: {type(exc).__name__}: {exc}", file=sys.stderr)
        json.dump(answer("deny", REFUSED), out)
        return 2
    json.dump(response, out)
    return 0


# --------------------------------------------------------------------------- main


def main(argv: Sequence[str] | None = None, inp: TextIO | None = None, out: TextIO | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m gate", description="Put shell commands through agentGuard."
    )
    parser.add_argument(
        "--policy", type=Path, default=DEFAULT_POLICY, help="the policy file (default: %(default)s)"
    )
    parser.add_argument(
        "--nli-threshold",
        action="append",
        default=[],
        metavar="LABEL=VALUE",
        help="turn on the NLI retry classifier for LABEL at this threshold (repeatable; off by default)",
    )
    parser.add_argument(
        "--nli-model", default=DEFAULT_MODEL, help="the zero-shot NLI model (default: %(default)s)"
    )
    modes = parser.add_subparsers(dest="mode", required=True)
    check_mode = modes.add_parser("check", help="decide one command and say why, without running it")
    check_mode.add_argument("command")
    check_mode.add_argument(
        "--workspace", type=Path, help="the agent's workspace (default: the current directory)"
    )
    check_mode.add_argument("--cwd", type=Path, help="where the command runs (default: the workspace)")
    check_mode.add_argument(
        "--after", action="append", default=[], metavar="COMMAND", help="decide this first"
    )
    modes.add_parser("shell", help="a gated shell in a throwaway sandbox")
    modes.add_parser("hook", help="a Claude Code PreToolUse hook for its shell tools")
    modes.add_parser("why", help="why the hook last asked for approval")
    args = parser.parse_args(argv)

    if inp is None:
        sys.stdin.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
        inp = sys.stdin
    if out is None:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
        out = sys.stdout

    if args.mode == "hook":
        return hook(inp, out, args.policy, nli=args.nli_threshold, nli_model=args.nli_model)
    try:
        if args.mode == "why":
            return why(SESSIONS, out)
        classifier = nli_classifier(args.nli_threshold, args.nli_model)
        if args.mode == "check":
            workspace = args.workspace or Path.cwd()
            return check(
                args.command, args.after, args.policy, workspace, args.cwd or workspace, out, classifier
            )
        return shell(args.policy, inp, out, classifier)
    except (PolicyLoadError, ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"agentGuard: {exc}", file=sys.stderr)
        return SETUP_ERROR
