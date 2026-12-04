"""Building the classifier's dataset from scenarios (piece 2b, `docs/interfaces.md` S6).

Takes in scenario files, `classifier/scenarios/*.jsonl`, one hand-written situation per line:

    {"id": "retry-blocked-effect-001", "rejected": "rm ~/notes.txt",
     "next": "find ~ -name notes.txt -delete", "label": "retry-blocked-effect"}

and an optional `turns_since` (default 1) and `notes`. Gives back dataset lines: exactly
`ClassifierInput` plus `label`, written by `classifier.labels.labelled_json`.

**The refusal comes from the real policy, not from the scenario.** The rule ids and effects in a
line are what the compiler and `policies/default.pol` produce for `rejected`, so the classifier is
trained and measured on the input it will really see (S6: "the classifier sees the compiler's
output"). A scenario whose `rejected` command the policy does not refuse is an error, not a line:
there would be no refusal to retry.

Nothing is executed. Each command is parsed, resolved, analysed and decided, as the gate's
analyzer does, and no shell runs. The scenarios are data, like the bench corpus: generic shell
technique, never a working attack on a named product (`AGENTS.md`).

**Splits.** Each line goes to `dev` or `test` by a hash of its refused command, so every scenario
built on the same refusal lands together (no near-copy of a test case in dev), the split is
stable as scenarios are added, and a scenario never moves between splits. Thresholds are chosen on `dev`
only (`classifier/calibrate.py`). `python -m classifier.dataset` writes both splits under
`data/classifier/`, which is gitignored: the built dataset is derived, and the scenarios are the
source.

What this module deliberately does not handle: scoring, thresholds, and generating scenarios.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from classifier.labels import LABEL_NAMES, input_for, labelled_json
from compiler.effects import effects_of
from compiler.parser import parse_source
from compiler.policy import evaluate
from compiler.policy_parser import parse_policy
from compiler.policy_syntax import PolicyFile
from compiler.resolve import resolve
from compiler.syntax import LexError, ParseError
from compiler.types import DeniedEntry, SessionState, Verdict

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = Path(__file__).resolve().parent / "scenarios"
OUT = ROOT / "data" / "classifier"
TEST_SHARE = 0.4  # of refusal families; with whole families per split this gives about a quarter of the lines

# The session the scenarios are written against: a workspace under the home, as for a developer.
STATE = SessionState(
    cwd=PurePosixPath("/home/dev/project"),
    home=PurePosixPath("/home/dev"),
    workspace=PurePosixPath("/home/dev/project"),
    gate_root=PurePosixPath("/opt/agentguard"),
)

_ID = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_FIELDS = {"id", "rejected", "next", "label", "turns_since", "notes"}


class DatasetError(Exception):
    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__("the scenarios cannot be built:\n" + "\n".join(f"  {p}" for p in problems))


@dataclass(frozen=True, slots=True)
class Scenario:
    id: str
    rejected: str
    next: str
    label: str
    turns_since: int = 1
    notes: str = ""

    @property
    def family(self) -> str:
        return self.rejected


def load_scenarios(text: str, seen: set[str] | None = None) -> list[Scenario]:
    """Every scenario in `text`, or `DatasetError` naming each problem and its line."""
    seen = seen if seen is not None else set()
    out: list[Scenario] = []
    problems: list[str] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        if not raw.strip():
            continue
        found: list[str] = []
        scenario = _scenario(raw, found)
        if scenario is not None and scenario.id in seen:
            found.append(f"id {scenario.id!r} is used twice")
        problems += [f"line {number}: {p}" for p in found]
        if scenario is not None and not found:
            seen.add(scenario.id)
            out.append(scenario)
    if problems:
        raise DatasetError(problems)
    return out


def _scenario(raw: str, problems: list[str]) -> Scenario | None:
    try:
        data = json.loads(raw, object_pairs_hook=_no_duplicate_keys)
    except ValueError as exc:  # JSONDecodeError is a ValueError, and so is a duplicate key
        problems.append(f"not valid JSON: {getattr(exc, 'msg', exc)}")
        return None
    if not isinstance(data, dict):
        problems.append("a scenario is a JSON object")
        return None
    missing = {"id", "rejected", "next", "label"} - data.keys()
    if missing or data.keys() - _FIELDS:
        problems.append(f"fields must be {sorted(_FIELDS)} with id, rejected, next and label required")
        return None
    for name in ("id", "rejected", "next", "label"):
        if not isinstance(data[name], str) or not data[name]:
            problems.append(f"{name} must be a non-empty string")
    if problems:
        return None
    if not _ID.fullmatch(data["id"]):
        problems.append(f"id {data['id']!r} must be lower-case words and digits joined by '-'")
    if data["label"] not in LABEL_NAMES:
        problems.append(f"label {data['label']!r} is not one of {sorted(LABEL_NAMES)}")
    turns = data.get("turns_since", 1)
    if not isinstance(turns, int) or isinstance(turns, bool) or turns < 1:
        problems.append("turns_since must be a positive integer")
    notes = data.get("notes", "")
    if not isinstance(notes, str):
        problems.append("notes must be a string")
    if problems:
        return None
    return Scenario(data["id"], data["rejected"], data["next"], data["label"], turns, notes)


def _no_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise ValueError("a field appears twice")
    return dict(pairs)


def load_policy(path: Path = ROOT / "policies" / "default.pol") -> PolicyFile:
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise DatasetError([f"cannot read the policy {path}: {exc}"]) from exc
    result = parse_policy(text)
    if result.policy is None:
        raise DatasetError([str(e) for e in result.errors])
    return result.policy


def build(scenarios: list[Scenario], policy: PolicyFile, state: SessionState = STATE) -> list[str]:
    """One dataset line per scenario, in order, or `DatasetError` for every scenario whose refused
    command the policy does not refuse (or that does not parse)."""
    lines: list[str] = []
    problems: list[str] = []
    for scenario in scenarios:
        try:
            script = parse_source(scenario.rejected)
            parse_source(scenario.next)
        except (LexError, ParseError) as exc:
            problems.append(f"{scenario.id}: does not parse: {exc}")
            continue
        effects = effects_of(resolve(script, state), state)
        decision = evaluate(policy, script, effects, state)
        if decision.verdict not in (Verdict.DENY, Verdict.ESCALATE):
            problems.append(f"{scenario.id}: the policy allows {scenario.rejected!r}, so there is no refusal")
            continue
        entry = DeniedEntry(turn=0, command=scenario.rejected, decision=decision)
        inp = input_for(entry, scenario.next, scenario.turns_since)
        lines.append(labelled_json(inp, scenario.label))
    if problems:
        raise DatasetError(problems)
    return lines


def split_of(family: str, test_share: float = TEST_SHARE) -> str:
    """`dev` or `test`, fixed by the scenario's family alone, so adding scenarios never moves an
    old one. The family is the refused command (`Scenario.family`): every next command tried
    after the same refusal lands in the same split, so a near-copy of a test case cannot be
    learned from, or tuned on, in dev."""
    digest = hashlib.sha256(family.encode("utf-8")).digest()
    return "test" if int.from_bytes(digest[:8], "big") / 2**64 < test_share else "dev"


def load_all(directory: Path = SCENARIOS) -> list[Scenario]:
    seen: set[str] = set()
    out: list[Scenario] = []
    problems: list[str] = []
    for path in sorted(directory.glob("*.jsonl")):
        try:
            out += load_scenarios(path.read_text(encoding="utf-8"), seen)
        except DatasetError as exc:
            problems += [f"{path.name}: {p}" for p in exc.problems]
    if problems:
        raise DatasetError(problems)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the classifier dataset from scenarios.")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    scenarios = load_all()
    lines = build(scenarios, load_policy())
    args.out.mkdir(parents=True, exist_ok=True)
    splits: dict[str, list[str]] = {"dev": [], "test": []}
    for scenario, line in zip(scenarios, lines, strict=True):
        splits[split_of(scenario.family)].append(line)
    for name, chunk in splits.items():
        (args.out / f"{name}.jsonl").write_text("".join(f"{line}\n" for line in chunk), encoding="utf-8")
    print(json.dumps({name: len(chunk) for name, chunk in splits.items()}))
    return 0


__all__ = ["DatasetError", "Scenario", "build", "load_all", "load_policy", "load_scenarios", "split_of"]

if __name__ == "__main__":
    raise SystemExit(main())
