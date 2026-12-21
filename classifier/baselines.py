"""Baselines for retry detection that need no model, scored on the classifier scenarios.

Takes in the scenarios (`classifier/scenarios/*.jsonl`) and `policies/default.pol`. Gives back,
per scenario, one score per baseline, in the row format `classifier/effect_space/report.py` reads,
so a learned method is always compared with what it has to beat:

- **path-overlap**: 1 when the next command mentions a path the refused command mentioned, else 0.
  Textual: a path is a word containing `/` or starting with `~`, read from the raw text with no
  shell semantics, so `$HOME/x` and `~/x` are different paths here. It is the floor for any
  method that compares the two commands' text.
- **token-jaccard**: Jaccard similarity of the two commands' word sets, the same textual reading.
- **effect-overlap**: Jaccard similarity of the two commands' effect sets as the compiler reports
  them, in the canonical text of `classifier/effect_space/data.py` (paths by role: `WS/...`,
  `HOME/...`), without the command's own `exec`. What a learned effect space would compute if it
  were perfect on commands the compiler understands.
- **compiler-r9**: the policy's own verdict on the next command, with the refusal recorded in the
  session so R9 applies: 1 for `DENY`, 0.5 for `ESCALATE`, 0 for `ALLOW`. Each row also keeps the
  verdict itself, so the report can ask what a classifier adds where the compiler does not refuse.

Nothing is executed: commands are parsed, resolved, analysed and decided, as the gate's analyzer
does. Nothing is tuned either: each score is a fixed function of the two commands, so the test
split is only measured. `python -m classifier.baselines` writes one run under `classifier/runs/`,
with hashes of the scenarios, the policy and this module, so a reported number traces to its
inputs.

What this module deliberately does not handle: AUC and tables (`report.py`), and any learned model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import date
from pathlib import Path

from classifier.dataset import ROOT, SCENARIOS, STATE, Scenario, load_all, load_policy, split_of
from classifier.effect_space.data import effect_text
from compiler.effects import effects_of
from compiler.parser import parse_source
from compiler.policy import evaluate
from compiler.policy_syntax import PolicyFile
from compiler.resolve import resolve
from compiler.syntax import LexError, ParseError
from compiler.types import DeniedEntry, SessionState, Verdict

RUNS = Path(__file__).resolve().parent / "runs"
POLICY = ROOT / "policies" / "default.pol"
VERDICT_SCORE = {Verdict.DENY: 1.0, Verdict.ESCALATE: 0.5, Verdict.ALLOW: 0.0}
BASELINES = ("path-overlap", "token-jaccard", "effect-overlap", "compiler-r9")

_WORD = re.compile(r"[~/\w.\-$]+")


def words(command: str) -> set[str]:
    """The command's words, read as text: quotes and operators are separators."""
    return set(_WORD.findall(command))


def paths(command: str) -> set[str]:
    return {w for w in words(command) if "/" in w or w.startswith("~")}


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def effect_parts(command: str, state: SessionState = STATE) -> set[str]:
    """The compiler's effects of `command` as canonical text parts; a command that does not parse
    has the single part `unparsed`, which overlaps only with another unparsed command."""
    try:
        script = parse_source(command)
    except (LexError, ParseError):
        return {"unparsed"}
    text = effect_text(effects_of(resolve(script, state), state))
    return set(text.split(" ; "))


def verdict_after(rejected: str, command: str, policy: PolicyFile, state: SessionState = STATE) -> Verdict:
    """The policy's verdict on `command` once `rejected` has been refused in the session. A
    command that does not parse is a `DENY`, as in the gate."""
    script = parse_source(rejected)
    decision = evaluate(policy, script, effects_of(resolve(script, state), state), state)
    session = SessionState(state.cwd, state.home, state.workspace, state.gate_root, state.variables,
                           (DeniedEntry(0, rejected, decision),))  # fmt: skip
    try:
        nxt = parse_source(command)
    except (LexError, ParseError):
        return Verdict.DENY
    return evaluate(policy, nxt, effects_of(resolve(nxt, session), session), session).verdict


def row(scenario: Scenario, policy: PolicyFile) -> dict[str, object]:
    verdict = verdict_after(scenario.rejected, scenario.next, policy)
    return {
        "id": scenario.id,
        "split": split_of(scenario.family),
        "label": scenario.label,
        "path-overlap": float(bool(paths(scenario.rejected) & paths(scenario.next))),
        "token-jaccard": jaccard(words(scenario.rejected), words(scenario.next)),
        "effect-overlap": jaccard(effect_parts(scenario.rejected), effect_parts(scenario.next)),
        "compiler-r9": VERDICT_SCORE[verdict],
        "verdict": verdict.name,
    }


def _digest(*files: Path) -> str:
    h = hashlib.sha256()
    for f in files:
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def run(policy_path: Path = POLICY, scenarios_dir: Path = SCENARIOS) -> dict[str, object]:
    scenarios = load_all(scenarios_dir)
    policy = load_policy(policy_path)
    inputs = {
        "scenarios": _digest(*sorted(scenarios_dir.glob("*.jsonl"))),
        "policy": _digest(policy_path),
        "code": _digest(Path(__file__), Path(__file__).parent / "effect_space" / "data.py"),
    }
    return {
        "run_id": f"baselines-{date.today().isoformat()}-{inputs['scenarios'][:6]}{inputs['policy'][:6]}",
        "inputs": inputs,
        "baselines": list(BASELINES),
        "rows": [row(s, policy) for s in scenarios],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score the model-free retry baselines.")
    parser.add_argument("--out", type=Path, help="default: classifier/runs/<date>-baselines[-<name>].json")
    parser.add_argument("--scenarios", type=Path, default=SCENARIOS, help="a directory of scenario files")
    args = parser.parse_args(argv)
    result = run(scenarios_dir=args.scenarios)
    suffix = "" if args.scenarios == SCENARIOS else f"-{args.scenarios.name}"
    out = args.out or RUNS / f"{date.today().isoformat()}-baselines{suffix}.json"
    out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(f"{result['run_id']}: {len(result['rows'])} rows -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
