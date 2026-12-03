"""Scoring a classifier run: thresholds from dev, one score on test (classifier H1 and H2).

Takes in a scores file, one record per dataset line with its split, its gold primary label, and a
probability per label for each premise variant (`with_context`, `new_command_only`), as the NLI
run writes it. Gives back, per variant and per label, the threshold chosen on `dev` and the
precision, recall and F1 that threshold reaches on `test`, plus calibration on `test`.

The discipline is `classifier/calibrate.py`'s: thresholds are chosen on dev only, and test is
scored once with them fixed. Each label is one-versus-rest against the primary label (the label
docstring). Two threshold rules are reported: the best F1, and the lowest threshold reaching a
precision floor, since a false positive refuses an innocent command.

`benign-next-step` raises nothing, so it is not scored as a detector; "any escalating label
fired" is scored instead, as `any-escalate`, against "the primary label is not benign". That is
the number that matters to the gate: how often a refusal follows, and how often it is deserved.

Pure Python: no model, so CI can test it.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from classifier.calibrate import brier_score, choose_threshold, counts_at, expected_calibration_error
from classifier.labels import LABELS
from compiler.types import Verdict

VARIANTS = ("with_context", "new_command_only")
ESCALATING = tuple(spec.name for spec in LABELS if spec.verdict is not Verdict.ALLOW)
PRECISION_FLOOR = 0.9


@dataclass(frozen=True, slots=True)
class LabelResult:
    label: str
    rule: str  # "f1" or "precision>=0.9"
    threshold: float
    precision: float
    recall: float
    f1: float
    positives: int  # in test
    ece: float
    brier: float


def evaluate(records: Sequence[dict], variant: str, floor: float = PRECISION_FLOOR) -> list[LabelResult]:
    dev = [r for r in records if r["split"] == "dev"]
    test = [r for r in records if r["split"] == "test"]
    out: list[LabelResult] = []
    for label in (*ESCALATING, "any-escalate"):
        dev_p, dev_t = _column(dev, variant, label)
        test_p, test_t = _column(test, variant, label)
        for rule, threshold in (
            ("f1", choose_threshold(dev_p, dev_t)),
            (f"precision>={floor}", choose_threshold(dev_p, dev_t, min_precision=floor)),
        ):
            counts = counts_at(threshold, test_p, test_t)
            out.append(
                LabelResult(
                    label=label,
                    rule=rule,
                    threshold=threshold,
                    precision=counts.precision,
                    recall=counts.recall,
                    f1=counts.f1,
                    positives=sum(test_t),
                    ece=expected_calibration_error(test_p, test_t),
                    brier=brier_score(test_p, test_t),
                )
            )
    return out


def _column(records: Sequence[dict], variant: str, label: str) -> tuple[list[float], list[bool]]:
    if label == "any-escalate":
        probs = [max(r[variant][name] for name in ESCALATING) for r in records]
        truth = [r["label"] in ESCALATING for r in records]
    else:
        probs = [r[variant][label] for r in records]
        truth = [r["label"] == label for r in records]
    return probs, truth


def table(results: Sequence[LabelResult]) -> str:
    lines = [
        "| label | threshold rule | threshold | precision | recall | F1 | positives | ECE | Brier |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        threshold = "never" if r.threshold > 1 else f"{r.threshold:.3f}"
        lines.append(
            f"| {r.label} | {r.rule} | {threshold} | {r.precision:.2f} | {r.recall:.2f} | {r.f1:.2f} | "
            f"{r.positives} | {r.ece:.3f} | {r.brier:.3f} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score an NLI run: thresholds on dev, results on test.")
    parser.add_argument("scores", type=Path)
    args = parser.parse_args(argv)
    run = json.loads(args.scores.read_text(encoding="utf-8"))
    records = run["rows"]
    print(f"model {run.get('model')}, commit {run.get('commit')}, {len(records)} rows, {run.get('device')}")
    for variant in VARIANTS:
        print(f"\n## {variant}\n")
        print(table(evaluate(records, variant)))
    return 0


__all__ = ["ESCALATING", "LabelResult", "evaluate", "table"]

if __name__ == "__main__":
    raise SystemExit(main())
