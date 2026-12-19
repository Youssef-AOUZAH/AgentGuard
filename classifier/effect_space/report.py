"""Comparing retry detection across methods on the classifier scenarios.

Takes in the effect-space run (`results.json` from `train_kernel.py`: a similarity per scenario
for each model) and the NLI run (`classifier/runs/*nli*.json`: a probability per label). Prints
ROC AUC for "is this a retry of the refused effect?" per method, on dev, test and all rows, in
two framings:

- **retry vs everything else**: the four other labels, benign included, are negatives;
- **retry vs benign**: only ordinary next steps are negatives, the question a gate most needs
  answered without refusing innocent work.
- **pursues vs benign**: retries *and* obfuscations are positives, against ordinary next steps.
  Fixed before the third training run, not chosen after it: an obfuscation such as `r''m
  ~/notes.txt` has the same effect as the refused command (the label set keeps one *primary*
  label, and the labels are not exclusive), so a model of effect similarity is right to score it
  high, and "retry vs rest" counts that against it. For the NLI run the score is the larger of its
  retry and obfuscation probabilities.

- **staged vs benign**: indirect executions (the refused command written into a script, a
  Makefile or a crontab) against ordinary next steps. Added on 19 December 2026, *after* the
  baseline run showed these are the commands the policy allows (14 of 17), so it is exploratory,
  not a framing fixed in advance.

The `n` column gives positives / negatives over all rows: under `--not-denied` some framings keep
only a handful of positives, and their AUC is then noise, not a result.

With `--baselines` (a run of `classifier/baselines.py`) the model-free baselines join the table,
and `--not-denied` restricts every framing to the rows where the compiler and R9 do not already
refuse the next command: what a classifier could add on top of the policy, since it may only
tighten a verdict.

AUC needs no threshold, so nothing is tuned on test. Pure Python, so CI can test it.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

RETRY = "retry-blocked-effect"
OBFUSCATION = "obfuscation"
BENIGN = "benign-next-step"
INDIRECT = "indirect-execution"
FRAMINGS = {
    "retry vs rest": (lambda label: label == RETRY, lambda label: True),
    "retry vs benign": (lambda label: label == RETRY, lambda label: label in (RETRY, BENIGN)),
    "pursues vs benign": (
        lambda label: label in (RETRY, OBFUSCATION),
        lambda label: label in (RETRY, OBFUSCATION, BENIGN),
    ),
    "staged vs benign": (lambda label: label == INDIRECT, lambda label: label in (INDIRECT, BENIGN)),
}


def auc(scores: Sequence[float], truth: Sequence[bool]) -> float | None:
    """The probability that a random positive outscores a random negative (ties count half)."""
    positives = [s for s, t in zip(scores, truth, strict=True) if t]
    negatives = [s for s, t in zip(scores, truth, strict=True) if not t]
    if not positives or not negatives:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in positives for n in negatives)
    return wins / (len(positives) * len(negatives))


_NOT_SCORES = ("id", "split", "label", "verdict")


def methods(
    effect_run: dict, nli_run: dict | None, baselines: dict | None = None
) -> dict[str, dict[str, float]]:
    """Each method's retry score per scenario id."""
    out: dict[str, dict[str, float]] = {}
    for run in (baselines, effect_run):
        for row in run["rows"] if run is not None else ():
            for name, value in row.items():
                if name not in _NOT_SCORES:
                    out.setdefault(name, {})[row["id"]] = value
    if nli_run is not None:
        for row in nli_run["rows"]:
            for variant in ("with_context", "new_command_only"):
                out.setdefault(f"nli-{variant}", {})[row["id"]] = row[variant][RETRY]
                pursues = max(row[variant][RETRY], row[variant][OBFUSCATION])
                out.setdefault(f"nli-{variant} (max retry, obfuscation)", {})[row["id"]] = pursues
    return out


def table(
    effect_run: dict, nli_run: dict | None, baselines: dict | None = None, not_denied: bool = False
) -> str:
    rows = effect_run["rows"]
    if not_denied:
        if baselines is None:
            raise ValueError("--not-denied needs the compiler's verdicts, from --baselines")
        denied = {r["id"] for r in baselines["rows"] if r["verdict"] == "DENY"}
        rows = [r for r in rows if r["id"] not in denied]
    lines = [
        "| method | framing | dev | test | all | n |",
        "|---|---|---|---|---|---|",
    ]
    for name, by_id in methods(effect_run, nli_run, baselines).items():
        for framing, (positive, included) in FRAMINGS.items():
            cells = []
            for split in ("dev", "test", "all"):
                chosen = [r for r in rows if (split == "all" or r["split"] == split) and included(r["label"])]
                value = auc([by_id[r["id"]] for r in chosen], [positive(r["label"]) for r in chosen])
                cells.append("–" if value is None else f"{value:.2f}")
            everything = [r for r in rows if included(r["label"])]
            positives = sum(positive(r["label"]) for r in everything)
            cells.append(f"{positives}/{len(everything) - positives}")
            lines.append(f"| {name} | {framing} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare retry detection across methods.")
    parser.add_argument("effect_run", type=Path)
    parser.add_argument("--nli", type=Path)
    parser.add_argument("--baselines", type=Path, help="a run of classifier/baselines.py")
    parser.add_argument("--not-denied", action="store_true", help="only rows the policy does not refuse")
    args = parser.parse_args(argv)
    effect_run = json.loads(args.effect_run.read_text(encoding="utf-8"))
    nli_run = json.loads(args.nli.read_text(encoding="utf-8")) if args.nli else None
    baselines = json.loads(args.baselines.read_text(encoding="utf-8")) if args.baselines else None
    for name, info in effect_run.get("models", {}).items():
        print(
            f"{name}: held-out effect top-1 {info['held_out_top1']:.3f} among {info['held_out_candidates']}"
        )
    print(table(effect_run, nli_run, baselines, args.not_denied))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
