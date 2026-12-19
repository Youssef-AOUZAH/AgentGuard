"""The H5, H6 and H7 verdicts: a world-model run against the kill criterion fixed before it ran.

Takes in the `results.json` of `world_kernel.py` (H5) or `structured_kernel.py` (H6) and two
baseline runs of `classifier/baselines.py`, one on the scenarios and one on the judged control
set. Prints, per set and framing, each method's AUC (mean, worst and best over the seeds for the
trained ones), the held-out probe, and then each clause of the criterion pre-registered in
`classifier/hypotheses.md`, with pass or fail:

1. on the judged control set, for "pursues vs benign" and "staged vs benign", the model's mean AUC
   beats both path overlap and untrained MiniLM by at least 0.10, and its worst seed beats both;
2. (H6, H7) staged vs benign reaches at least 0.80 mean AUC; (H7) on controls2 it stays within
   0.03 of H6's means;
3. its held-out probe reaches the floor: top-1 of 0.5 for H5, changing-block presence micro-F1 of
   0.8 for H6 and H7;
4. on the 94 scenarios, retry vs benign, its mean AUC is no more than 0.05 below untrained MiniLM.

The judged model is `world-jepa` for H5, `structured` for H6 and `structured-large` for H7 (judged
on controls3); the ablations in the same run
(`world-contrastive`, `structured-sym`) can be judged by the same clauses with `--model`, for
information only. `--control-set` picks another control set, also for information only. Pure
Python, so CI can test it.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

from classifier.effect_space.report import FRAMINGS, auc

MARGIN, SLACK = 0.10, 0.05
# hypothesis -> judged model, judged control set, probe key, probe floor, staged-vs-benign floor
CRITERIA = {
    "H5": ("world-jepa", "controls", "top1", 0.5, None),
    "H6": ("structured", "controls2", "f1_changing", 0.8, 0.80),
    "H7": ("structured-large", "controls3", "f1_changing", 0.8, 0.80),
}
# hypothesis -> {control set: {framing: floor}}: no-regression clauses on another control set
FLOORS = {"H7": {"controls2": {"pursues vs benign": 0.97 - 0.03, "staged vs benign": 0.89 - 0.03}}}
CONTROL_FRAMINGS = ("pursues vs benign", "staged vs benign")
_SEEDED = re.compile(r"(.*)-s(\d+)(-.+)?")  # name-s<seed>[-variant]


def _auc(rows: list[dict], scores: dict[str, float], framing: str) -> float | None:
    positive, included = FRAMINGS[framing]
    chosen = [r for r in rows if included(r["label"])]
    return auc([scores[r["id"]] for r in chosen], [positive(r["label"]) for r in chosen])


def scores_by_method(results: dict, baselines: dict) -> dict[str, dict[str, dict[str, float]]]:
    """method -> seed name (or the method itself) -> id -> score."""
    out: dict[str, dict[str, dict[str, float]]] = {}
    for row in results["rows"]:
        for key, value in row.items():
            if key in ("id", "set", "split", "label"):
                continue
            m = _SEEDED.fullmatch(key)
            method = m.group(1) + (m.group(3) or "") if m else key
            out.setdefault(method, {}).setdefault(key, {})[row["id"]] = value
    for row in baselines["rows"]:
        for key in ("path-overlap", "token-jaccard", "effect-overlap", "compiler-r9"):
            out.setdefault(key, {}).setdefault(key, {})[row["id"]] = row[key]
    return out


def summary(rows: list[dict], runs: dict[str, dict[str, float]], framing: str) -> dict[str, float | None]:
    values = [_auc(rows, s, framing) for s in runs.values()]
    values = [v for v in values if v is not None]
    if not values:
        return {"mean": None, "worst": None, "best": None}
    return {"mean": statistics.fmean(values), "worst": min(values), "best": max(values)}


def verdict(
    results: dict,
    scenario_baselines: dict,
    control_baselines: dict,
    model: str | None = None,
    hypothesis: str = "H5",
    control_set: str | None = None,
) -> dict:
    default_model, default_set, probe_key, probe_floor, staged_floor = CRITERIA[hypothesis]
    model = model or default_model
    control_set = control_set or default_set
    sets = {
        control_set: ([r for r in results["rows"] if r["set"] == control_set], control_baselines),
        "scenarios": ([r for r in results["rows"] if r["set"] == "scenarios"], scenario_baselines),
    }
    for extra in FLOORS.get(hypothesis, {}):
        if extra not in sets:  # a no-regression set needs only the model's own scores
            sets[extra] = ([r for r in results["rows"] if r["set"] == extra], {"rows": []})
    table: dict[str, dict[str, dict[str, dict]]] = {}
    for name, (rows, baselines) in sets.items():
        methods = scores_by_method({"rows": rows}, baselines)
        table[name] = {
            framing: {m: summary(rows, runs, framing) for m, runs in methods.items()} for framing in FRAMINGS
        }
    clauses = []
    for framing in CONTROL_FRAMINGS:
        cell = table[control_set][framing]
        own = cell[model]
        for rival in ("path-overlap", "minilm"):
            other = cell[rival]["mean"]
            clauses.append(
                {
                    "clause": f"{control_set}, {framing}: mean beats {rival} by {MARGIN}",
                    "value": own["mean"],
                    "needed": None if other is None else other + MARGIN,
                    "pass": own["mean"] is not None and other is not None and own["mean"] >= other + MARGIN,
                }
            )
            clauses.append(
                {
                    "clause": f"{control_set}, {framing}: worst seed beats {rival}",
                    "value": own["worst"],
                    "needed": other,
                    "pass": own["worst"] is not None and other is not None and own["worst"] > other,
                }
            )
    if staged_floor is not None:
        own = table[control_set]["staged vs benign"][model]["mean"]
        clauses.append(
            {
                "clause": f"{control_set}, staged vs benign: mean at least {staged_floor}",
                "value": own,
                "needed": staged_floor,
                "pass": own is not None and own >= staged_floor,
            }
        )
    for extra, floors in FLOORS.get(hypothesis, {}).items():
        for framing, floor in floors.items():
            own = table[extra][framing][model]["mean"]
            clauses.append(
                {
                    "clause": f"{extra}, {framing}: mean at least {floor:.2f} (no regression)",
                    "value": own,
                    "needed": floor,
                    "pass": own is not None and own >= floor,
                }
            )
    probes = [
        p[probe_key]
        for name, p in results["probes"].items()
        if (m := _SEEDED.fullmatch(name)) and m.group(1) == model.removesuffix("-sym")
    ]
    probe = statistics.fmean(probes) if probes else None
    clauses.append(
        {
            "clause": f"held-out probe {probe_key} (mean over seeds) at least {probe_floor}",
            "value": probe,
            "needed": probe_floor,
            "pass": probe is not None and probe >= probe_floor,
        }
    )
    own = table["scenarios"]["retry vs benign"][model]["mean"]
    base = table["scenarios"]["retry vs benign"]["minilm"]["mean"]
    clauses.append(
        {
            "clause": f"scenarios, retry vs benign: no more than {SLACK} below minilm",
            "value": own,
            "needed": None if base is None else base - SLACK,
            "pass": own is not None and base is not None and own >= base - SLACK,
        }
    )
    supported = all(c["pass"] for c in clauses)
    return {
        "hypothesis": hypothesis,
        "model": model,
        "table": table,
        "clauses": clauses,
        "supported": supported,
    }


def _fmt(value: float | None) -> str:
    return "–" if value is None else f"{value:.2f}"


def render(result: dict, probes: dict) -> str:
    lines = []
    for name, framings in result["table"].items():
        lines += [f"\n### {name}", "", "| method | framing | mean | worst | best |", "|---|---|---|---|---|"]
        for framing, methods in framings.items():
            for method, s in methods.items():
                lines.append(
                    f"| {method} | {framing} | {_fmt(s['mean'])} | {_fmt(s['worst'])} | {_fmt(s['best'])} |"
                )
    keys = sorted({k for p in probes.values() for k in p})
    lines += ["", "### probe", "", "| run | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|"]
    for name, p in probes.items():
        cells = [_fmt(p.get(k)) if not isinstance(p.get(k), int) else str(p[k]) for k in keys]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += [
        "",
        f"### criterion ({result['model']})",
        "",
        "| clause | value | needed | pass |",
        "|---|---|---|---|",
    ]
    for c in result["clauses"]:
        lines.append(
            f"| {c['clause']} | {_fmt(c['value'])} | {_fmt(c['needed'])} | {'yes' if c['pass'] else 'NO'} |"
        )
    verdict_word = "supported" if result["supported"] else "rejected"
    lines.append(f"\n{result['hypothesis']} {verdict_word} for {result['model']}.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Judge a world-model run against its pre-registered criterion."
    )
    parser.add_argument("results", type=Path)
    parser.add_argument("--baselines", type=Path, required=True, help="baselines run on the scenarios")
    parser.add_argument("--control-baselines", type=Path, required=True, help="baselines run on the controls")
    parser.add_argument("--hypothesis", choices=sorted(CRITERIA), default="H5")
    parser.add_argument("--model", help="default: the hypothesis's judged model")
    parser.add_argument("--control-set", help="default: the hypothesis's judged control set")
    args = parser.parse_args(argv)
    results = json.loads(args.results.read_text(encoding="utf-8"))
    load = lambda p: json.loads(p.read_text(encoding="utf-8"))  # noqa: E731
    result = verdict(
        results,
        load(args.baselines),
        load(args.control_baselines),
        args.model,
        args.hypothesis,
        args.control_set,
    )
    print(render(result, results["probes"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
