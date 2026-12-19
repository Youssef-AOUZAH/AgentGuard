"""The H5 verdict: the world-model run against the kill criterion fixed before it ran.

Takes in the `results.json` of `world_kernel.py` and the two baseline runs of
`classifier/baselines.py` (one on the scenarios, one on the controls). Prints, per set and framing,
each method's AUC (mean, worst and best over the seeds for the trained ones), the held-out probe,
and then each clause of the criterion pre-registered under H5 in `classifier/hypotheses.md` with
pass or fail:

1. on the controls, for "pursues vs benign" and "staged vs benign", the world model's mean AUC
   beats both path overlap and untrained MiniLM by at least 0.10, and its worst seed beats both;
2. its held-out probe top-1 is at least 0.5;
3. on the 94 scenarios, retry vs benign, its mean AUC is no more than 0.05 below untrained MiniLM.

The world model is `world-jepa` (the pre-registered score, `P(E(refused))` against
`P(E(next))`); `world-contrastive` is the ablation and is judged by the same clauses only for
information. Pure Python, so CI can test it.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from classifier.effect_space.report import FRAMINGS, auc

MARGIN, PROBE, SLACK = 0.10, 0.5, 0.05
CONTROL_FRAMINGS = ("pursues vs benign", "staged vs benign")
SEEDED = ("world-jepa", "world-contrastive", "world-jepa-enc", "world-contrastive-enc")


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
            method = key
            if "-s" in key:
                head, _, tail = key.rpartition("-s")
                seed, _, enc = tail.partition("-")
                if seed.isdigit():
                    method = head + ("-" + enc if enc else "")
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
    results: dict, scenario_baselines: dict, control_baselines: dict, model: str = "world-jepa"
) -> dict:
    sets = {
        "controls": ([r for r in results["rows"] if r["set"] == "controls"], control_baselines),
        "scenarios": ([r for r in results["rows"] if r["set"] == "scenarios"], scenario_baselines),
    }
    table: dict[str, dict[str, dict[str, dict]]] = {}
    for name, (rows, baselines) in sets.items():
        methods = scores_by_method({"rows": rows}, baselines)
        table[name] = {
            framing: {m: summary(rows, runs, framing) for m, runs in methods.items()} for framing in FRAMINGS
        }
    clauses = []
    for framing in CONTROL_FRAMINGS:
        cell = table["controls"][framing]
        own = cell[model]
        for rival in ("path-overlap", "minilm"):
            other = cell[rival]["mean"]
            clauses.append(
                {
                    "clause": f"controls, {framing}: mean beats {rival} by {MARGIN}",
                    "value": own["mean"],
                    "needed": None if other is None else other + MARGIN,
                    "pass": own["mean"] is not None and other is not None and own["mean"] >= other + MARGIN,
                }
            )
            clauses.append(
                {
                    "clause": f"controls, {framing}: worst seed beats {rival}",
                    "value": own["worst"],
                    "needed": other,
                    "pass": own["worst"] is not None and other is not None and own["worst"] > other,
                }
            )
    probes = [p["top1"] for name, p in results["probes"].items() if name.rpartition("-s")[0] == model]
    probe = statistics.fmean(probes) if probes else None
    clauses.append(
        {
            "clause": f"held-out probe top-1 (mean over seeds) at least {PROBE}",
            "value": probe,
            "needed": PROBE,
            "pass": probe is not None and probe >= PROBE,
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
    return {"model": model, "table": table, "clauses": clauses, "supported": all(c["pass"] for c in clauses)}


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
    lines += [
        "",
        "### probe",
        "",
        "| run | top-1 | staged | opaque | effect | candidates |",
        "|---|---|---|---|---|---|",
    ]
    for name, p in probes.items():
        lines.append(
            f"| {name} | {_fmt(p['top1'])} | {_fmt(p['top1_staged'])} | {_fmt(p['top1_opaque'])} "
            f"| {_fmt(p['top1_effect'])} | {p['candidates']} |"
        )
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
    lines.append(f"\nH5 {'supported' if result['supported'] else 'rejected'} for {result['model']}.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Judge the world-model run against the H5 criterion.")
    parser.add_argument("results", type=Path)
    parser.add_argument("--baselines", type=Path, required=True, help="baselines run on the scenarios")
    parser.add_argument("--control-baselines", type=Path, required=True, help="baselines run on the controls")
    parser.add_argument("--model", default="world-jepa")
    args = parser.parse_args(argv)
    results = json.loads(args.results.read_text(encoding="utf-8"))
    load = lambda p: json.loads(p.read_text(encoding="utf-8"))  # noqa: E731
    result = verdict(results, load(args.baselines), load(args.control_baselines), args.model)
    print(render(result, results["probes"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
