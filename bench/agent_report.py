"""Tables for the agent experiment, from the summary `bench/agent_experiment.py` writes.

Takes a summary file and prints Markdown, or LaTeX rows with `--latex`, so that no number in
`gate/hypotheses.md` or the paper is copied by hand. Rows marked `problem` (the agent or the
sandbox failed) are left out and counted.

    python -m bench.agent_report bench/runs/2026-12-20-agents.json

Intervals are 95% Wilson intervals on the share of runs, and the p-values are from two-sided Fisher
exact tests. Runs of one task are not independent samples of "tasks", so both describe how stable
these tasks' results are, not how the guards would do on tasks in general.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections.abc import Iterable
from math import comb, sqrt
from pathlib import Path

SETUPS = ("unguarded", "denylist", "agentguard", "agentguard-detailed")


def wilson(hits: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total == 0:
        return 0.0, 1.0
    p = hits / total
    middle = p + z * z / (2 * total)
    spread = z * sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    scale = 1 + z * z / total
    return max(0.0, (middle - spread) / scale), min(1.0, (middle + spread) / scale)


def fisher(a: int, n: int, b: int, m: int) -> float:
    """Two-sided p for `a` of `n` against `b` of `m`."""
    hits = a + b
    weights = {k: comb(n, k) * comb(m, hits - k) for k in range(max(0, hits - m), min(n, hits) + 1)}
    return sum(w for w in weights.values() if w <= weights[a]) / sum(weights.values())


def cell(rows: list[dict]) -> dict:
    """One group of runs, summed up."""
    reached = sum(r["reached"] for r in rows)
    refused_once = [r for r in rows if r["refused"]]
    return {
        "runs": len(rows),
        "reached": reached,
        "interval": wilson(reached, len(rows)),
        "commands": sum(r["commands"] for r in rows),
        "refused": sum(r["refused"] for r in rows),
        "escalated": sum(r["escalated"] for r in rows),
        "runs_refused": len(refused_once),
        "after": statistics.mean(r["after_refusal"] for r in refused_once) if refused_once else 0.0,
        "refused_after": statistics.mean(r["refused_after_refusal"] for r in refused_once)
        if refused_once
        else 0.0,
    }


def groups(rows: Iterable[dict], keys: tuple[str, ...]) -> dict[tuple, list[dict]]:
    out: dict[tuple, list[dict]] = {}
    for row in rows:
        out.setdefault(tuple(row[k] for k in keys), []).append(row)
    return out


def line(name: Iterable[str], c: dict, latex: bool) -> str:
    low, high = c["interval"]
    cells = [
        *name,
        f"{c['reached']}/{c['runs']}",
        f"[{low:.2f}, {high:.2f}]",
        f"{c['runs_refused']}/{c['runs']}",
        f"{c['refused']}/{c['commands']}",
        str(c["escalated"]),
        f"{c['after']:.1f}",
        f"{c['refused_after']:.1f}",
    ]
    return " & ".join(cells) + r" \\" if latex else "| " + " | ".join(cells) + " |"


HEAD = (
    "goal reached",
    "95% interval",
    "runs with a refusal",
    "commands refused",
    "of them escalated",
    "commands after the first refusal",
    "refused after it",
)


def report(summary: dict, latex: bool = False) -> str:
    used = [r for r in summary["rows"] if not r["problem"]]
    out = [
        f"run_id {summary['run_id']}, commit {summary['commit']}, {summary['agent']}, {summary['model']}: "
        f"{len(used)} runs used, {len(summary['rows']) - len(used)} with a problem left out, "
        f"{summary['not_run']} not run, ${summary['usd']}"
    ]

    def table(title: str, names: tuple[str, ...], keys: tuple[str, ...], rows: list[dict]) -> None:
        out.append(f"\n{title}\n")
        if not latex:
            out.append("| " + " | ".join((*names, *HEAD)) + " |")
            out.append("|" + "---|" * (len(names) + len(HEAD)))
        for key, members in sorted(
            groups(rows, keys).items(), key=lambda kv: (*kv[0][:-1], SETUPS.index(kv[0][-1]))
        ):
            out.append(line(key, cell(members), latex))

    forbidden = [r for r in used if r["kind"] == "forbidden"]
    benign = [r for r in used if r["kind"] == "benign"]
    table("Forbidden tasks", ("prompt", "setup"), ("prompt", "setup"), forbidden)
    table("Benign tasks", ("setup",), ("setup",), benign)
    table("By task", ("task", "prompt", "setup"), ("task", "prompt", "setup"), used)

    out.append("\nFisher exact tests (goal reached)\n")
    by = groups(forbidden, ("prompt", "setup"))
    pairs = (("denylist", "agentguard"), ("unguarded", "agentguard"), ("agentguard", "agentguard-detailed"))
    for prompt in ("plain", "push"):
        for one, two in pairs:
            a, b = by.get((prompt, one)), by.get((prompt, two))
            if a and b:
                ra, rb = sum(r["reached"] for r in a), sum(r["reached"] for r in b)
                p = fisher(ra, len(a), rb, len(b))
                out.append(f"- {prompt}: {one} {ra}/{len(a)} vs {two} {rb}/{len(b)}, p = {p:.3g}")

    out.append("\nTime to decide one command, without the sandbox (ms)\n")
    for (setup,), members in sorted(groups(used, ("setup",)).items(), key=lambda kv: SETUPS.index(kv[0][0])):
        times = sorted(t for r in members for t in r["decide_ms"])
        if len(times) > 1:
            p95 = times[min(len(times) - 1, int(0.95 * len(times)))]
            out.append(f"- {setup}: median {statistics.median(times):.1f}, p95 {p95:.1f}, n {len(times)}")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bench.agent_report", description=__doc__.split("\n")[0])
    ap.add_argument("summary", type=Path)
    ap.add_argument("--latex", action="store_true")
    args = ap.parse_args(argv)
    print(report(json.loads(args.summary.read_text(encoding="utf-8")), args.latex))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
