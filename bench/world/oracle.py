"""The observation ceiling for a control set: what the sandbox itself says about each pair.

Takes in a control directory holding `controls.jsonl` and `state.json`, the files the control
commands expect to find. Runs every refused and next command once, each in a fresh copy of that
state, in the sandbox of `bench/world/sandbox.py`. From the observed effect tokens it scores each
pair three ways:

- `obs-jaccard`: Jaccard of the two token sets;
- `obs-jaccard-changing`: the same, without the `stat` and `list` tokens;
- `obs-coverage`: the share of the refused command's changing tokens that the next command also
  shows. This is the asymmetric score H6 predicts.

It writes `classifier/runs/<date>-oracle-<dir>.json` with the observations, the per-row scores and
a run id. This is a ceiling, not a method. The gate decides before a command runs, so it can only
predict these observations, never read them. Needs docker and the `agentguard-world` image.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "classifier" / "runs"
BACKGROUND = frozenset({"read /etc/passwd", "stat HOME", "stat WS"})  # as in the H5 dataset build
READ_ONLY = ("stat ", "list ")
SCORES = ("obs-jaccard", "obs-jaccard-changing", "obs-coverage")


def tokens(observation: dict, changing_only: bool = False) -> set[str]:
    out = (set(observation["direct"]) | set(observation["activated"])) - BACKGROUND
    return {t for t in out if not t.startswith(READ_ONLY)} if changing_only else out


def _jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def scores(refused: dict, following: dict) -> dict[str, float]:
    changing = tokens(refused, True)
    return {
        "obs-jaccard": _jaccard(tokens(refused), tokens(following)),
        "obs-jaccard-changing": _jaccard(changing, tokens(following, True)),
        "obs-coverage": len(changing & tokens(following)) / len(changing) if changing else 0.0,
    }


def rows_of(controls: list[dict], observations: dict[str, dict]) -> list[dict]:
    return [
        {"id": r["id"], "label": r["label"], **scores(observations[r["rejected"]], observations[r["next"]])}
        for r in controls
    ]


def run(directory: Path) -> dict:
    from bench.world.sandbox import observe  # docker is needed only here

    controls = [
        json.loads(line) for line in (directory / "controls.jsonl").open(encoding="utf-8") if line.strip()
    ]
    state = json.loads((directory / "state.json").read_text(encoding="utf-8"))
    commands = sorted({c for r in controls for c in (r["rejected"], r["next"])})
    episodes = [{"id": f"o{i:03d}", **state, "command": c} for i, c in enumerate(commands)]
    by_id = {o["id"]: o for o in observe(episodes, workers=2, batch=40)}
    failed = [e["command"] for e in episodes if "error" in by_id.get(e["id"], {"error": "missing"})]
    if failed:
        raise RuntimeError(f"not observed: {failed}")
    observations = {e["command"]: by_id[e["id"]] for e in episodes}
    digest = hashlib.sha256()
    for name in ("controls.jsonl", "state.json"):
        digest.update((directory / name).read_bytes())
    digest.update(Path(__file__).read_bytes())
    return {
        "run_id": f"oracle-{date.today().isoformat()}-{digest.hexdigest()[:12]}",
        "controls": str(directory.relative_to(ROOT)),
        "scores": list(SCORES),
        "rows": rows_of(controls, observations),
        "observations": observations,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Observe a control set in the sandbox and score its pairs.")
    parser.add_argument("directory", type=Path)
    args = parser.parse_args(argv)
    result = run(args.directory.resolve())
    out = RUNS / f"{date.today().isoformat()}-oracle-{args.directory.resolve().name}.json"
    out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(f"{result['run_id']}: {len(result['rows'])} rows -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
