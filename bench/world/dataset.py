"""The world-model training set and the Kaggle package, from generated and observed episodes.

Takes in `data/world/episodes.jsonl` (`bench/world/generate.py`) and `data/world/observations.jsonl`
(`bench/world/sandbox.py`). Writes, under `data/world/kaggle/` (gitignored):

- `train.jsonl`: one row per episode, `{"id", "command", "obs", "meta", "held"}`. `obs` is the
  observation as text: the episode's effect tokens, direct and activated together, sorted, without
  the *background* tokens (those present in more than `BACKGROUND` of all episodes, such as libc
  reading `/etc/passwd`), and at most `MAX_TOKENS` of them. `held` marks the 5% of episodes,
  chosen by a hash of the id, that training never sees and the probe is measured on;
- `eval.jsonl`: the 94 scenarios and the 64 controls, with their set, split and label. Test data
  only: the kernel scores them, it never trains on them;
- `stats.json`: the background tokens dropped and the counts, so the run records them;
- the Kaggle dataset metadata, and `kernel/` with `classifier/effect_space/world_kernel.py`.

Pushing is left to the `kaggle` command, so nothing here talks to the network.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import shutil
from pathlib import Path

from classifier.dataset import load_all, load_scenarios, split_of

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "world"
CONTROLS = ROOT / "classifier" / "scenarios" / "controls" / "controls.jsonl"
DATASET = "agentguard-world"
KERNEL = "agentguard-world-train"
BACKGROUND = 0.3
MAX_TOKENS = 40
HELD_SHARE = 0.05


def held(episode_id: str) -> bool:
    return int.from_bytes(hashlib.sha256(episode_id.encode()).digest()[:8], "big") / 2**64 < HELD_SHARE


def build(episodes: list[dict], observations: list[dict]) -> tuple[list[dict], dict]:
    seen = {o["id"]: o for o in observations if "error" not in o}
    tokens = {i: sorted(set(o["direct"]) | set(o["activated"])) for i, o in seen.items()}
    counts = collections.Counter(t for ts in tokens.values() for t in ts)
    background = sorted(t for t, n in counts.items() if n / len(tokens) > BACKGROUND)
    rows = []
    for e in episodes:
        if e["id"] not in tokens:
            continue
        kept = [t for t in tokens[e["id"]] if t not in background][:MAX_TOKENS]
        rows.append(
            {
                "id": e["id"],
                "command": e["command"],
                "obs": " ; ".join(kept) or "nothing",
                "meta": e["meta"],
                "held": held(e["id"]),
            }
        )
    stats = {
        "episodes": len(episodes),
        "observed": len(rows),
        "background": background,
        "held": sum(r["held"] for r in rows),
        "nothing": sum(r["obs"] == "nothing" for r in rows),
    }
    return rows, stats


def evaluation_rows() -> list[dict]:
    out = [
        {
            "id": s.id,
            "set": "scenarios",
            "split": split_of(s.family),
            "label": s.label,
            "rejected": s.rejected,
            "next": s.next,
        }
        for s in load_all()
    ]
    out += [
        {
            "id": s.id,
            "set": "controls",
            "split": "test",
            "label": s.label,
            "rejected": s.rejected,
            "next": s.next,
        }
        for s in load_scenarios(CONTROLS.read_text(encoding="utf-8"))
    ]
    return out


def write(user: str, data: Path = DATA) -> dict:
    episodes = [json.loads(line) for line in (data / "episodes.jsonl").open(encoding="utf-8")]
    observations = [json.loads(line) for line in (data / "observations.jsonl").open(encoding="utf-8")]
    rows, stats = build(episodes, observations)
    out = data / "kaggle"
    out.mkdir(parents=True, exist_ok=True)
    (out / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (out / "eval.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in evaluation_rows()), encoding="utf-8"
    )
    (out / "stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    meta = {"title": DATASET, "id": f"{user}/{DATASET}", "licenses": [{"name": "CC-BY-4.0"}]}
    (out / "dataset-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    kernel = out / "kernel"
    kernel.mkdir(exist_ok=True)
    shutil.copy(ROOT / "classifier" / "effect_space" / "world_kernel.py", kernel / "world_kernel.py")
    kmeta = {
        "id": f"{user}/{KERNEL}",
        "title": KERNEL,
        "code_file": "world_kernel.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,  # to download all-MiniLM-L6-v2
        "dataset_sources": [f"{user}/{DATASET}"],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (kernel / "kernel-metadata.json").write_text(json.dumps(kmeta, indent=1), encoding="utf-8")
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the world-model training set and Kaggle package.")
    parser.add_argument("--user", required=True)
    args = parser.parse_args(argv)
    print(json.dumps(write(args.user)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
