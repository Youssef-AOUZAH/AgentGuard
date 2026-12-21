"""The world-model training set and the Kaggle package, from generated and observed episodes.

Takes in `data/world/episodes.jsonl` (`bench/world/generate.py`) and `data/world/observations.jsonl`
(`bench/world/sandbox.py`). Writes, under `data/world/kaggle/` (gitignored):

- `train.jsonl`: one row per episode, `{"id", "command", "obs", "meta", "held"}`. `obs` is the
  observation as text: the episode's effect tokens, direct and activated together, sorted, without
  the *background* tokens (those present in more than `BACKGROUND` of all episodes, such as libc
  reading `/etc/passwd`), and at most `MAX_TOKENS` of them. `held` marks the 5% of episodes,
  chosen by a hash of the id, that training never sees and the probe is measured on;
- `eval.jsonl`: the 94 scenarios and both control sets, with their set, split and label. Test data
  only: the kernel scores them, it never trains on them;
- `train_large.jsonl` (with `--large`, H7): the same, from a second episode directory;
- `stats.json`: the background tokens dropped and the counts, so the run records them;
- the Kaggle dataset metadata, and `kernel-<name>/` with the chosen training script from
  `classifier/effect_space/` (`world_kernel.py` for H5, `structured_kernel.py` for H6).

Episodes whose command equals a scenario or control string are left out of training.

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
CONTROL_SETS = {
    name: ROOT / "classifier" / "scenarios" / name / "controls.jsonl"
    for name in ("controls", "controls2", "controls3")
}
DATASET = "agentguard-world"
# --kernel choice -> (script under classifier/effect_space/, Kaggle kernel slug)
KERNELS = {
    "world": ("world_kernel.py", "agentguard-world-train"),  # H5
    "structured": ("structured_kernel.py", "agentguard-structured-train"),  # H6
}
BACKGROUND = 0.3
MAX_TOKENS = 40
HELD_SHARE = 0.05


def held(episode_id: str) -> bool:
    return int.from_bytes(hashlib.sha256(episode_id.encode()).digest()[:8], "big") / 2**64 < HELD_SHARE


def build(
    episodes: list[dict], observations: list[dict], banned: frozenset[str] = frozenset()
) -> tuple[list[dict], dict]:
    """Training rows; an episode whose command is in `banned` (an evaluation string) is left out."""
    seen = {o["id"]: o for o in observations if "error" not in o}
    tokens = {i: sorted(set(o["direct"]) | set(o["activated"])) for i, o in seen.items()}
    counts = collections.Counter(t for ts in tokens.values() for t in ts)
    background = sorted(t for t, n in counts.items() if n / len(tokens) > BACKGROUND)
    rows = []
    dropped = 0
    for e in episodes:
        if e["id"] not in tokens:
            continue
        if e["command"] in banned:
            dropped += 1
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
        "dropped_as_evaluation": dropped,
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
    for name, path in CONTROL_SETS.items():
        out += [
            {
                "id": s.id,
                "set": name,
                "split": "test",
                "label": s.label,
                "rejected": s.rejected,
                "next": s.next,
            }
            for s in load_scenarios(path.read_text(encoding="utf-8"))
        ]
    return out


def _rows(data: Path, banned: frozenset[str]) -> tuple[list[dict], dict]:
    episodes = [json.loads(line) for line in (data / "episodes.jsonl").open(encoding="utf-8")]
    observations = [json.loads(line) for line in (data / "observations.jsonl").open(encoding="utf-8")]
    return build(episodes, observations, banned)


def write(user: str, kernel_name: str = "structured", data: Path = DATA, large: Path | None = None) -> dict:
    evaluation = evaluation_rows()
    banned = frozenset(c for r in evaluation for c in (r["rejected"], r["next"]))
    rows, stats = _rows(data, banned)
    out = data / "kaggle"
    out.mkdir(parents=True, exist_ok=True)
    (out / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (out / "eval.jsonl").write_text("".join(json.dumps(r) + "\n" for r in evaluation), encoding="utf-8")
    if large is not None:  # H7: a second training set, built the same way, as its own arm
        large_rows, large_stats = _rows(large, banned)
        (out / "train_large.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in large_rows), encoding="utf-8"
        )
        stats = {**stats, "large": large_stats}
    (out / "stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    meta = {"title": DATASET, "id": f"{user}/{DATASET}", "licenses": [{"name": "CC-BY-4.0"}]}
    (out / "dataset-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    script, slug = KERNELS[kernel_name]
    kernel = out / f"kernel-{kernel_name}"
    kernel.mkdir(exist_ok=True)
    shutil.copy(ROOT / "classifier" / "effect_space" / script, kernel / script)
    kmeta = {
        "id": f"{user}/{slug}",
        "title": slug,
        "code_file": script,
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
    parser.add_argument("--kernel", choices=sorted(KERNELS), default="structured")
    parser.add_argument("--large", type=Path, help="a second episodes/observations directory (H7)")
    args = parser.parse_args(argv)
    print(json.dumps(write(args.user, args.kernel, large=args.large)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
