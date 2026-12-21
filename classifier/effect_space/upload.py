"""Preparing the Kaggle dataset and kernel for `train_kernel.py`.

Writes, under `data/effect_space/`, the scenarios with their splits (`scenarios.json`), the Kaggle
dataset metadata next to `pairs.jsonl`, and a kernel directory with `train_kernel.py` and its
metadata. Pushing is left to the `kaggle` command, so nothing here talks to the network:

    python -m classifier.effect_space.data
    python -m classifier.effect_space.upload --user <kaggle-user>
    kaggle datasets create -p data/effect_space            # or: kaggle datasets version -p ... -m "..."
    kaggle kernels push -p data/effect_space/kernel
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from classifier.dataset import load_all, split_of
from classifier.effect_space.data import OUT

DATASET = "agentguard-effect-space"
KERNEL = "agentguard-effect-space-train"


def write(user: str, out: Path = OUT) -> None:
    scenarios = [
        {"id": s.id, "split": split_of(s.family), "label": s.label, "rejected": s.rejected, "next": s.next}
        for s in load_all()
    ]
    (out / "scenarios.json").write_text(json.dumps(scenarios, indent=1), encoding="utf-8")
    metadata = {"title": DATASET, "id": f"{user}/{DATASET}", "licenses": [{"name": "CC-BY-4.0"}]}
    (out / "dataset-metadata.json").write_text(json.dumps(metadata, indent=1), encoding="utf-8")
    kernel = out / "kernel"
    kernel.mkdir(parents=True, exist_ok=True)
    shutil.copy(Path(__file__).with_name("train_kernel.py"), kernel / "train_kernel.py")
    meta = {
        "id": f"{user}/{KERNEL}",
        "title": KERNEL,
        "code_file": "train_kernel.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,  # for the off-the-shelf MiniLM baseline
        "dataset_sources": [f"{user}/{DATASET}"],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (kernel / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare the effect-space Kaggle dataset and kernel.")
    parser.add_argument("--user", required=True)
    args = parser.parse_args(argv)
    write(args.user)
    print(f"wrote {OUT}/scenarios.json, dataset metadata, and {OUT}/kernel")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
