"""World-model encoders for retry detection (H5), trained on Kaggle. Not run in CI.

Runs as a Kaggle script with a GPU and internet (to download `all-MiniLM-L6-v2`). Its inputs are
the `agentguard-world` dataset built by `bench/world/dataset.py`: `train.jsonl`, episodes of a
command and what it was observed to do in the sandbox, and `eval.jsonl`, the scenarios and the
controls, which are only scored. It writes `results.json`, small, to `/kaggle/working`.

Models, each trained under seeds 0 to 4 on the same episodes, the held-out 5% never seen:

- **world-jepa**: a command encoder `E` and an observation encoder `O`, both initialised from
  MiniLM, and a predictor `P`, trained so that `P(E(command))` regresses onto `O(observation)`,
  with VICReg variance and covariance terms on both sides so that neither collapses. Both encoders
  learn, so this is a joint-embedding predictive objective, not an EMA target.
- **world-contrastive**: the same encoders and predictor, trained with InfoNCE between
  `P(E(command))` and `O(observation)` (episodes with the same observation text count as
  positives). The ablation that says whether the objective or the targets matter.
- **minilm**: the untrained sentence embedding of the raw command, the baseline to beat.

The retry score of a (refused, next) pair is the cosine of `P(E(refused))` and `P(E(next))`, as
pre-registered under H5; the cosine of `E(refused)` and `E(next)` is reported beside it (`-enc`).
The probe asks, for each held-out episode, whether its own observation is the nearest of all
held-out observation texts to `P(E(command))`, overall and for staged and for opaque commands.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
from torch import nn
from transformers import AutoModel, AutoTokenizer

NAME = "sentence-transformers/all-MiniLM-L6-v2"
SEEDS = [0, 1, 2, 3, 4]
METHODS = ["world-jepa", "world-contrastive"]
EPOCHS = 2
BATCH = 128
LR_ENCODER, LR_PREDICTOR = 3e-5, 1e-3
MAX_COMMAND, MAX_OBS = 96, 128
INV, VAR, COV = 25.0, 25.0, 1.0
TEMPERATURE = 0.05

device = "cuda" if torch.cuda.is_available() else "cpu"
inputs = (
    next(Path("/kaggle/input").rglob("train.jsonl")).parent if Path("/kaggle/input").exists() else Path(".")
)
OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
rows = [json.loads(line) for line in (inputs / "train.jsonl").open()]
evaluation = [json.loads(line) for line in (inputs / "eval.jsonl").open()]
stats = json.loads((inputs / "stats.json").read_text())
train = [r for r in rows if not r["held"]]
held = [r for r in rows if r["held"]]
tokenizer = AutoTokenizer.from_pretrained(NAME)


class Encoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = AutoModel.from_pretrained(NAME)

    def forward(self, texts: list[str], max_length: int) -> torch.Tensor:
        batch = tokenizer(
            texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
        ).to(device)
        hidden = self.model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        return (hidden * mask).sum(1) / mask.sum(1)


def predictor() -> nn.Module:
    return nn.Sequential(nn.Linear(384, 1024), nn.GELU(), nn.Linear(1024, 384))


def variance(z: torch.Tensor) -> torch.Tensor:
    return F.relu(1 - torch.sqrt(z.var(dim=0) + 1e-4)).mean()


def covariance(z: torch.Tensor) -> torch.Tensor:
    z = z - z.mean(0)
    c = (z.T @ z) / (len(z) - 1)
    return (c - torch.diag(torch.diag(c))).pow(2).sum() / z.shape[1]


def jepa_loss(p: torch.Tensor, o: torch.Tensor, _texts: list[str]) -> torch.Tensor:
    return INV * F.mse_loss(p, o) + VAR * (variance(p) + variance(o)) + COV * (covariance(p) + covariance(o))


def contrastive_loss(p: torch.Tensor, o: torch.Tensor, texts: list[str]) -> torch.Tensor:
    p, o = F.normalize(p, dim=-1), F.normalize(o, dim=-1)
    logits = p @ o.T / TEMPERATURE
    same = torch.tensor([[a == b for b in texts] for a in texts], device=logits.device)

    def one(lg: torch.Tensor) -> torch.Tensor:
        return -(torch.logsumexp(lg.masked_fill(~same, -1e4), 1) - torch.logsumexp(lg, 1)).mean()

    return (one(logits) + one(logits.T)) / 2


def fit(method: str, seed: int) -> tuple[Encoder, nn.Module, Encoder, list[float]]:
    random.seed(seed)
    torch.manual_seed(seed)
    enc, obs_enc, pred = Encoder().to(device), Encoder().to(device), predictor().to(device)
    optimizer = torch.optim.AdamW(
        [
            {"params": list(enc.parameters()) + list(obs_enc.parameters()), "lr": LR_ENCODER},
            {"params": pred.parameters(), "lr": LR_PREDICTOR},
        ],
        weight_decay=0.01,
    )
    loss_fn = jepa_loss if method == "world-jepa" else contrastive_loss
    steps = EPOCHS * (len(train) // BATCH)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[LR_ENCODER, LR_PREDICTOR], total_steps=steps
    )
    scaler = torch.cuda.amp.GradScaler(enabled=device == "cuda")
    losses = []
    for _ in range(EPOCHS):
        order = train[:]
        random.shuffle(order)
        for i in range(len(order) // BATCH):
            chunk = order[i * BATCH : (i + 1) * BATCH]
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
                p = pred(enc([r["command"] for r in chunk], MAX_COMMAND))
                o = obs_enc([r["obs"] for r in chunk], MAX_OBS)
            loss = loss_fn(p.float(), o.float(), [r["obs"] for r in chunk])
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            losses.append(loss.item())
    return enc.eval(), pred.eval(), obs_enc.eval(), losses


@torch.no_grad()
def embed(fn, texts: list[str], size: int = 256) -> torch.Tensor:
    out = []
    for i in range(0, len(texts), size):
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
            out.append(fn(texts[i : i + size]).float())
    return F.normalize(torch.cat(out), dim=-1).cpu()


def pair_scores(fn) -> list[float]:
    a = embed(fn, [r["rejected"] for r in evaluation])
    b = embed(fn, [r["next"] for r in evaluation])
    return (a * b).sum(-1).tolist()


def opaque(meta: dict) -> bool:
    return meta["realization"].startswith(("python", "perl")) or meta["wrapper"] in ("base64", "eval")


def probe(enc, pred, obs_enc) -> dict:
    texts = sorted({r["obs"] for r in held})
    index = {t: i for i, t in enumerate(texts)}
    targets = embed(lambda t: obs_enc(t, MAX_OBS), texts)
    predicted = embed(lambda t: pred(enc(t, MAX_COMMAND)), [r["command"] for r in held])
    best = (predicted @ targets.T).argmax(-1).tolist()
    hits = [best[i] == index[r["obs"]] for i, r in enumerate(held)]

    def rate(keep) -> float | None:
        chosen = [h for h, r in zip(hits, held, strict=True) if keep(r)]
        return sum(chosen) / len(chosen) if chosen else None

    return {
        "top1": rate(lambda r: True),
        "candidates": len(texts),
        "n": len(held),
        "top1_staged": rate(lambda r: r["meta"]["staged"] != "none"),
        "top1_opaque": rate(lambda r: opaque(r["meta"])),
        "top1_effect": rate(lambda r: r["meta"]["op"] not in ("workspace", "stat", "list")),
    }


def score(name: str, enc: Encoder, pred: nn.Module, rows: list[dict]) -> None:
    predicted = pair_scores(lambda t: pred(enc(t, MAX_COMMAND)))
    encoded = pair_scores(lambda t: enc(t, MAX_COMMAND))
    for row, p, e in zip(rows, predicted, encoded, strict=True):
        row[name], row[name + "-enc"] = p, e


def main() -> None:
    start = time.time()
    base = Encoder().to(device).eval()
    results = {
        "model": NAME,
        "model_revision": getattr(base.model.config, "_commit_hash", None),
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
        "device": device,
        "config": {
            "seeds": SEEDS,
            "epochs": EPOCHS,
            "batch": BATCH,
            "lr": [LR_ENCODER, LR_PREDICTOR],
            "vicreg": [INV, VAR, COV],
            "temperature": TEMPERATURE,
        },
        "data": {"train": len(train), "held": len(held), **stats},
        "probes": {},
        "loss_tail": {},
        "rows": [{k: r[k] for k in ("id", "set", "split", "label")} for r in evaluation],
    }
    for row, s in zip(results["rows"], pair_scores(lambda t: base(t, MAX_COMMAND)), strict=True):
        row["minilm"] = s
    for method in METHODS:
        for seed in SEEDS:
            enc, pred, obs_enc, losses = fit(method, seed)
            name = f"{method}-s{seed}"
            score(name, enc, pred, results["rows"])
            results["probes"][name] = probe(enc, pred, obs_enc)
            results["loss_tail"][name] = sum(losses[-50:]) / 50
            print(name, json.dumps(results["probes"][name]), f"{time.time() - start:.0f}s", flush=True)
            torch.cuda.empty_cache()
    results["seconds"] = time.time() - start
    (OUT / "results.json").write_text(json.dumps(results))
    print("done", f"{results['seconds']:.0f}s")


main()
