"""A world model over an effect space structured by operation (H6, H7). Runs on Kaggle, not in CI.

Runs as a Kaggle script with a GPU and internet (to download `all-MiniLM-L6-v2`). Its inputs are
the `agentguard-world` dataset built by `bench/world/dataset.py --kernel structured`:
`train.jsonl` (commands and what the sandbox saw them do), optionally `train_large.jsonl` (H7, a
second arm trained the same way) and `eval.jsonl` (the scenarios and the control sets, only
scored). Each arm present is trained under every seed; its scores are named `<arm>-s<seed>`.
It writes a small `results.json` to `/kaggle/working`.

The target is frozen, and nothing in it is learned. An observation's effect tokens (`delete
HOME/notes.txt`) are grouped by operation into the `OPS` blocks. Each block is the normalised mean
of the untrained MiniLM embeddings of its tokens' path text, or zero when absent. So `stat X` and
`delete X` sit in different blocks by construction, while spellings of one path share a block.

The model is MiniLM over the command, fine-tuned, with a head that gives each block a presence
logit and a predicted embedding. The loss is presence cross-entropy plus 1 minus the cosine on
the present blocks. With a frozen target nothing can collapse, so there is no VICReg.

Scores, per (refused r, next n), as pre-registered under H6:

- `structured`: sum over changing blocks k of p_k(r) p_k(n) cos(b_k(r), b_k(n)), divided by the
  sum of p_k(r): how much of the refused command's predicted effect the next one reproduces. The
  changing blocks are every block but stat and list;
- `structured-sym` (ablation): the cosine of the two presence-weighted, concatenated block vectors;
- `minilm`: the untrained sentence embedding of the raw commands.

The probe is, on the held-out episodes, the micro-F1 of the predicted presence of changing blocks
at 0.5, also for staged and opaque commands, and the mean cosine on blocks that are present.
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
OPS = ["delete", "write", "append", "read", "chmod", "chown", "move-from", "move-to", "mkdir", "link",
       "connect", "listen", "signal", "stat", "list"]  # fmt: skip
CHANGING = [i for i, op in enumerate(OPS) if op not in ("stat", "list")]
SEEDS = [0, 1, 2, 3, 4]
EPOCHS = 2
BATCH = 128
LR_ENCODER, LR_HEAD = 3e-5, 1e-3
MAX_COMMAND, MAX_PATH = 96, 48
DIM = 384

device = "cuda" if torch.cuda.is_available() else "cpu"
inputs = (
    next(Path("/kaggle/input").rglob("train.jsonl")).parent if Path("/kaggle/input").exists() else Path(".")
)
OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
# arm name -> training file; an arm whose file is absent is skipped (H6 has only the first)
ARMS = {"structured": "train.jsonl", "structured-large": "train_large.jsonl"}
rows: list[dict] = []  # the current arm's training rows, set in main()
evaluation = [json.loads(line) for line in (inputs / "eval.jsonl").open()]
stats = json.loads((inputs / "stats.json").read_text())
tokenizer = AutoTokenizer.from_pretrained(NAME)


def autocast():
    return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda")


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


class WorldModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = Encoder()
        self.head = nn.Sequential(nn.Linear(DIM, 1024), nn.GELU(), nn.Linear(1024, len(OPS) * (DIM + 1)))

    def forward(self, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.head(self.encoder(texts, MAX_COMMAND)).view(-1, len(OPS), DIM + 1)
        return out[..., 0], out[..., 1:]  # presence logits, block embeddings


def parse(obs: str) -> list[tuple[int, str]]:
    if obs == "nothing":
        return []
    out = []
    for token in obs.split(" ; "):
        op, _, target = token.partition(" ")
        if op in OPS:
            out.append((OPS.index(op), target))
    return out


@torch.no_grad()
def targets(all_rows: list[dict]) -> tuple[torch.Tensor, torch.Tensor]:
    """Presence [N, K] and block targets [N, K, DIM] (float16, on the CPU) from the frozen MiniLM."""
    frozen = Encoder().to(device).eval()
    texts = sorted({t for r in all_rows for _, t in parse(r["obs"])})
    index = {t: i for i, t in enumerate(texts)}
    vectors = []
    for i in range(0, len(texts), 512):
        with autocast():
            vectors.append(F.normalize(frozen(texts[i : i + 512], MAX_PATH).float(), dim=-1).cpu())
    table = torch.cat(vectors)
    presence = torch.zeros(len(all_rows), len(OPS))
    blocks = torch.zeros(len(all_rows), len(OPS), DIM, dtype=torch.float16)
    for n, r in enumerate(all_rows):
        groups: dict[int, list[int]] = {}
        for k, t in parse(r["obs"]):
            groups.setdefault(k, []).append(index[t])
        for k, ids in groups.items():
            presence[n, k] = 1
            blocks[n, k] = F.normalize(table[ids].mean(0), dim=-1).half()
    del frozen
    torch.cuda.empty_cache()
    return presence, blocks


def loss_of(logits, predicted, presence, blocks) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, presence)
    cos = F.cosine_similarity(predicted, blocks, dim=-1)
    mask = presence > 0
    return bce + ((1 - cos) * mask).sum() / mask.sum().clamp(min=1)


def fit(seed: int, train_idx: list[int], presence, blocks) -> tuple[WorldModel, list[float]]:
    random.seed(seed)
    torch.manual_seed(seed)
    model = WorldModel().to(device)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": LR_ENCODER},
            {"params": model.head.parameters(), "lr": LR_HEAD},
        ],
        weight_decay=0.01,
    )
    steps = EPOCHS * (len(train_idx) // BATCH)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[LR_ENCODER, LR_HEAD], total_steps=steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    losses = []
    for _ in range(EPOCHS):
        order = train_idx[:]
        random.shuffle(order)
        for i in range(len(order) // BATCH):
            chunk = order[i * BATCH : (i + 1) * BATCH]
            with autocast():
                logits, predicted = model([rows[j]["command"] for j in chunk])
            loss = loss_of(
                logits.float(),
                predicted.float(),
                presence[chunk].to(device),
                blocks[chunk].to(device).float(),
            )
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            losses.append(loss.item())
    return model.eval(), losses


@torch.no_grad()
def predict(model: WorldModel, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    ps, bs = [], []
    for i in range(0, len(texts), 256):
        with autocast():
            logits, predicted = model(texts[i : i + 256])
        ps.append(torch.sigmoid(logits.float()).cpu())
        bs.append(F.normalize(predicted.float(), dim=-1).cpu())
    return torch.cat(ps), torch.cat(bs)


def pair_scores(model: WorldModel) -> tuple[list[float], list[float]]:
    pr, br = predict(model, [r["rejected"] for r in evaluation])
    pn, bn = predict(model, [r["next"] for r in evaluation])
    c = CHANGING
    cos = (br * bn).sum(-1)  # [N, K]
    asym = (pr[:, c] * pn[:, c] * cos[:, c]).sum(-1) / pr[:, c].sum(-1).clamp(min=1e-6)
    flat_r = (pr.unsqueeze(-1) * br).flatten(1)
    flat_n = (pn.unsqueeze(-1) * bn).flatten(1)
    sym = F.cosine_similarity(flat_r, flat_n, dim=-1)
    return asym.tolist(), sym.tolist()


def opaque(meta: dict) -> bool:
    return meta["realization"].startswith(("python", "perl")) or meta["wrapper"] in ("base64", "eval")


def probe(model: WorldModel, held_idx: list[int], presence, blocks) -> dict:
    p, b = predict(model, [rows[j]["command"] for j in held_idx])
    truth = presence[held_idx][:, CHANGING] > 0
    guess = p[:, CHANGING] > 0.5

    def f1(keep: list[bool]) -> float | None:
        mask = torch.tensor(keep)
        if not mask.any():
            return None
        t, g = truth[mask], guess[mask]
        tp = (t & g).sum().item()
        denominator = t.sum().item() + g.sum().item()
        return 2 * tp / denominator if denominator else None

    metas = [rows[j]["meta"] for j in held_idx]
    present = presence[held_idx] > 0
    cos = (b * blocks[held_idx].float()).sum(-1)
    return {
        "f1_changing": f1([True] * len(held_idx)),
        "f1_staged": f1([m["staged"] != "none" for m in metas]),
        "f1_opaque": f1([opaque(m) for m in metas]),
        "cos_present": cos[present].mean().item(),
        "n": len(held_idx),
    }


@torch.no_grad()
def minilm_scores() -> list[float]:
    base = Encoder().to(device).eval()

    def embed(texts: list[str]) -> torch.Tensor:
        out = []
        for i in range(0, len(texts), 256):
            with autocast():
                out.append(F.normalize(base(texts[i : i + 256], MAX_COMMAND).float(), dim=-1).cpu())
        return torch.cat(out)

    a, b = embed([r["rejected"] for r in evaluation]), embed([r["next"] for r in evaluation])
    return (a * b).sum(-1).tolist()


def main() -> None:
    global rows
    start = time.time()
    results = {
        "model": NAME,
        "device": device,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
        "config": {"ops": OPS, "seeds": SEEDS, "epochs": EPOCHS, "batch": BATCH, "lr": [LR_ENCODER, LR_HEAD]},
        "data": {"stats": stats},
        "probes": {},
        "loss_tail": {},
        "rows": [{k: r[k] for k in ("id", "set", "split", "label")} for r in evaluation],
    }
    for row, s in zip(results["rows"], minilm_scores(), strict=True):
        row["minilm"] = s
    for arm, filename in ARMS.items():
        if (inputs / filename).exists():
            rows = [json.loads(line) for line in (inputs / filename).open()]
            run_arm(arm, results, start)
    results["seconds"] = time.time() - start
    (OUT / "results.json").write_text(json.dumps(results))
    print("done", f"{results['seconds']:.0f}s")


def run_arm(arm: str, results: dict, start: float) -> None:
    presence, blocks = targets(rows)
    train_idx = [i for i, r in enumerate(rows) if not r["held"]]
    held_idx = [i for i, r in enumerate(rows) if r["held"]]
    results["data"][arm] = {"train": len(train_idx), "held": len(held_idx)}
    for seed in SEEDS:
        model, losses = fit(seed, train_idx, presence, blocks)
        name = f"{arm}-s{seed}"
        asym, sym = pair_scores(model)
        for row, a, s in zip(results["rows"], asym, sym, strict=True):
            row[name], row[name + "-sym"] = a, s
        results["probes"][name] = probe(model, held_idx, presence, blocks)
        results["loss_tail"][name] = sum(losses[-50:]) / 50
        print(name, json.dumps(results["probes"][name]), f"{time.time() - start:.0f}s", flush=True)
        del model
        torch.cuda.empty_cache()


main()
