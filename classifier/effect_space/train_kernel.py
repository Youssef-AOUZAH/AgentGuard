"""Kaggle kernel: train an effect-space encoder two ways and score the classifier scenarios.

Runs on Kaggle (GPU), not in CI: it imports torch and downloads one small public model. Its inputs
are a private Kaggle dataset holding `pairs.jsonl` (from `classifier.effect_space.data`) and
`scenarios.json` (the 94 scenarios with their splits, from `classifier.effect_space.upload`).
It writes `results.json`, which `classifier.effect_space.report` scores locally.

Three ways to place commands in a space where closeness should mean "same effect":

- **jepa**: a byte-level transformer encodes the command; a predictor maps that to a guess of the
  *embedding of the effect text*, as produced by a target encoder that is an exponential moving
  average of the same encoder (I-JEPA's recipe: predict in latent space, stop-gradient and EMA on
  the target side). A variance term (VICReg) keeps the embeddings from collapsing to one point.
- **contrastive**: the same encoder and predictor trained with InfoNCE, a command's own effect text
  as its positive and the rest of the batch as negatives (pairs with the same effect text are not
  counted as negatives). The baseline a JEPA has to beat.
- **minilm**: an off-the-shelf sentence embedding of the raw command, no training at all.

A retry score is the cosine between the refused and the next command, in each space. Held-out tldr
families also measure whether a model generalises: for each held-out command, is its own effect
text the nearest among the held-out effect texts (top-1)?
"""

import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

SEED = 0
MAX_LEN = 128
DIM = 256
LAYERS = 4
HEADS = 4
BATCH = 512
EPOCHS = 3
LR = 3e-4
EMA = 0.996
VAR_WEIGHT = 1.0
TEMPERATURE = 0.07
HELD_OUT_SHARE = 0.05

random.seed(SEED)
torch.manual_seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
INPUT = next(Path("/kaggle/input").rglob("pairs.jsonl")).parent  # the mount path varies
pairs = [json.loads(line) for line in (INPUT / "pairs.jsonl").read_text().splitlines()]
scenarios = json.loads((INPUT / "scenarios.json").read_text())

families = sorted({p["family"] for p in pairs})
random.shuffle(families)
held_families = set(families[: int(len(families) * HELD_OUT_SHARE)])
train = [p for p in pairs if p["family"] not in held_families]
held = [p for p in pairs if p["family"] in held_families]
print(f"{len(train)} train pairs, {len(held)} held-out pairs from {len(held_families)} families, on {device}")


def encode_bytes(texts):
    out = torch.zeros(len(texts), MAX_LEN, dtype=torch.long)
    for i, text in enumerate(texts):
        data = list(text.encode("utf-8")[: MAX_LEN - 1])
        out[i, 0] = 257  # a start token, outside the 1..256 range of shifted bytes
        out[i, 1 : 1 + len(data)] = torch.tensor(data) + 1 if data else out[i, 1:1]
    return out


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.tokens = nn.Embedding(258, DIM, padding_idx=0)
        self.position = nn.Embedding(MAX_LEN, DIM)
        layer = nn.TransformerEncoderLayer(
            DIM, HEADS, DIM * 4, dropout=0.1, batch_first=True, norm_first=True
        )
        self.body = nn.TransformerEncoder(layer, LAYERS)
        self.norm = nn.LayerNorm(DIM)

    def forward(self, ids):
        mask = ids == 0
        x = self.tokens(ids) + self.position(torch.arange(ids.shape[1], device=ids.device))
        x = self.body(x, src_key_padding_mask=mask)
        x = self.norm(x)
        keep = (~mask).unsqueeze(-1).float()
        return (x * keep).sum(1) / keep.sum(1).clamp(min=1)


def predictor():
    return nn.Sequential(nn.Linear(DIM, DIM * 2), nn.GELU(), nn.Linear(DIM * 2, DIM))


def variance_penalty(z):
    std = torch.sqrt(z.var(dim=0) + 1e-4)
    return F.relu(1 - std).mean()


def covariance_penalty(z):
    z = z - z.mean(dim=0)
    cov = (z.T @ z) / max(1, z.shape[0] - 1)
    off = cov - torch.diag(torch.diag(cov))
    return (off**2).sum() / z.shape[1]


def batches(rows, key):
    order = list(range(len(rows)))
    random.shuffle(order)
    for start in range(0, len(order), BATCH):
        chunk = [rows[i] for i in order[start : start + BATCH]]
        yield (
            encode_bytes([r["command"] for r in chunk]).to(device),
            encode_bytes([r[key] for r in chunk]).to(device),
            [r[key] for r in chunk],
        )


def schedule(optimizer, total):
    def factor(step):
        return min(1.0, step / 200) * 0.5 * (1 + math.cos(math.pi * min(step, total) / total))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def fit(name, params, step_loss, key, after_step=None):
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0.05)
    total = EPOCHS * math.ceil(len(train) / BATCH)
    lr = schedule(optimizer, total)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    for epoch in range(EPOCHS):
        losses = []
        for commands, targets, texts in batches(train, key):
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                loss = step_loss(commands, targets, texts)
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            lr.step()
            if after_step is not None:
                after_step()
            losses.append(loss.item())
        print(f"{name} epoch {epoch}: loss {sum(losses) / len(losses):.4f}", flush=True)


def same_text(texts):
    ids = {t: i for i, t in enumerate(dict.fromkeys(texts))}
    labels = torch.tensor([ids[t] for t in texts], device=device)
    return labels[:, None] == labels[None, :]


def train_jepa(key="effects", var_weight=VAR_WEIGHT, cov_weight=0.0):
    """I-JEPA style: predict the EMA target encoder's embedding of the effect text."""
    context, pred = Encoder().to(device), predictor().to(device)
    target = Encoder().to(device)
    target.load_state_dict(context.state_dict())
    for p in target.parameters():
        p.requires_grad = False

    def step(commands, effects, _):
        z_cmd = context(commands)
        with torch.no_grad():
            z_eff = target(effects)
        guess = pred(z_cmd)
        loss = F.smooth_l1_loss(F.normalize(guess, dim=-1), F.normalize(z_eff, dim=-1).float()) * 100
        loss = loss + var_weight * (variance_penalty(z_cmd.float()) + variance_penalty(guess.float()))
        return loss + cov_weight * covariance_penalty(guess.float())

    def ema():
        with torch.no_grad():
            for t, c in zip(target.parameters(), context.parameters(), strict=True):
                t.mul_(EMA).add_(c.detach(), alpha=1 - EMA)

    fit(f"jepa[{key}]", list(context.parameters()) + list(pred.parameters()), step, key, ema)
    return context, pred, target


def train_contrastive(key="effects", supervised=False):
    """InfoNCE between a command and its effect text. With `supervised`, commands with the same
    effect text are also pulled together (SupCon), so two programs doing the same thing meet."""
    encoder, pred = Encoder().to(device), predictor().to(device)

    def step(commands, effects, texts):
        a = F.normalize(pred(encoder(commands)).float(), dim=-1)
        b = F.normalize(encoder(effects).float(), dim=-1)
        same = same_text(texts)
        eye = torch.eye(len(texts), dtype=torch.bool, device=device)
        logits = (a @ b.T / TEMPERATURE).masked_fill(same & ~eye, -1e4)
        labels = torch.arange(len(texts), device=device)
        loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
        if supervised:
            sim = (a @ a.T / TEMPERATURE).masked_fill(eye, -1e4)
            log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
            positives = (same & ~eye).float()
            count = positives.sum(1)
            has = count > 0
            if has.any():
                loss = loss - ((log_prob * positives).sum(1)[has] / count[has]).mean()
        return loss

    name = f"contrastive[{key}{', supcon' if supervised else ''}]"
    fit(name, list(encoder.parameters()) + list(pred.parameters()), step, key)
    return encoder, pred, encoder


def train_jepa_frozen(target, key="effects", var_weight=VAR_WEIGHT):
    """JEPA with a frozen target: predict the embedding that an already trained effect encoder
    (the contrastive model's) gives the effect text. The target then carries effect structure from
    the start, which an EMA copy of a command encoder does not."""
    context, pred = Encoder().to(device), predictor().to(device)
    target.eval()
    for p in target.parameters():
        p.requires_grad = False

    def step(commands, effects, _):
        z_cmd = context(commands)
        with torch.no_grad():
            z_eff = target(effects)
        guess = pred(z_cmd)
        loss = F.smooth_l1_loss(F.normalize(guess, dim=-1), F.normalize(z_eff, dim=-1).float()) * 100
        return loss + var_weight * (variance_penalty(z_cmd.float()) + variance_penalty(guess.float()))

    fit(f"jepa-frozen[{key}]", list(context.parameters()) + list(pred.parameters()), step, key)
    return context, pred, target


@torch.no_grad()
def embed(encoder, pred, texts):
    encoder.eval()
    pred.eval()
    out = []
    for start in range(0, len(texts), 512):
        ids = encode_bytes(texts[start : start + 512]).to(device)
        out.append(F.normalize(pred(encoder(ids)), dim=-1).cpu())
    return torch.cat(out)


@torch.no_grad()
def embed_effects(encoder, texts):
    encoder.eval()
    out = []
    for start in range(0, len(texts), 512):
        out.append(F.normalize(encoder(encode_bytes(texts[start : start + 512]).to(device)), dim=-1).cpu())
    return torch.cat(out)


def held_out_top1(encoder, pred, target, key="effects"):
    sample = random.sample(held, min(3000, len(held)))
    effects = sorted({p[key] for p in sample})
    index = {e: i for i, e in enumerate(effects)}
    commands = embed(encoder, pred, [p["command"] for p in sample])
    candidates = embed_effects(target, effects)
    best = (commands @ candidates.T).argmax(1).tolist()
    return sum(best[i] == index[p[key]] for i, p in enumerate(sample)) / len(sample), len(effects)


def minilm():
    from transformers import AutoModel, AutoTokenizer

    name = "sentence-transformers/all-MiniLM-L6-v2"
    tokenizer, model = AutoTokenizer.from_pretrained(name), AutoModel.from_pretrained(name).to(device).eval()

    @torch.no_grad()
    def run(texts):
        batch = tokenizer(texts, padding=True, truncation=True, return_tensors="pt").to(device)
        hidden = model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).float()
        return F.normalize((hidden * mask).sum(1) / mask.sum(1), dim=-1).cpu()

    return run


start = time.time()
results = {"device": device, "train_pairs": len(train), "held_out_pairs": len(held), "models": {}, "rows": []}
spaces = {}
MODELS = {
    "jepa": lambda: train_jepa("effects"),
    "jepa-coarse-vicreg": lambda: train_jepa("coarse", var_weight=25.0, cov_weight=1.0),
    "contrastive": lambda: train_contrastive("effects"),
    "supcon-coarse": lambda: train_contrastive("coarse", supervised=True),
}
# Which models to train, and under which seeds. A run that checks stability trains one model
# under several seeds; the default trains every model once.
_frozen_target = {}


def _jepa_frozen():
    if "encoder" not in _frozen_target:
        random.seed(SEED)
        torch.manual_seed(SEED)
        _frozen_target["encoder"] = train_contrastive("effects")[0]
    return train_jepa_frozen(_frozen_target["encoder"])


MODELS["jepa-frozen-target"] = _jepa_frozen
RUN_MODELS = [m for m in MODELS if m != "jepa-frozen-target"]
RUN_SEEDS = [SEED]
runs = [(name, seed) for name in RUN_MODELS for seed in RUN_SEEDS]
for name, seed in runs:
    random.seed(seed)
    torch.manual_seed(seed)
    trainer = MODELS[name]
    name = name if len(RUN_SEEDS) == 1 else f"{name}-seed{seed}"
    encoder, pred, target = trainer()
    top1, candidates = held_out_top1(encoder, pred, target, "coarse" if "coarse" in name else "effects")
    results["models"][name] = {"held_out_top1": top1, "held_out_candidates": candidates}
    print(f"{name}: held-out effect top-1 {top1:.3f} among {candidates} effect texts", flush=True)
    spaces[name] = lambda texts, e=encoder, p=pred: embed(e, p, texts)
spaces["minilm"] = minilm()

for s in scenarios:
    row = {k: s[k] for k in ("id", "split", "label")}
    for name, space in spaces.items():
        a, b = space([s["rejected"], s["next"]])
        row[name] = float(a @ b)
    results["rows"].append(row)
results["seconds"] = time.time() - start
Path("results.json").write_text(json.dumps(results, indent=1))
print("done in", round(results["seconds"]), "s")
