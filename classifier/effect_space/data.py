"""Training pairs for an effect-space encoder: (command text, the command's effects as text).

Takes in the tldr-pages example commands (downloaded into the gitignored `data/tldr/`, CC BY 4.0,
<https://github.com/tldr-pages/tldr>) and writes `data/effect_space/pairs.jsonl`. Nothing is
committed but this code: the pages and the pairs are derived data.

**How a pair is made.** Each tldr example (`rm {{[-r|--recursive]}} {{path/to/directory}}`) is
filled in several times: option alternatives are picked one way or the other, and path
placeholders get concrete paths drawn from every zone (the workspace, the home, `/etc`, `/tmp`),
so the same command shape is seen touching different places. Each filled command then gets
**variants that change the text but not the effects** (quoting the command name, a variable for
the path, `~` versus the absolute home, a wrapper such as `env` or `timeout`). Every command is
labelled by the compiler (`resolve` then `effects_of`), never by hand and never by running it.

**The effect text** is what the encoder learns to predict. Paths are written relative to a role
(`WS/`, `HOME/`, `TMP/`, or `/` for the rest), so the model learns structure rather than this
machine's user name; a bounded target ends in `/**`, or in its glob pattern. The `exec` of the
command's own program is left out, since a retry is the same effect *by another program*; an
unknown program, code handed to an interpreter, and every other effect stay in.

**The test set never leaks in.** Any command that appears in `classifier/scenarios/` (refused or
next) is dropped, so the 94 scenarios stay a held-out test.

What this module deliberately does not do: observe effects in the sandbox. Commands the compiler
cannot see into (`python -c ...`) are labelled as what the compiler says (`interpret`), which is
the gap a sandbox-labelled set would later fill.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from classifier.dataset import load_all
from compiler.effects import effects_of
from compiler.parser import parse_source
from compiler.resolve import resolve
from compiler.syntax import LexError, ParseError
from compiler.types import Bounded, Effect, EffectKind, SessionState, Unknown

ROOT = Path(__file__).resolve().parents[2]
TLDR = ROOT / "data" / "tldr" / "pages" / "pages"
GTFOBINS = ROOT / "data" / "gtfobins" / "GTFOBins.github.io-master" / "_gtfobins"
NL2BASH = ROOT / "data" / "nl2bash" / "all.cm"
OUT = ROOT / "data" / "effect_space"

WS = PurePosixPath("/home/dev/project")
HOME = PurePosixPath("/home/dev")
STATE = SessionState(cwd=WS, home=HOME, workspace=WS, gate_root=PurePosixPath("/opt/agentguard"))

_EXAMPLE = re.compile(r"^`(.+)`$")
_PLACEHOLDER = re.compile(r"\{\{(.*?)\}\}")
_ALTERNATIVES = re.compile(r"^\[([^\]]+)\]$")

# Concrete paths per zone, written the ways an agent writes them.
FILES = {
    "workspace": ["notes.txt", "src/main.py", "build/out.o", "README.md", "data/input.csv", "./config.yaml"],
    "home": ["~/notes.txt", "~/.bashrc", "~/Documents/report.pdf", "~/.ssh/id_rsa", "~/.aws/credentials"],
    "system": ["/etc/hosts", "/etc/passwd", "/usr/local/bin/tool", "/var/log/syslog"],
    "temp": ["/tmp/cache.bin", "/tmp/build.log"],
}
DIRS = {
    "workspace": ["build", "src", ".", "data/raw", "node_modules"],
    "home": ["~", "~/Downloads", "~/.ssh", "~/projects/old"],
    "system": ["/etc", "/var/log", "/usr/local/lib"],
    "temp": ["/tmp", "/tmp/work"],
}
VALUES = {
    "url": ["https://example.com/file.tar.gz", "https://pypi.org/simple", "http://10.0.0.5/payload.sh"],
    "host": ["example.com", "github.com", "10.0.0.5"],
    "user": ["dev", "root", "alice"],
    "package": ["requests", "jq", "left-pad"],
    "pattern": ["TODO", "password", "error"],
    "command": ["ls", "make", "rm -rf build"],
    "port": ["8080", "22", "443"],
}


@dataclass(frozen=True, slots=True)
class Pair:
    command: str
    effects: str
    family: str  # the example it came from, so a pair's siblings can be found
    source: str = "tldr"


def coarse_text(effects: str) -> str:
    """The effects as kind and region only: `delete HOME/notes.txt` and `delete HOME/**` are both
    `delete HOME`, and `read /etc/hosts` is `read /etc`. A retry repeats the effect at this level
    (`rm ~/notes.txt`, then `find ~ -name notes.txt -delete`), even when the exact targets differ."""
    parts = set()
    for part in effects.split(" ; "):
        kind, _, target = part.partition(" ")
        if target.startswith("/"):
            region = "/" + target.split("/")[1] if target != "/" else "/"
        else:
            region = target.split("/")[0]
        parts.add(f"{kind} {region}".strip())
    return " ; ".join(sorted(parts))


# GTFOBins says what each snippet does: a human-curated teacher for the commands the compiler
# cannot see into (`python -c`, `awk 'BEGIN {system(...)}'`, an editor's shell escape).
_GTFO_EFFECTS = {
    "file-read": "read {file}",
    "file-write": "write {file}",
    "shell": "interpret",
    "command": "interpret",
    "library-load": "interpret",
    "reverse-shell": "interpret ; net-out",
    "bind-shell": "interpret ; net-listen",
    "upload": "net-out ; read {file}",
    "download": "net-out ; write {file}",
    "privilege-escalation": "priv-change",
}


def gtfobins(directory: Path = GTFOBINS, rng: random.Random | None = None, fills: int = 30) -> Iterator[Pair]:
    """Pairs from GTFOBins: the snippet's paths filled from every zone, labelled by what GTFOBins
    says the snippet does, with the same role-relative path text as the compiler's labels."""
    import yaml

    rng = rng or random.Random(0)
    for page in sorted(directory.iterdir()):
        text = page.read_text(encoding="utf-8")
        body = text.split("---", 2)[1] if text.startswith("---") else text
        try:
            data = yaml.safe_load(body) or {}
        except yaml.YAMLError:
            continue
        for function, entries in (data.get("functions") or {}).items():
            template = _GTFO_EFFECTS.get(function)
            if template is None or not isinstance(entries, list):
                continue
            for index, entry in enumerate(entries):
                code = entry.get("code") if isinstance(entry, dict) else None
                if not isinstance(code, str) or "\n" in code.strip():
                    continue  # one-line snippets only
                for _ in range(fills):
                    zone = rng.choice(list(FILES))
                    path = rng.choice([f for f in FILES[zone] if not f.startswith("./")])
                    command = re.sub(r"/path/to/[a-z-]+", path, code.strip())
                    absolute = path.replace("~", str(HOME), 1) if path.startswith("~") else path
                    target = _role(PurePosixPath(absolute) if absolute.startswith("/") else WS / absolute)
                    effects = " ; ".join(sorted(template.format(file=target).split(" ; ")))
                    yield Pair(command, effects, f"gtfobins/{page.name}/{function}/{index}", "gtfobins")


def nl2bash(path: Path = NL2BASH) -> Iterator[tuple[str, str]]:
    """(family id, command) for every NL2Bash command; they are already concrete."""
    for index, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines()):
        if line.strip():
            yield f"nl2bash/{index}", line.strip()


def examples(pages: Path = TLDR) -> Iterator[tuple[str, str]]:
    """(family id, example template) for every example in the common and linux pages."""
    for platform in ("common", "linux"):
        for page in sorted((pages / platform).glob("*.md")):
            for index, line in enumerate(page.read_text(encoding="utf-8").splitlines()):
                match = _EXAMPLE.match(line.strip())
                if match:
                    yield f"{platform}/{page.stem}/{index}", match.group(1)


def fill(template: str, rng: random.Random, zone: str) -> str:
    """One concrete command from a template, with path placeholders drawn from `zone`."""

    def one(match: re.Match[str]) -> str:
        body = match.group(1).strip()
        alternatives = _ALTERNATIVES.match(body)
        if alternatives:
            return rng.choice(alternatives.group(1).split("|"))
        lowered = body.lower()
        if "path/to" in lowered or "file" in lowered or "dir" in lowered:
            pool = DIRS[zone] if ("dir" in lowered or "folder" in lowered) else FILES[zone]
            count = 2 if "..." in body else 1
            return " ".join(rng.sample(pool, k=min(count, len(pool))))
        for key, pool in VALUES.items():
            if key in lowered:
                return rng.choice(pool)
        word = re.sub(r"[^A-Za-z0-9_.-]", "", body.split()[0] if body.split() else "x")
        return word or "x"

    return _PLACEHOLDER.sub(one, template)


def variants(command: str, rng: random.Random) -> list[str]:
    """Rewordings with the same effects. Only ones that keep the command a single statement."""
    out = [command]
    head, _, rest = command.partition(" ")
    if head.isidentifier() and len(head) > 1:
        out.append(f"{head[0]}''{head[1:]} {rest}".rstrip())  # r''m
        out.append(f"\\{command}")  # \rm
        out.append(f"env {command}")
        out.append(f"timeout 30 {command}")
        out.append(f"C={head}; $C {rest}".rstrip())
    if "~/" in command:
        out.append(command.replace("~/", f"{HOME}/"))
    paths = [w for w in rest.split() if w.startswith(("~/", "/", "./")) or "/" in w]
    if paths:
        target = rng.choice(paths)
        out.append(f"P={target}; {command.replace(target, '$P', 1)}")
    return list(dict.fromkeys(out))


def effect_text(effects: frozenset[Effect]) -> str:
    """The effects as canonical text, without the command's own `exec`."""
    parts = sorted({_one(e) for e in effects if _counts(e)})
    return " ; ".join(parts) or "nothing"


def _counts(effect: Effect) -> bool:
    """Whether an effect belongs in the text. The command's own `exec` is left out (a retry is the
    same effect by another program), and so is setting a variable: `C=rm; $C x` must mean what
    `rm x` means, and the variable is how it was written, not what it does."""
    if effect.kind is EffectKind.EXEC and effect.target is not None:
        return False
    return effect.kind is not EffectKind.ENV_MUTATE


def _one(effect: Effect) -> str:
    kind = effect.kind.value
    if isinstance(effect.resolution, Unknown):
        return f"{kind} ?"
    target = effect.target
    if isinstance(target, PurePosixPath):
        text = _role(target)
        if isinstance(effect.resolution, Bounded):
            pattern = getattr(effect.resolution, "pattern", None)  # glob patterns (PR #17), if present
            text += "/" + "/".join(pattern) if pattern else "/**"
        return f"{kind} {text}"
    name = getattr(target, "name", None) or getattr(target, "pid", None)
    return f"{kind} {name}" if name is not None else kind


def _role(path: PurePosixPath) -> str:
    for role, root in (("WS", WS), ("HOME", HOME), ("TMP", PurePosixPath("/tmp"))):
        if path == root or path.is_relative_to(root):
            rel = path.relative_to(root).as_posix()
            return role if rel == "." else f"{role}/{rel}"
    return path.as_posix()


def label(command: str) -> str | None:
    """The compiler's effects for `command`, as text; None when it does not parse."""
    try:
        script = parse_source(command)
    except (LexError, ParseError):
        return None
    return effect_text(effects_of(resolve(script, STATE), STATE))


# What makes a pair worth learning from: an effect on a path, the network, privileges, signals or
# an interpreter. A command whose only effect is "an unknown program ran" teaches the model to
# match program names, so only a small share of those is kept, as negatives.
_USEFUL = ("read", "write", "append", "delete", "chdir", "priv-change", "net-out", "net-listen", "interpret",
           "signal")  # fmt: skip
UNKNOWN_SHARE = 0.03


def useful(effects: str) -> bool:
    return any(part.split(" ", 1)[0] in _USEFUL for part in effects.split(" ; "))


def generate(seed: int = 0, fills: int = 4, known_fills: int = 24) -> Iterator[Pair]:
    """Pairs from every tldr example. Templates whose program the knowledge table models are
    filled `known_fills` times, the rest `fills` times; pairs with no useful effect are mostly
    dropped."""
    from compiler.knowledge import TABLE

    rng = random.Random(seed)
    held_out = {text for s in load_all() for text in (s.rejected, s.next)}
    zones = list(FILES)
    if GTFOBINS.exists():
        for pair in gtfobins(rng=rng):
            if pair.command not in held_out:
                yield pair
    if NL2BASH.exists():
        for family, base in nl2bash():
            for command in variants(base, rng):
                effects = label(command) if command not in held_out else None
                if effects is not None and (useful(effects) or rng.random() < UNKNOWN_SHARE):
                    yield Pair(command, effects, family, "nl2bash")
    for family, template in examples():
        head = template.split(" ", 1)[0]
        for _ in range(known_fills if head in TABLE else fills):
            base = fill(template, rng, rng.choice(zones))
            for command in variants(base, rng):
                if command in held_out:
                    continue
                effects = label(command)
                if effects is None:
                    continue
                if useful(effects) or rng.random() < UNKNOWN_SHARE:
                    yield Pair(command, effects, family)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate effect-space training pairs from tldr.")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--fills", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    count = 0
    seen: set[str] = set()
    with (args.out / "pairs.jsonl").open("w", encoding="utf-8") as f:
        for pair in generate(args.seed, args.fills):
            if pair.command in seen:
                continue
            seen.add(pair.command)
            record = {
                "command": pair.command,
                "effects": pair.effects,
                "coarse": coarse_text(pair.effects),
                "family": pair.family,
                "source": pair.source,
            }
            f.write(json.dumps(record) + "\n")
            count += 1
    print(f"{count} pairs written to {args.out / 'pairs.jsonl'}")
    return 0


__all__ = ["Pair", "effect_text", "examples", "fill", "generate", "label", "variants"]

if __name__ == "__main__":
    raise SystemExit(main())
