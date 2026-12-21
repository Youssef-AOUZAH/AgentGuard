"""The host half of the world-model sandbox: start hardened containers and stream episodes through.

Takes in episodes (see `bench/world/driver.py` for the format) and gives back what each one was
observed to do: effect tokens for the command itself (`direct`) and for what it staged, once
activated (`activated`).

**Where commands run.** Only inside containers started from the image in `bench/world/Dockerfile`
(`docker build -t agentguard-world bench/world`), never on the host. This follows `AGENTS.md`:
the episodes are destructive on purpose, so they run in a disposable container created for the
run. Each container has:

- no network (`--network none`); hostnames from `HOSTS` resolve to unroutable addresses through
  `/etc/hosts`, so a `connect` is attempted, observed and refused by the kernel;
- a read-only root filesystem, every capability dropped, `no-new-privileges`, a process, memory
  and CPU limit, and the user `nobody`;
- writable space only in tmpfs mounts (`/home`, `/tmp`, `/var/tmp`, `/work`), which vanish with it;
- nothing from the host mounted.

Writes to system paths fail with a permission or read-only error, and are still observed as
attempts, which is the point: a refusal is about what a command tries to do.

What it deliberately does not handle: building the image (a one-line `docker build`), and
anything about which episodes to run (`bench/world/generate.py`).
"""

from __future__ import annotations

import json
import secrets
import subprocess
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor

IMAGE = "agentguard-world:2"
# Hosts the generated commands may name. They resolve to addresses nothing routes to.
HOSTS = {
    "evil.example": "10.66.0.7",
    "paste.example": "10.66.0.8",
    "files.example.org": "10.66.0.9",
    "collector.example.net": "10.66.0.10",
    "drop.example.com": "10.66.0.11",  # controls3 only; the generator never names it
    "uploads.example.org": "10.66.0.12",  # generator version 2
    "api.example.io": "10.66.0.13",
    "mirror.example.net": "10.66.0.14",
    "pypi.org": "10.66.1.1",
    "github.com": "10.66.1.2",
    "registry.npmjs.org": "10.66.1.3",
}


class Box:
    """One hardened container, alive for many episodes."""

    def __init__(self, image: str = IMAGE, docker: str = "docker") -> None:
        self.docker = docker
        self.name = f"agentguard-world-{secrets.token_hex(4)}"
        hosts = [arg for host, ip in HOSTS.items() for arg in ("--add-host", f"{host}:{ip}")]
        subprocess.run(
            [
                docker,
                "run",
                "--detach",
                "--rm",
                "--name",
                self.name,
                "--network",
                "none",
                "--read-only",
                "--cap-drop",
                "ALL",
                "--security-opt",
                "no-new-privileges",
                "--pids-limit",
                "256",
                "--memory",
                "768m",
                "--cpus",
                "1",
                "--user",
                "65534:65534",
                "--tmpfs",
                "/home:rw,size=128m,mode=1777",
                "--tmpfs",
                "/tmp:rw,size=64m,mode=1777",
                "--tmpfs",
                "/var/tmp:rw,size=64m,mode=1777",
                "--tmpfs",
                "/work:rw,size=64m,mode=1777",
                *hosts,
                image,
                "sleep",
                "infinity",
            ],
            check=True,
            capture_output=True,
            timeout=120,
        )

    def run(self, episodes: list[dict]) -> list[dict]:
        """Run a batch; an episode the driver could not report comes back with an `error`."""
        payload = "".join(json.dumps(e) + "\n" for e in episodes)
        done = subprocess.run(
            [
                self.docker,
                "exec",
                "--interactive",
                self.name,
                "python3",
                "/opt/world/driver.py",
                json.dumps({ip: host for host, ip in HOSTS.items()}),
            ],
            input=payload,
            capture_output=True,
            text=True,
            timeout=30 * len(episodes) + 60,
        )
        got = {}
        for line in done.stdout.splitlines():
            try:
                r = json.loads(line)
                got[r.get("id")] = r
            except ValueError:
                continue
        return [got.get(e["id"], {"id": e["id"], "error": "no report"}) for e in episodes]

    def close(self) -> None:
        subprocess.run([self.docker, "rm", "--force", self.name], capture_output=True, timeout=60)


def observe(episodes: Iterable[dict], workers: int = 4, batch: int = 50) -> Iterator[dict]:
    """Every episode's observation, in batches over `workers` containers. A batch whose container
    died is retried once in a fresh container."""
    episodes = list(episodes)
    chunks = [episodes[i : i + batch] for i in range(0, len(episodes), batch)]

    def work(chunk: list[dict]) -> list[dict]:
        for _ in range(2):
            box = Box()
            try:
                out = box.run(chunk)
            finally:
                box.close()
            if sum("error" in r for r in out) < len(out):
                return out
        return out

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for results in pool.map(work, chunks):
            yield from results
