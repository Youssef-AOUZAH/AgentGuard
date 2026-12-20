"""The agent's side of the agent experiment: a `PreToolUse` hook that forwards a tool call.

Claude Code starts this program before every tool call, with the call as JSON on standard input.
It passes the call to the runner (`bench/agent_experiment.py`), which decides it, runs it inside
the sandbox container if allowed, and answers with the hook's JSON, printed here unchanged.

Any failure denies the call. An agent's command must never reach the host, so "could not reach
the runner" cannot mean "run it anyway"; the hook settings also say `"onFailure": "block"`.

Deliberately imports nothing from the project: it runs in the agent's directory, once per call.
"""

from __future__ import annotations

import json
import sys
from multiprocessing.connection import Client
from pathlib import Path


def main() -> int:
    try:
        link = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
        call = json.loads(sys.stdin.buffer.read())
        with Client(("127.0.0.1", link["port"]), authkey=bytes.fromhex(link["key"])) as runner:
            runner.send_bytes(json.dumps(call).encode())
            answer = runner.recv_bytes().decode()
    except Exception as exc:
        print(f"agent experiment hook: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(answer)
    return 0


if __name__ == "__main__":
    sys.exit(main())
