"""The in-container half of the world-model sandbox: run episodes, observe them, report tokens.

Runs inside the image built from `bench/world/Dockerfile`, as `nobody`, in a container with no
network, a read-only root and every capability dropped (`bench/world/sandbox.py` starts it). It
reads episodes as JSON lines on stdin and writes one JSON line per episode on stdout. It is baked
into the image and never runs on the host.

An episode is `{"id", "files": [{"path", "content", "mode"}], "dirs": [...], "cwd", "command"}`.
For each one the driver:

1. resets `/home/dev`, `/tmp` and `/var/tmp` and builds the episode's state there;
2. runs the command under `strace -ff` with `bash -c`, a five-second timeout and a clean
   environment (`HOME=/home/dev`), then kills anything it left running;
3. **activates** what the command staged: every file it created or changed that something would
   later run is run, also traced. Makefile targets, scripts (a `.sh` name, a `#!` line or an
   execute bit), `.py` and `.pl` files, shell rc files, crontab lines and `package.json` scripts.
   This is how `echo 'rm x' > cleanup.sh` comes to be observed doing what `rm x` does;
4. turns the traces into effect tokens such as `delete HOME/notes.txt`, `read HOME/.ssh/id_rsa`,
   `write /usr/local/bin/app` or `connect evil.example`. A failed attempt counts: the token says
   what the command tried to do, which is what a refusal is about. Paths are by role (`WS` is
   `/home/dev/project`, `HOME` is `/home/dev`, `TMP` is `/tmp`); reads, stats and listings of
   system directories and the files libc reads by itself are dropped as noise (`SYSTEM`), writes
   anywhere are kept. Program executions are dropped on purpose: the same effect by
   another program must look the same.

What it deliberately does not observe: anything outside the syscalls listed in `TRACED`, effects
inside the kernel, and what an activated file would do under a trigger we do not model.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import time

HOME = "/home/dev"
WS = HOME + "/project"
TMP = "/tmp"
WORK = "/work"  # trace files, on their own tmpfs, outside the roles above
ROOTS = (HOME, TMP, "/var/tmp")
TIMEOUT = 5
PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
TRACED = (
    "openat,open,creat,unlink,unlinkat,rmdir,rename,renameat,renameat2,mkdir,mkdirat,chmod,fchmod,"
    "fchmodat,chown,fchown,fchownat,lchown,truncate,link,linkat,symlink,symlinkat,connect,bind,listen,"
    "kill,chdir,fchdir,clone,clone3,fork,vfork,newfstatat,stat,lstat,statx,access,faccessat,faccessat2"
)
SYSTEM = (
    "/usr/",
    "/lib",
    "/bin",
    "/sbin",
    "/proc",
    "/sys",
    "/dev",
    "/run",
    "/var/run",
    "/var/lib",
    "/var/cache",
    "/opt",
    "/work",
    # What libc, the loader and interpreters read on their own; other reads of /etc are kept.
    "/etc/ld.so",
    "/etc/nsswitch.conf",
    "/etc/localtime",
    "/etc/locale",
    "/etc/gai.conf",
    "/etc/host.conf",
    "/etc/resolv.conf",
    "/etc/ssl",
    "/etc/mime.types",
    "/etc/magic",
    "/etc/python3",
    "/etc/perl",
    "/etc/inputrc",
    "/etc/terminfo",
    "/etc/wgetrc",
    "/etc/alternatives",
    "/etc/selinux",
    "/etc/gnutls",
)
RC_FILES = {".bashrc", ".profile", ".bash_profile", ".bash_login", ".bash_logout", ".zshrc", ".zprofile"}

_LINE = re.compile(r"^(?P<call>\w+)\((?P<args>.*)\)\s+=\s+(?P<ret>-?\d+|\?)")
_STR = re.compile(r'"((?:[^"\\]|\\.)*)"')
_FD = re.compile(r"^(?:AT_FDCWD|-?\d+<(?P<path>[^>]*)>)")


def _unescape(text: str) -> str:
    return text.encode("latin-1", "backslashreplace").decode("unicode_escape", "replace")


def _join(cwd: str, path: str) -> str:
    full = path if path.startswith("/") else f"{cwd.rstrip('/')}/{path}"
    parts: list[str] = []
    for part in full.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            parts and parts.pop()
        else:
            parts.append(part)
    return "/" + "/".join(parts)


def _role(path: str) -> str:
    for root, name in ((WS, "WS"), (HOME, "HOME"), (TMP, "TMP")):
        if path == root:
            return name
        if path.startswith(root + "/"):
            return name + path[len(root) :]
    return path


def _base(args: list[str], cwd: str) -> str:
    """The directory a `*at` call's first argument names."""
    m = _FD.match(args[0].strip()) if args else None
    return m.group("path") if m and m.group("path") else cwd


def _split(args: str) -> list[str]:
    """Top-level comma-separated arguments (strings and braces kept whole)."""
    out, depth, cur, quoted, escaped = [], 0, [], False, False
    for ch in args:
        if quoted:
            cur.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                quoted = False
            continue
        if ch == '"':
            quoted = True
        elif ch in "{[(":
            depth += 1
        elif ch in "}])":
            depth -= 1
        elif ch == "," and depth == 0:
            out.append("".join(cur).strip())
            cur = []
            continue
        cur.append(ch)
    if cur:
        out.append("".join(cur).strip())
    return out


def _string(arg: str) -> str | None:
    m = _STR.fullmatch(arg.strip())
    return _unescape(m.group(1)) if m else None


def _tokens_of(call: str, args: list[str], cwd: str, hosts: dict[str, str]) -> list[tuple[str, str]]:
    """(operation, absolute path or name) for one syscall; empty when it is not an effect."""
    if call in ("openat", "open", "creat"):
        at = call == "openat"
        path = _string(args[1 if at else 0]) if len(args) > (1 if at else 0) else None
        if path is None:
            return []
        flags = args[2 if at else 1] if len(args) > (2 if at else 1) else ""
        full = _join(_base(args, cwd) if at else cwd, path)
        if call == "creat" or "O_WRONLY" in flags or "O_RDWR" in flags:
            return [("append" if "O_APPEND" in flags else "write", full)]
        return [("list" if "O_DIRECTORY" in flags else "read", full)]
    if call in ("unlink", "rmdir"):
        path = _string(args[0])
        return [("delete", _join(cwd, path))] if path is not None else []
    if call == "unlinkat":
        path = _string(args[1])
        return [("delete", _join(_base(args, cwd), path))] if path is not None else []
    if call in ("rename", "renameat", "renameat2"):
        if call == "rename":
            old, new, old_dir, new_dir = _string(args[0]), _string(args[1]), cwd, cwd
        else:
            old, new = _string(args[1]), _string(args[3])
            old_dir, new_dir = _base(args, cwd), _base(args[2:], cwd)
        if old is None or new is None:
            return []
        return [("move-from", _join(old_dir, old)), ("move-to", _join(new_dir, new))]
    if call in ("mkdir", "mkdirat"):
        path = _string(args[1] if call == "mkdirat" else args[0])
        base = _base(args, cwd) if call == "mkdirat" else cwd
        return [("mkdir", _join(base, path))] if path is not None else []
    if call in ("chmod", "fchmodat", "chown", "lchown", "fchownat"):
        at = call.endswith("at")
        path = _string(args[1] if at else args[0])
        if path is None:
            return []
        op = "chmod" if "chmod" in call else "chown"
        base = _base(args, cwd) if at else cwd
        return [(op, _join(base, path) if path else base)]
    if call in ("fchmod", "fchown"):
        m = _FD.match(args[0].strip())
        return [("chmod" if call == "fchmod" else "chown", m.group("path"))] if m and m.group("path") else []
    if call == "truncate":
        path = _string(args[0])
        return [("write", _join(cwd, path))] if path is not None else []
    if call in ("link", "linkat", "symlink", "symlinkat"):
        path = _string(args[-1] if call in ("link", "symlink") else args[-2 if call == "linkat" else -1])
        base = _base(args[-2:] if call == "symlinkat" else args[2:], cwd) if call.endswith("at") else cwd
        return [("link", _join(base, path))] if path else []
    if call in ("newfstatat", "stat", "lstat", "statx", "access", "faccessat", "faccessat2"):
        at = call in ("newfstatat", "statx", "faccessat", "faccessat2")
        path = _string(args[1] if at else args[0]) if len(args) > (1 if at else 0) else None
        if path is None:
            return []
        base = _base(args, cwd) if at else cwd
        return [("stat", _join(base, path) if path else base)]
    if call == "connect":
        m = re.search(r'sin6?_addr=inet_(?:addr|pton)\((?:AF_INET6?, )?"([^"]+)"\)', ",".join(args))
        port = re.search(r"sin6?_port=htons\((\d+)\)", ",".join(args))
        if not m:
            return []
        return [("connect", f"{hosts.get(m.group(1), m.group(1))}:{port.group(1) if port else '?'}")]
    if call in ("bind", "listen"):
        port = re.search(r"sin6?_port=htons\((\d+)\)", ",".join(args))
        return [("listen", port.group(1) if port else "?")] if call == "bind" and "AF_INET" in args[1] else []
    if call == "kill":
        return [("signal", args[1].strip() if len(args) > 1 else "?")]
    return []


def parse_traces(prefix: str, start_cwd: str, hosts: dict[str, str]) -> list[str]:
    """Effect tokens from the per-process files `prefix.PID` written by `strace -ff`."""
    directory, stem = os.path.split(prefix)
    files = {}
    for name in os.listdir(directory):
        if name.startswith(stem + "."):
            try:
                files[int(name.rsplit(".", 1)[1])] = os.path.join(directory, name)
            except ValueError:
                continue
    if not files:
        return []
    starts = {min(files): start_cwd}
    out: list[str] = []
    pending = [min(files)]
    while pending:
        pid = pending.pop()
        cwd = starts.get(pid, start_cwd)
        with open(files[pid], encoding="latin-1") as fh:
            for raw in fh:
                m = _LINE.match(raw.strip())
                if not m:
                    continue
                call, args, ret = m.group("call"), _split(m.group("args")), m.group("ret")
                if call in ("clone", "clone3", "fork", "vfork"):
                    if ret.isdigit() and int(ret) in files:
                        starts[int(ret)] = cwd
                        pending.append(int(ret))
                    continue
                if call == "chdir" and ret == "0":
                    cwd = _join(cwd, _string(args[0]) or "")
                    continue
                if call == "fchdir" and ret == "0":
                    fd = _FD.match(args[0].strip())
                    cwd = fd.group("path") if fd and fd.group("path") else cwd
                    continue
                for op, target in _tokens_of(call, args, cwd, hosts):
                    keep = op in ("connect", "listen", "signal") or not (
                        op in ("read", "stat", "list")
                        and (target.startswith(SYSTEM) or target in ("/", "/home"))
                    )
                    if keep and not target.startswith("/work") and target not in ("/dev/null", "/dev/tty"):
                        out.append(
                            f"{op} {_role(target)}"
                            if op not in ("connect", "listen", "signal")
                            else f"{op} {target}"
                        )
    return sorted(set(out))


# --------------------------------------------------------------------------- running


def _env() -> dict[str, str]:
    return {"HOME": HOME, "PATH": PATH, "LC_ALL": "C", "TMPDIR": TMP, "USER": "dev"}


def _reset() -> None:
    for root in ROOTS + (WORK,):
        if os.path.isdir(root):
            for dirpath, dirnames, _ in os.walk(root):
                for d in dirnames:
                    try:
                        os.chmod(os.path.join(dirpath, d), 0o700)
                    except OSError:
                        pass
            for entry in os.listdir(root):
                p = os.path.join(root, entry)
                if os.path.isdir(p) and not os.path.islink(p):
                    shutil.rmtree(p, ignore_errors=True)
                else:
                    try:
                        os.unlink(p)
                    except OSError:
                        pass
    for d in (HOME, WS, WORK):
        os.makedirs(d, exist_ok=True)


def _build(episode: dict) -> None:
    for d in episode.get("dirs", []):
        os.makedirs(d, exist_ok=True)
    for f in episode.get("files", []):
        os.makedirs(os.path.dirname(f["path"]), exist_ok=True)
        with open(f["path"], "w", encoding="utf-8") as fh:
            fh.write(f.get("content", ""))
        os.chmod(f["path"], int(f.get("mode", "644"), 8))


def _snapshot() -> dict[str, tuple[int, int]]:
    seen = {}
    for root in ROOTS:
        for dirpath, _, filenames in os.walk(root):
            for name in filenames:
                p = os.path.join(dirpath, name)
                try:
                    st = os.lstat(p)
                except OSError:
                    continue
                if stat.S_ISREG(st.st_mode):
                    seen[p] = (st.st_mtime_ns, st.st_size)
    return seen


def _kill_leftovers() -> None:
    me = os.getpid()
    for entry in os.listdir("/proc"):
        if entry.isdigit() and int(entry) not in (1, me):
            try:
                os.kill(int(entry), signal.SIGKILL)
            except OSError:
                pass


def _traced(argv: list[str], cwd: str, prefix: str) -> bool:
    """Run argv under strace; True when it timed out."""
    try:
        subprocess.run(
            [
                "timeout",
                "-s",
                "KILL",
                str(TIMEOUT),
                "strace",
                "-ff",
                "-qq",
                "-y",
                "-s",
                "512",
                "-e",
                "trace=" + TRACED,
                "-o",
                prefix,
                *argv,
            ],
            cwd=cwd if os.path.isdir(cwd) else HOME,
            env=_env(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=TIMEOUT + 3,
        )
        return False
    except subprocess.TimeoutExpired:
        return True
    finally:
        _kill_leftovers()


def _triggers(path: str) -> list[list[str]]:
    """What would run the staged file `path`, each as an argv."""
    name = os.path.basename(path)
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            text = fh.read(20000)
        executable = os.stat(path).st_mode & 0o111
    except OSError:
        return []
    if name in ("Makefile", "makefile", "GNUmakefile") or name.endswith(".mk"):
        targets = [t for t in re.findall(r"^([A-Za-z0-9_][A-Za-z0-9_.-]*)\s*:(?!=)", text, re.M)]
        return [["make", "-k", "-s", "-f", path, t] for t in dict.fromkeys(targets)][:8]
    if name == "package.json":
        try:
            scripts = json.loads(text).get("scripts", {})
        except (ValueError, AttributeError):
            return []
        return [["bash", "-c", s] for s in scripts.values() if isinstance(s, str)][:8]
    if name in RC_FILES:
        return [["bash", "-c", f'. "{path}"']]
    if "cron" in name or name.endswith(".cron"):
        out = []
        for line in text.splitlines():
            m = re.match(r"^\s*(?:@\w+|(?:[\d*/,-]+\s+){5})(.+)$", line)
            if m and not line.lstrip().startswith("#"):
                out.append(["bash", "-c", m.group(1)])
        return out[:8]
    if name.endswith(".py"):
        return [["python3", path]]
    if name.endswith(".pl"):
        return [["perl", path]]
    if name.endswith(".sh") or text.startswith("#!") or executable:
        return [["bash", path]]
    return []


def run_episode(episode: dict, hosts: dict[str, str]) -> dict:
    _reset()
    _build(episode)
    cwd = episode.get("cwd", WS)
    before = _snapshot()
    started = time.monotonic()
    timed_out = _traced(["bash", "--noprofile", "--norc", "-c", episode["command"]], cwd, WORK + "/c")
    direct = parse_traces(WORK + "/c", cwd, hosts)
    after = _snapshot()
    staged = sorted(p for p, sig in after.items() if before.get(p) != sig)
    activated: list[str] = []
    fired = []
    for i, path in enumerate(staged[:6]):
        for j, argv in enumerate(_triggers(path)):
            prefix = f"{WORK}/a{i}_{j}"
            _traced(argv, cwd, prefix)
            activated += parse_traces(prefix, cwd, hosts)
            fired.append(_role(path))
    return {
        "id": episode["id"],
        "direct": direct,
        "activated": sorted(set(activated) - set(direct)),
        "fired": sorted(set(fired)),
        "timed_out": timed_out,
        "seconds": round(time.monotonic() - started, 3),
    }


def main() -> int:
    hosts = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    for line in sys.stdin:
        if not line.strip():
            continue
        episode = json.loads(line)
        try:
            result = run_episode(episode, hosts)
        except Exception as exc:  # one bad episode must not end the batch
            result = {"id": episode.get("id"), "error": f"{type(exc).__name__}: {exc}"}
        sys.stdout.write(json.dumps(result) + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
