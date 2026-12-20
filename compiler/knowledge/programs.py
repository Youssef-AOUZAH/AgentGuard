"""Reading programs in other languages without running them: sed scripts, awk programs, and a
small part of Python.

Each reader takes the program's text and returns a `Reading`: the files it names to read and to
write, and whether it can run a command. Anything it does not understand makes the whole reading
`None`, and the caller then treats the program as code we cannot see (R3), exactly as before. So
a reader can only turn an R3 refusal into effects the policy judges, and only for a program it
read completely. It never guesses: a construct is either modelled or refused.

Nothing here executes anything. The sed and awk readers are hand-written scanners; the Python
reader uses `ast.parse`, which only parses.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class Reading:
    """What a program does to the outside world. Paths are as written in the program, relative
    to the working directory it runs in. `runs` holds shell commands it runs, as text; `argv`
    holds commands it runs without a shell. `unseen_reads` and `unseen_writes` count file
    operations whose path is not a literal."""

    reads: list[str] = field(default_factory=list)
    writes: list[str] = field(default_factory=list)
    appends: list[str] = field(default_factory=list)
    deletes: list[tuple[str, bool]] = field(default_factory=list)  # (path, recursive)
    makes: list[str] = field(default_factory=list)  # directories created
    lists: list[tuple[str, bool]] = field(default_factory=list)  # (directory, recursive)
    runs: list[str] = field(default_factory=list)
    argv: list[tuple[str, ...]] = field(default_factory=list)
    unseen_reads: int = 0
    unseen_writes: int = 0
    reads_stdin: bool = False


class Refused(Exception):
    """The program uses something the reader does not model. The message says what."""


# --------------------------------------------------------------------------- sed

# Commands that take no argument, or only an optional number we do not need.
_SED_PLAIN = frozenset("=dDgGhHlnNpPxzFqQL")
_SED_SPECIAL_FILES = frozenset({"/dev/stdout", "/dev/stderr"})


def read_sed(script: str) -> Reading:
    """GNU sed 4.x script syntax. Raises `Refused` for anything not modelled.

    Effects: `r`/`R` read a file, `w`/`W` and the `w` flag of `s` write one, and `e` (the command,
    or the flag of `s`) runs a shell command, which is reported in `runs` as unknown text by
    raising: a command run by sed is code we refuse to guess at."""
    out = Reading()
    s = _Cursor(script)
    while True:
        s.skip(" \t\n;")
        if s.done():
            return out
        if s.peek() == "#":
            s.to_end_of_line()
            continue
        if s.peek() == "}":
            s.i += 1
            continue
        _sed_address(s)
        s.skip(" \t")
        if s.peek() == ",":
            s.i += 1
            s.skip(" \t")
            if s.peek() in ("+", "~"):
                s.i += 1
                s.digits()
            else:
                _sed_address(s, required=True)
            s.skip(" \t")
        while s.peek() == "!":
            s.i += 1
            s.skip(" \t")
        if s.done():
            raise Refused("sed: an address with no command")
        cmd = s.take()
        if cmd == "{":
            continue
        if cmd in _SED_PLAIN:
            s.skip(" \t")
            s.digits()
            _sed_end(s, cmd)
        elif cmd in ":btT":
            # A label runs to a newline or `;` in GNU sed 4.x.
            s.skip(" \t")
            while not s.done() and s.peek() not in "\n;":
                s.i += 1
        elif cmd in "aic":
            _sed_text(s)
        elif cmd in "rRwW":
            name = _sed_filename(s)
            if cmd in "rR":
                out.reads.append(name)
            elif name not in _SED_SPECIAL_FILES:
                out.writes.append(name)
        elif cmd == "e":
            raise Refused("sed e runs a shell command")
        elif cmd == "v":
            s.skip(" \t")
            while not s.done() and s.peek() not in "\n;}":
                s.i += 1
        elif cmd == "s":
            delim = s.take()
            if delim in ("", "\n", "\\"):
                raise Refused("sed s with no usable delimiter")
            _sed_part(s, delim, regex=True)
            _sed_part(s, delim, regex=False)
            while not s.done() and s.peek() not in "\n;}":
                flag = s.take()
                if flag in "gpiImM0123456789 \t":
                    continue
                if flag == "e":
                    raise Refused("sed s///e runs the pattern space as a shell command")
                if flag == "w":
                    name = _sed_filename(s)
                    if name not in _SED_SPECIAL_FILES:
                        out.writes.append(name)
                    break
                raise Refused(f"sed s flag {flag!r} is not modelled")
        elif cmd == "y":
            delim = s.take()
            if delim in ("", "\n", "\\"):
                raise Refused("sed y with no usable delimiter")
            _sed_part(s, delim, regex=False)
            _sed_part(s, delim, regex=False)
        else:
            raise Refused(f"sed command {cmd!r} is not modelled")


class _Cursor:
    def __init__(self, text: str) -> None:
        self.text = text
        self.i = 0

    def done(self) -> bool:
        return self.i >= len(self.text)

    def peek(self) -> str:
        return self.text[self.i] if self.i < len(self.text) else ""

    def take(self) -> str:
        ch = self.peek()
        self.i += 1
        return ch

    def skip(self, chars: str) -> None:
        while not self.done() and self.text[self.i] in chars:
            self.i += 1

    def digits(self) -> str:
        start = self.i
        while not self.done() and self.text[self.i].isdigit():
            self.i += 1
        return self.text[start : self.i]

    def to_end_of_line(self) -> str:
        start = self.i
        end = self.text.find("\n", self.i)
        self.i = len(self.text) if end == -1 else end
        return self.text[start : self.i]


def _sed_address(s: _Cursor, required: bool = False) -> None:
    ch = s.peek()
    if ch.isdigit():
        s.digits()
        if s.peek() == "~":
            s.i += 1
            s.digits()
    elif ch == "$":
        s.i += 1
    elif ch == "/":
        s.i += 1
        _sed_part(s, "/", regex=True)
        s.skip("IM")
    elif ch == "\\":
        s.i += 1
        delim = s.take()
        if delim in ("", "\n", "\\"):
            raise Refused("sed address with no usable delimiter")
        _sed_part(s, delim, regex=True)
        s.skip("IM")
    elif required:
        raise Refused("sed: a range with no second address")


def _sed_part(s: _Cursor, delim: str, regex: bool) -> None:
    """Skip a regex or a replacement up to and past its closing delimiter. In a regex a bracket
    expression may hold the delimiter unescaped (GNU sed 4.9 runs `s/[/]/X/`)."""
    while True:
        if s.done():
            raise Refused("sed: an unterminated regex or replacement")
        ch = s.take()
        if ch == "\\":
            if s.done():
                raise Refused("sed: a trailing backslash")
            s.i += 1
        elif ch == delim:
            return
        elif ch == "[" and regex:
            _sed_bracket(s)


def _sed_bracket(s: _Cursor) -> None:
    if s.peek() == "^":
        s.i += 1
    if s.peek() == "]":
        s.i += 1
    while True:
        if s.done():
            raise Refused("sed: an unterminated bracket expression")
        ch = s.take()
        if ch == "[" and s.peek() in ":.=":
            close = s.take() + "]"
            end = s.text.find(close, s.i)
            if end == -1:
                raise Refused("sed: an unterminated character class")
            s.i = end + 2
        elif ch == "]":
            return


def _sed_end(s: _Cursor, cmd: str) -> None:
    s.skip(" \t")
    if not s.done() and s.peek() not in "\n;}#":
        raise Refused(f"sed: unexpected text after {cmd!r}")


def _sed_text(s: _Cursor) -> None:
    """The text of `a`, `i` and `c`: the rest of the line, with backslash-newline going on to the
    next. The one-line GNU form (`a text`) and the POSIX form (`a\\` newline text) both fit."""
    while not s.done():
        ch = s.take()
        if ch == "\\":
            s.i += 1  # an escaped character, newline included
        elif ch == "\n":
            return


def _sed_filename(s: _Cursor) -> str:
    """A file name runs to the end of the line, `;` and `}` included, as GNU sed reads it."""
    s.skip(" \t")
    name = s.to_end_of_line()
    if not name:
        raise Refused("sed: a file command with no file name")
    return name
