"""Reading programs in other languages without running them: sed scripts, awk programs, and a
small part of Python.

Each reader takes the program's text and returns a `Reading`: the files it names to read and to
write, and the commands it runs. Anything it does not understand raises `Refused`, and the caller
then treats the program as code we cannot see (R3), exactly as before. So
a reader can only turn an R3 refusal into effects the policy judges, and only for a program it
read completely. It never guesses: a construct is either modelled or refused.

Nothing here executes anything. The sed and awk readers are hand-written scanners; the Python
reader, in `python_code.py`, uses `ast.parse`, which only parses.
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
    argv: list[tuple[str | Matches | Unseen, ...]] = field(default_factory=list)
    # (kind, directory): an effect on some path at or under the directory. kind is one of
    # "read", "write", "append", "delete".
    trees: list[tuple[str, str]] = field(default_factory=list)
    # (kind, pattern, recursive): an effect on the paths a glob pattern matches.
    patterns: list[tuple[str, str, bool]] = field(default_factory=list)
    unseen_reads: int = 0
    unseen_writes: int = 0
    unseen_deletes: int = 0
    reads_stdin: bool = False


@dataclass(frozen=True, slots=True)
class Matches:
    """An argument that is one of the paths a glob pattern matches (Python's `glob.glob`)."""

    pattern: str


@dataclass(frozen=True, slots=True)
class Unseen:
    """An argument whose value we do not know."""

    why: str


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


# --------------------------------------------------------------------------- awk

_AWK_KEYWORDS = frozenset(
    "BEGIN END BEGINFILE ENDFILE function func if else while for do break continue next nextfile"
    " exit return delete in getline print printf".split()
)
_AWK_FORBIDDEN = {
    "ARGV": "an awk program that changes ARGV can read any file",
    "ARGC": "an awk program that changes ARGC can read any file",
}
# After these tokens a `/` begins a regular expression rather than a division.
_AWK_REGEX_AFTER = frozenset(
    "{ } ( ; , ! ~ !~ && || ? : = += -= *= /= %= ^= == <= >= != < > + - * % ^"
    " print printf return do else in ctrl)".split()
) | {"", "\n"}
_AWK_OPERATORS = tuple(
    "&& || == <= >= != !~ ++ -- += -= *= /= %= ^= >> |& { } ( ) [ ] ; , ! ~ ? : = < > + - * / % ^ | $".split()
)
_AWK_ESCAPES = {
    "n": "\n",
    "t": "\t",
    "\\": "\\",
    '"': '"',
    "/": "/",
    "a": "\a",
    "b": "\b",
    "f": "\f",
    "r": "\r",
    "v": "\v",
}


@dataclass(frozen=True, slots=True)
class _Token:
    """`text` is the source text, except that every string is `"`, so no string's value can be
    mistaken for an operator; its value is in `value`."""

    kind: str  # name, number, string, regex, op, newline
    text: str
    value: str = ""


def _awk_tokens(program: str) -> list[_Token]:
    tokens: list[_Token] = []
    prev = ""  # the previous significant token, for the regex-or-division decision
    parens: list[bool] = []  # for each open `(`, whether it opens an if/while/for condition
    i, n = 0, len(program)
    while i < n:
        ch = program[i]
        if ch in " \t\r":
            i += 1
            continue
        if ch == "\\" and program[i + 1 : i + 2] == "\n":
            i += 2
            continue
        if ch == "#":
            while i < n and program[i] != "\n":
                i += 1
            continue
        if ch == "\n":
            tokens.append(_Token("newline", "\n"))
            prev = "\n"
            i += 1
            continue
        if ch == '"':
            value, i = _awk_string(program, i + 1)
            tokens.append(_Token("string", '"', value))
            prev = "string"
            continue
        if ch == "/" and prev in _AWK_REGEX_AFTER:
            i = _awk_regex_end(program, i + 1)
            tokens.append(_Token("regex", ""))
            prev = "regex"
            continue
        if ch.isalpha() or ch == "_":
            j = i
            while j < n and (program[j].isalnum() or program[j] == "_"):
                j += 1
            word = program[i:j]
            tokens.append(_Token("name", word))
            prev = word if word in _AWK_KEYWORDS else "name"
            i = j
            continue
        if ch.isdigit() or ch == "." and program[i + 1 : i + 2].isdigit():
            j = i
            while j < n and (
                program[j].isalnum() or program[j] == "." or program[j] in "+-" and program[j - 1] in "eE"
            ):
                j += 1
            tokens.append(_Token("number", program[i:j]))
            prev = "number"
            i = j
            continue
        for op in _AWK_OPERATORS:
            if program.startswith(op, i):
                break
        else:
            raise Refused(f"awk: character {ch!r} is not modelled")
        if op == "(":
            last = tokens[-1].text if tokens else ""
            parens.append(last in ("if", "while", "for"))
        if op == ")":
            if not parens:
                raise Refused("awk: unbalanced parentheses")
            tokens.append(_Token("op", ")"))
            prev = "ctrl)" if parens.pop() else ")"
            i += 1
            continue
        tokens.append(_Token("op", op))
        prev = op
        i += len(op)
    return tokens


def _awk_string(program: str, i: int) -> tuple[str, int]:
    out: list[str] = []
    while i < len(program):
        ch = program[i]
        if ch == '"':
            return "".join(out), i + 1
        if ch == "\n":
            raise Refused("awk: a newline inside a string")
        if ch == "\\":
            nxt = program[i + 1 : i + 2]
            if nxt in _AWK_ESCAPES:
                out.append(_AWK_ESCAPES[nxt])
                i += 2
                continue
            if nxt == "\n":
                i += 2
                continue
            raise Refused(f"awk: string escape \\{nxt} is not modelled")
        out.append(ch)
        i += 1
    raise Refused("awk: an unterminated string")


def _awk_regex_end(program: str, i: int) -> int:
    bracket = False
    while i < len(program):
        ch = program[i]
        if ch == "\\":
            i += 2
            continue
        if ch == "\n":
            raise Refused("awk: a newline inside a regular expression")
        if bracket:
            if ch == "]":
                bracket = False
        elif ch == "[":
            bracket = True
            if program[i + 1 : i + 2] == "^":
                i += 1
            if program[i + 1 : i + 2] == "]":
                i += 1
        elif ch == "/":
            return i + 1
        i += 1
    raise Refused("awk: an unterminated regular expression")


_AWK_END = frozenset({";", "\n", "}"})


def read_awk(program: str) -> Reading:
    """A POSIX awk (or gawk) program. Files it names in literal strings after `>`, `>>`, `<` of
    getline become writes, appends and reads; `system("...")`, `print | "..."` and
    `"..." | getline` run that text with sh. A redirection or command that is not one literal
    string is unseen, and a command we cannot see is refused."""
    out = Reading()
    tokens = _awk_tokens(program)
    n = len(tokens)
    for i, tok in enumerate(tokens):
        if tok.kind == "op" and tok.text == "@" or tok.kind == "name" and tok.text in _AWK_FORBIDDEN:
            raise Refused(_AWK_FORBIDDEN.get(tok.text, "awk @ forms are not modelled"))
        if tok.kind == "name" and tok.text == "system":
            if (
                i + 3 < n
                and tokens[i + 1].text == "("
                and tokens[i + 2].kind == "string"
                and tokens[i + 3].text == ")"
            ):
                out.runs.append(tokens[i + 2].value)
            else:
                raise Refused("awk system() runs a command we cannot see")
        elif tok.kind == "name" and tok.text == "getline":
            if i > 0 and tokens[i - 1].text in ("|", "|&"):
                command = tokens[i - 2] if i > 1 else None
                before = tokens[i - 3].text if i > 2 else ""
                starts = ("(", ";", "{", "\n", "}", "")
                if command is None or command.kind != "string" or before not in starts:
                    raise Refused("awk: a command piped into getline that we cannot see")
                out.runs.append(command.value)
                continue
            j = i + 1
            if j < n and tokens[j].kind == "name" and tokens[j].text not in _AWK_KEYWORDS:
                j += 1
                while j < n and tokens[j].text == "[":  # an array element: skip its subscript
                    depth = 0
                    while j < n:
                        depth += {"[": 1, "]": -1}.get(tokens[j].text, 0)
                        j += 1
                        if depth == 0:
                            break
            if j < n and tokens[j].text == "<":
                target = tokens[j + 1] if j + 1 < n else None
                if (
                    target is not None
                    and target.kind == "string"
                    and (j + 2 >= n or tokens[j + 2].text in _AWK_END | {")"})
                ):
                    if target.value.startswith("/inet"):
                        raise Refused("awk: gawk opens a network connection for /inet paths")
                    if target.value != "-":
                        out.reads.append(target.value)
                else:
                    out.unseen_reads += 1
        elif tok.kind == "name" and tok.text in ("print", "printf"):
            _awk_print(tokens, i + 1, out)
        elif tok.kind == "op" and tok.text in ("|", "|&"):
            if i + 1 < n and tokens[i + 1].text == "getline":
                continue  # handled at the getline
            if not _awk_in_print(tokens, i):
                raise Refused("awk: a pipe outside print and getline")
    return out


def _awk_print(tokens: list[_Token], start: int, out: Reading) -> None:
    """Find the redirection of one print statement: the first `>`, `>>`, `|` or `|&` outside
    parentheses and brackets, before the statement ends."""
    depth = 0
    i = start
    while i < len(tokens):
        tok = tokens[i]
        if tok.text in ("(", "["):
            depth += 1
        elif tok.text in (")", "]"):
            if depth == 0:
                return  # the print was inside parentheses: `if (x) print`... ends here
            depth -= 1
        elif depth == 0 and tok.text in _AWK_END:
            return
        elif depth == 0 and tok.kind == "op" and tok.text in (">", ">>", "|", "|&"):
            target = tokens[i + 1 : i + 2]
            alone = i + 2 >= len(tokens) or tokens[i + 2].text in _AWK_END
            literal = target[0].value if target and target[0].kind == "string" and alone else None
            if tok.text in ("|", "|&"):
                if literal is None:
                    raise Refused("awk prints to a command we cannot see")
                out.runs.append(literal)
            elif literal is None:
                out.unseen_writes += 1
            elif literal.startswith("/inet"):
                raise Refused("awk: gawk opens a network connection for /inet paths")
            elif literal not in ("/dev/stdout", "/dev/stderr", "-"):
                (out.appends if tok.text == ">>" else out.writes).append(literal)
            return
        i += 1


def _awk_in_print(tokens: list[_Token], index: int) -> bool:
    """Whether the pipe at `index` is the redirection of a print statement."""
    depth = 0
    i = index - 1
    while i >= 0:
        tok = tokens[i]
        if tok.text in (")", "]"):
            depth += 1
        elif tok.text in ("(", "["):
            if depth == 0:
                return False
            depth -= 1
        elif depth == 0 and tok.kind == "name" and tok.text in ("print", "printf"):
            return True
        elif depth == 0 and tok.text in _AWK_END:
            return False
        i -= 1
    return False
