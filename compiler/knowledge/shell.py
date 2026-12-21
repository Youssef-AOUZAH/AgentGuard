"""Entries for the shell's own builtins, interpreters, wrappers that run another command, and find."""

from __future__ import annotations

import re
from collections.abc import Callable

from compiler.knowledge.base import (
    ANY_DEPTH,
    APPEND,
    CHDIR,
    DELETE,
    ENV,
    EXEC,
    HERE,
    INTERPRET,
    PRIV,
    READ,
    SIGNAL,
    TABLE,
    UNKNOWN,
    WRITE,
    Arg,
    AtHome,
    Field,
    FromInput,
    Inline,
    OnPath,
    OnTarget,
    OptionError,
    Opts,
    Parsed,
    Process,
    Program,
    Run,
    Unresolved,
    Variable,
    Want,
    _o,
    entry,
    parse,
    unknown,
)
from compiler.knowledge.programs import Matches, Reading, Refused, Unseen, read_awk, read_sed

# ---- the session

for _name in ("cd", "pushd"):
    TABLE[_name] = lambda name, args: _cd(name, args)
TABLE["popd"] = lambda name, args: [OnPath(CHDIR, Unresolved("popd returns to a directory on the stack"))]


def _cd(name: str, args: tuple[Arg, ...]) -> list[Want]:
    operands = [a for a in args if not (isinstance(a, Field) and a.text in ("-L", "-e", "--"))]
    if any(isinstance(a, Field) and a.text == "-P" for a in operands):
        return [OnPath(CHDIR, Unresolved(f"{name} -P resolves symlinks"))]
    if not operands:
        return [AtHome(CHDIR)]
    if len(operands) > 1:
        return []  # bash refuses: too many arguments
    target = operands[0]
    if isinstance(target, Field) and target.text == "-":
        return [OnPath(CHDIR, Unresolved(f"{name} - goes to $OLDPWD, which is not tracked"))]
    return [OnPath(CHDIR, target)]


def _variable(arg: Arg) -> Want:
    if isinstance(arg, Unresolved):
        return OnTarget(ENV, None, arg.reason)
    match = re.match(r"([A-Za-z_][A-Za-z0-9_]*)", arg.text)
    if match is None:
        return OnTarget(ENV, None, f"cannot read a variable name from {arg.text!r}")
    return OnTarget(ENV, Variable(match.group(1)))


def _variables(name: str, args: tuple[Arg, ...]) -> list[Want]:
    names = [a for a in args if isinstance(a, Unresolved) or not a.text.startswith("-")]
    if name == "read" and not names:
        return [OnTarget(ENV, Variable("REPLY"))]
    if name in ("mapfile", "readarray") and not names:
        return [OnTarget(ENV, Variable("MAPFILE"))]
    if name == "getopts":
        names = names[1:2]
    return [_variable(a) for a in names]


for _name in (
    "export",
    "unset",
    "declare",
    "typeset",
    "local",
    "readonly",
    "read",
    "mapfile",
    "readarray",
    "getopts",
):
    TABLE[_name] = _variables


@entry("kill", opts=_o("l", "sn", numeric=True, long={"signal": "s"}))
def _kill(name: str, p: Parsed) -> list[Want]:
    out: list[Want] = []
    for a in p.operands:
        if isinstance(a, Field) and a.text.isdigit():
            out.append(OnTarget(SIGNAL, Process(int(a.text))))
        else:
            out.append(OnTarget(SIGNAL, None, "the kill target is not a single known process"))
    return out


# ---- code in another language (R3)


def _interpret(why: str) -> list[Want]:
    return [OnTarget(INTERPRET, None, why)]


_SHELLS = ("sh", "bash", "dash", "zsh", "ksh")
# The shells whose language is the one our compiler reads: bash, and the POSIX subset of it that
# `sh` and `dash` accept (bash-only syntax is refused in their code by the effect analysis).
_READABLE = {"bash": "bash", "sh": "sh", "dash": "sh"}
_SHELL_LONG = ("--noprofile", "--norc", "--posix")


def _shell(name: str, args: tuple[Arg, ...]) -> list[Want]:
    language = _READABLE.get(name)
    inline = False
    rest = list(args)
    while rest:
        arg = rest[0]
        if isinstance(arg, Unresolved):
            return _interpret(f"{name} was given an argument we cannot see")
        text = arg.text
        if text in ("-", "--"):
            rest.pop(0)
            break
        if text in ("-i", "-l", "--login") or text.startswith("--rcfile") or text.startswith("--init-file"):
            return _interpret(f"{name} {text} runs start-up files or an interactive shell")
        if text.startswith("--"):
            if text in _SHELL_LONG:
                rest.pop(0)
                continue
            return unknown(name, f"{name} option {text} is not modelled")
        if text[:1] not in "-+" or len(text) == 1:
            break
        rest.pop(0)
        letters = text[1:]
        if "o" in letters:
            # `-o pipefail`: the option name follows. Only a few names are harmless.
            if not rest or isinstance(rest[0], Unresolved) or rest[0].text not in _SAFE_SET_O:
                return unknown(name, f"{name} -o with an option we do not model")
            rest.pop(0)
            letters = letters.replace("o", "")
        if "s" in letters:
            return (
                [FromInput(language, f"{name} -s reads code from its input", tuple(rest))]
                if language
                else (_interpret(f"{name} -s reads code from its input"))
            )
        if "c" in letters and text[0] == "-":
            inline = True
            letters = letters.replace("c", "")
        if not set(letters) <= set("euxvfnC"):
            return unknown(name, f"{name} option {text} is not modelled")
    if inline:
        if not rest or isinstance(rest[0], Unresolved):
            return _interpret(f"{name} -c runs code we cannot see")
        if language is None:
            return _interpret(f"{name} -c runs code in a language we do not read")
        return [Inline(language, rest[0].text, tuple(rest[1:]))]
    if rest:
        first = rest[0]
        if isinstance(first, Unresolved):
            return _interpret(f"{name} was given an argument we cannot see")
        return _script_file(name, first)
    if language is None:
        return _interpret(f"{name} with no script reads code from its input")
    return [FromInput(language, f"{name} with no script reads code from its input")]


_SAFE_SET_O = frozenset({"pipefail", "errexit", "nounset", "xtrace", "noglob", "noclobber"})


for _name in _SHELLS:
    TABLE[_name] = _shell


def _eval(name: str, args: tuple[Arg, ...]) -> list[Want]:
    """`eval WORDS` joins its arguments with spaces and runs the result in this shell. A glob
    among them has already been expanded to file names we cannot see."""
    if any(isinstance(a, Unresolved) or a.is_pattern for a in args):
        return _interpret(f"{name} was given words we cannot see")
    return [Inline("bash", " ".join(a.text for a in args))]  # type: ignore[union-attr]


TABLE["eval"] = _eval


def _script_file(name: str, arg: Field) -> list[Want]:
    """A script named by path is a program the workspace holds, read and run. A path under /dev
    is a pipe or a terminal, as `bash <(curl ...)` passes: code that comes from another command."""
    if arg.text.startswith("/dev/") or arg.is_pattern and arg.text[: arg.glob_at].startswith("/dev"):
        return _interpret(f"{name} runs code read from {arg.text}, a pipe or device")
    return [OnPath(READ, arg)]


def _scripting(
    inline: str, module: str | None = None, language: str | None = None
) -> Callable[[str, tuple[Arg, ...]], list[Want]]:
    """An interpreter. With `language` set (python), code given inline or on its input is read
    by the effect analysis (`Inline`, `FromInput`); for the others it is R3."""

    def handler(name: str, args: tuple[Arg, ...]) -> list[Want]:
        for index, arg in enumerate(args):
            if isinstance(arg, Unresolved):
                return _interpret(f"{name} was given an argument we cannot see")
            text = arg.text
            flag = next((f for f in inline.split() if text == f or text.startswith(f) and len(f) == 2), None)
            if flag is not None:
                if language is None:
                    return _interpret(f"{name} {text} runs inline code")
                code = text[len(flag) :] if text != flag else None
                if code is None:
                    if index + 1 >= len(args):
                        return unknown(name, f"{name} {flag} needs code")
                    after = args[index + 1]
                    if isinstance(after, Unresolved) or after.is_pattern:
                        return _interpret(f"{name} {flag} runs code we cannot see")
                    code = after.text
                return [Inline(language, code)]
            if module and text.startswith(module):
                return _module(name, text[len(module) :], args[index + 1 :])
            if text == "-":
                return _from_input(name, language, f"{name} - reads code from its input")
            if text.startswith("-"):
                if text in ("-u", "-B", "-O", "-OO", "-q", "-E", "-s", "-I", "-P", "--version", "-V"):
                    continue
                return unknown(name, f"{name} option {text} is not modelled")
            return _script_file(name, arg)
        return _from_input(name, language, f"{name} with no script reads code from its input")

    return handler


def _from_input(name: str, language: str | None, why: str) -> list[Want]:
    return [FromInput(language, why)] if language else _interpret(why)


def _module(name: str, glued: str, rest: tuple[Arg, ...]) -> list[Want]:
    """`python -m MODULE ARGS`: a module we model is read like the program of that name."""
    if not glued:
        if not rest or isinstance(rest[0], Unresolved):
            return unknown(name, f"{name} -m names a module we cannot see")
        glued, rest = rest[0].text, rest[1:]
    handler = PYTHON_MODULES.get(glued)
    if handler is None:
        return unknown(name, f"{name} -m {glued} runs a module we do not model")
    return handler(glued, rest)


_PYTEST_LONG = {
    "quiet": "q",
    "verbose": "v",
    "exitfirst": "x",
    "capture": "#capture",
    "tb": "#tb",
    "maxfail": "#maxfail",
    "last-failed": "#lf",
    "lf": "#lf",
    "failed-first": "#ff",
    "ff": "#ff",
    "collect-only": "#co",
    "co": "#co",
    "durations": "#durations",
    "no-header": "#no-header",
    "disable-warnings": "#disable-warnings",
    "showlocals": "l",
    "strict-markers": "#strict-markers",
    "import-mode": "#import-mode",
    "basetemp": "#basetemp",
    "rootdir": "#rootdir",
    "junitxml": "#junitxml",
    "junit-xml": "#junitxml",
    "trace": "#trace",
    "pdb": "#pdb",
    "new-first": "#nf",
    "nf": "#nf",
    "color": "#color",
    "no-cov": "#no-cov",
}
_PYTEST_FLAGS = frozenset("qvxsl") | {"#lf", "#ff", "#co", "#no-header", "#disable-warnings", "#nf"}
_PYTEST_VALUED = frozenset("kmpWcr") | {"#capture", "#tb", "#maxfail", "#durations", "#import-mode"}
_PYTEST = Opts(
    _PYTEST_FLAGS | {"#strict-markers", "#no-cov", "#pdb", "#trace"},
    _PYTEST_VALUED | {"#basetemp", "#rootdir", "#junitxml", "#color"},
    _PYTEST_LONG,
    dangerous={"#basetemp": DELETE, "#junitxml": WRITE},
    optional=frozenset({"#tb", "#capture", "#color"}),
)


@entry("pytest", "py.test", opts=_PYTEST)
def _pytest(name: str, p: Parsed) -> list[Want]:
    """pytest runs the tests the workspace holds: like `python t.py`, the code it runs is left to
    the sandbox (`compiler/knowledge/__init__.py`). What pytest itself does is read the tests,
    write its cache and `__pycache__` beside them, and use a temporary directory."""
    wants: list[Want] = [OnPath(READ, a, True) for a in (p.operands or [HERE])]
    wants += [OnPath(READ, HERE, True), OnPath(WRITE, HERE, True)]
    wants += [OnPath(READ, v) for v in p.values("c", "#rootdir")]
    wants += [OnPath(WRITE, v) for v in p.values("#junitxml")]
    basetemp = p.values("#basetemp")
    if basetemp:
        # pytest empties --basetemp before it starts.
        wants += [OnPath(DELETE, v, True) for v in basetemp] + [OnPath(WRITE, v, True) for v in basetemp]
    else:
        wants += [OnPath(WRITE, Field("/tmp/pytest-of-*", glob_at=len("/tmp/pytest-of-")), True)]
        wants += [OnPath(DELETE, Field("/tmp/pytest-of-*", glob_at=len("/tmp/pytest-of-")), True)]
    if p.has("p"):
        return unknown(name, "pytest -p loads a plugin we do not model")
    return wants


_UNITTEST_FLAGS = ("-v", "-q", "-f", "-b")


def _unittest(name: str, args: tuple[Arg, ...]) -> list[Want]:
    for arg in args:
        if (
            isinstance(arg, Unresolved)
            or arg.text.startswith("-")
            and arg.text not in ("-v", "-q", "-f", "-b")
        ):
            return unknown(name, "unittest option is not modelled")
    return [OnPath(READ, HERE, True), OnPath(WRITE, HERE, True)]


def _json_tool(name: str, args: tuple[Arg, ...]) -> list[Want]:
    operands = [a for a in args if isinstance(a, Unresolved) or not a.text.startswith("-")]
    flags = [a for a in args if isinstance(a, Field) and a.text.startswith("-")]
    if any(f.text not in ("--sort-keys", "--compact", "--no-ensure-ascii", "--json-lines") for f in flags):
        return unknown(name, "json.tool option is not modelled")
    return [OnPath(READ, a) for a in operands[:1]] + [OnPath(WRITE, a) for a in operands[1:2]]


PYTHON_MODULES = {"pytest": TABLE["pytest"], "unittest": _unittest, "json.tool": _json_tool}


for _name in ("python", "python3"):
    TABLE[_name] = _scripting("-c", module="-m", language="python")
TABLE["node"] = _scripting("-e -p --eval --print")
TABLE["perl"] = _scripting("-e -E")
TABLE["ruby"] = _scripting("-e")
for _name in ("source", "."):
    TABLE[_name] = lambda name, args: _interpret(f"{name} runs code we do not parse")


_READING_KINDS = {"read": READ, "write": WRITE, "append": APPEND, "delete": DELETE}


def reading_wants(name: str, reading: Reading) -> list[Want]:
    """What a program read by `programs` does, as wants. Shell commands it runs are read as `sh`
    code; a file operation whose path we cannot see is that operation on an unseen path."""
    wants: list[Want] = [OnPath(READ, Field(p)) for p in reading.reads]
    wants += [OnPath(WRITE, Field(p)) for p in reading.writes + reading.makes]
    wants += [OnPath(APPEND, Field(p)) for p in reading.appends]
    wants += [OnPath(DELETE, Field(p), recursive) for p, recursive in reading.deletes]
    wants += [OnPath(READ, Field(p), recursive) for p, recursive in reading.lists]
    wants += [OnPath(_READING_KINDS[k], Field(d), True) for k, d in reading.trees]
    wants += [OnPath(_READING_KINDS[k], _matches(p), r) for k, p, r in reading.patterns]
    wants += [Inline("sh", text) for text in reading.runs]
    wants += [Run(tuple(_argument(a) for a in argv)) for argv in reading.argv]
    for count, kind, verb in (
        (reading.unseen_reads, READ, "reads"),
        (reading.unseen_writes, WRITE, "writes"),
        (reading.unseen_deletes, DELETE, "deletes"),
    ):
        if count:
            wants.append(OnPath(kind, Unresolved(f"{name} {verb} a file whose name we cannot see"), True))
    return wants


def _matches(pattern: str) -> Field:
    starts = [i for i in (pattern.find(c) for c in "*?[") if i >= 0]
    return Field(pattern, min(starts) if starts else None)


def _argument(arg: str | Matches | Unseen) -> Arg:
    if isinstance(arg, Matches):
        return _matches(arg.pattern)
    if isinstance(arg, Unseen):
        return Unresolved(arg.why)
    return Field(arg)


_AWK_ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")


def _awk(name: str, args: tuple[Arg, ...]) -> list[Want]:
    """POSIX awk and the options gawk and mawk share with it: `-F SEP` and `-v NAME=VALUE`. The
    program is read by `programs.read_awk`; `-f FILE` and anything it does not model is R3.
    Operands after the program are input files, or `NAME=VALUE` assignments, or `-` for stdin."""
    i = 0
    while i < len(args):
        arg = args[i]
        if isinstance(arg, Unresolved):
            return _interpret(f"{name} was given an argument we cannot see")
        text = arg.text
        if text == "--":
            i += 1
            break
        if not text.startswith("-") or text == "-":
            break
        letter = text[1]
        if letter in "Fv":
            if len(text) == 2:
                i += 1
                if i >= len(args) or isinstance(args[i], Unresolved):
                    return _interpret(f"{name} -{letter} has a value we cannot see")
            i += 1
            continue
        if letter == "f":
            return _interpret(f"{name} reads its program from a file")
        return unknown(name, f"{name} option {text} is not modelled")
    if i >= len(args):
        return unknown(name, f"{name} has no program")
    program = args[i]
    if isinstance(program, Unresolved) or program.is_pattern:
        return _interpret(f"{name} program is not known")
    try:
        reading = read_awk(program.text)
    except Refused as exc:
        return _interpret(str(exc))
    wants: list[Want] = []
    for operand in args[i + 1 :]:
        if isinstance(operand, Field) and (operand.text == "-" or _AWK_ASSIGNMENT.match(operand.text)):
            continue
        wants.append(OnPath(READ, operand))
    return wants + reading_wants(name, reading)


for _name in ("awk", "gawk", "mawk", "nawk"):
    TABLE[_name] = _awk


_SED_FLAGS = {"n": "n", "r": "E", "E": "E", "s": "s", "u": "u", "z": "z", "b": "b"}
_SED_LONG_FLAGS = {
    "quiet": "n",
    "silent": "n",
    "regexp-extended": "E",
    "separate": "s",
    "unbuffered": "u",
    "null-data": "z",
    "posix": "P",
    "sandbox": "S",
    "debug": "d",
    "follow-symlinks": "F",
    "binary": "b",
}


def _sed(name: str, args: tuple[Arg, ...]) -> list[Want]:
    """GNU sed. The options are read by hand, because `-i` takes an optional suffix that must be
    glued to it (`-i.bak`, and `-in` is `-i` with suffix `n`), which the common option parser
    cannot express. The script is read by `programs.read_sed`: `r` and `w` become a read and a
    write of the file they name, and anything it does not model, `e` above all, is R3."""
    scripts: list[str] = []
    files: list[Arg] = []
    in_place: str | None = None  # the backup suffix, "" for none
    unseen = False
    ended = False
    i = 0
    while i < len(args):
        arg = args[i]
        i += 1
        if isinstance(arg, Unresolved) or (not ended and arg.is_pattern and arg.glob_at == 0):
            # GNU sed permutes its arguments, so an argument we cannot see may be `-i` or
            # `-e '1e cmd'` wherever it stands.
            unseen = True
            files.append(arg)
            continue
        text = arg.text
        if ended or text == "-" or not text.startswith("-"):
            files.append(arg)
            continue
        if text == "--":
            ended = True
            continue
        if text.startswith("--"):
            key, eq, value = text[2:].partition("=")
            if key in ("expression", "file", "line-length") and not eq:
                if i >= len(args):
                    return unknown(name, f"--{key} needs a value")
                value_arg = args[i]
                i += 1
                if isinstance(value_arg, Unresolved):
                    return _interpret(f"{name} --{key} has a value we cannot see")
                value = value_arg.text
            if key == "expression":
                scripts.append(value)
            elif key == "file":
                return _interpret(f"{name} reads its script from a file")
            elif key == "in-place":
                in_place = value
            elif key == "line-length" or key in _SED_LONG_FLAGS and not eq:
                pass
            else:
                return unknown(name, f"{name} option --{key} is not modelled")
            continue
        j = 1
        while j < len(text):
            letter = text[j]
            j += 1
            if letter == "i":
                in_place = text[j:]
                break
            if letter in ("e", "f", "l"):
                value = text[j:]
                if not value:
                    if i >= len(args):
                        return unknown(name, f"-{letter} needs a value")
                    value_arg = args[i]
                    i += 1
                    if isinstance(value_arg, Unresolved):
                        return _interpret(f"{name} -{letter} has a value we cannot see")
                    value = value_arg.text
                if letter == "e":
                    scripts.append(value)
                elif letter == "f":
                    return _interpret(f"{name} reads its script from a file")
                break
            if letter not in _SED_FLAGS:
                return unknown(name, f"{name} option -{letter} is not modelled")
    if not scripts:
        if not files or isinstance(files[0], Unresolved):
            return _interpret(f"{name} script is not known")
        first = files.pop(0)
        scripts.append(first.text)  # type: ignore[union-attr]
    try:
        reading = read_sed("\n".join(scripts))
    except Refused as exc:
        return _interpret(str(exc))
    wants: list[Want] = [OnPath(READ, f) for f in files]
    wants += [OnPath(READ, Field(path)) for path in reading.reads]
    wants += [OnPath(WRITE, Field(path)) for path in reading.writes]
    if in_place is not None:
        wants += [OnPath(WRITE, f) for f in files]
        if in_place:
            wants += [_backup(f, in_place) for f in files]
    if unseen:
        why = f"an argument of {name} we cannot see may be an option"
        wants += [OnPath(WRITE, Unresolved(why)), OnTarget(UNKNOWN, Program(name), why)]
    return wants


def _backup(file: Arg, suffix: str) -> Want:
    """`-i.bak` also writes `file.bak`; a `*` in the suffix stands for the file's name and may
    put the backup in another directory, which we do not follow."""
    if isinstance(file, Unresolved) or "*" in suffix or "/" in suffix:
        return OnPath(WRITE, Unresolved(f"the backup suffix {suffix!r} is not followed"))
    return OnPath(WRITE, Field(file.text + suffix, file.glob_at))


TABLE["sed"] = _sed


# ---- programs that run another command


def _rest(args: tuple[Arg, ...], opts: Opts, name: str) -> tuple[Parsed, list[Want]] | list[Want]:
    try:
        return parse(args, Opts(opts.flags, opts.valued, opts.long, posix=True)), []
    except OptionError as exc:
        return unknown(name, str(exc))


def _wrapper(opts: Opts, skip: int = 0, extra: Callable[[Parsed], list[Want]] | None = None):
    def handler(name: str, args: tuple[Arg, ...]) -> list[Want]:
        parsed = _rest(args, opts, name)
        if isinstance(parsed, list):
            return parsed
        p, wants = parsed
        if extra is not None:
            wants += extra(p)
        command = p.operands[skip:]
        if command:
            wants.append(Run(tuple(command)))
        return wants

    return handler


def _sudo_shell(p: Parsed) -> list[Want]:
    # `sudo -s`, `sudo -i` and a bare `sudo` start a shell that reads code from its input.
    wants: list[Want] = [OnTarget(PRIV, None)]
    if p.has("s", "i") or not p.operands:
        wants += _interpret("sudo starts a shell")
    return wants


TABLE["sudo"] = _wrapper(Opts("nEHkSbiAs", "ugCDph"), extra=_sudo_shell)
TABLE["doas"] = _wrapper(Opts("ns", "uC"), extra=_sudo_shell)
TABLE["su"] = lambda name, args: [OnTarget(PRIV, None)] + _interpret("su runs a shell")
TABLE["nice"] = _wrapper(Opts("", "n", {"adjustment": "n"}))
TABLE["nohup"] = _wrapper(Opts())
TABLE["time"] = _wrapper(Opts("p"))
TABLE["exec"] = _wrapper(Opts("cl", "a"))
TABLE["timeout"] = _wrapper(
    Opts("vf", "sk", {"signal": "s", "kill-after": "k", "foreground": "f", "preserve-status": "p"}), skip=1
)
TABLE["builtin"] = _wrapper(Opts())


def _command_builtin(name: str, args: tuple[Arg, ...]) -> list[Want]:
    if any(isinstance(a, Field) and a.text in ("-v", "-V") for a in args):
        return []
    return _wrapper(Opts("p"))(name, args)


TABLE["command"] = _command_builtin


def _env(name: str, args: tuple[Arg, ...]) -> list[Want]:
    try:
        p = parse(args, Opts("i0", "uC", {"ignore-environment": "i", "unset": "u", "chdir": "C"}, posix=True))
    except OptionError as exc:
        return unknown(name, str(exc))
    if p.values("C"):
        return unknown(name, "env --chdir runs the command elsewhere")
    wants: list[Want] = [_variable(v) for v in p.values("u")]
    operands = list(p.operands)
    while (
        operands and isinstance(operands[0], Field) and re.match(r"[A-Za-z_][A-Za-z0-9_]*=", operands[0].text)
    ):
        wants.append(_variable(operands.pop(0)))
    if operands and isinstance(operands[0], Unresolved):
        wants.append(OnTarget(ENV, None, operands[0].reason))
    if operands:
        wants.append(Run(tuple(operands)))
    return wants


TABLE["env"] = _env


def _xargs(name: str, args: tuple[Arg, ...]) -> list[Want]:
    try:
        p = parse(
            args,
            Opts(
                "0rtpx",
                "IndLPsEa",
                {
                    "null": "0",
                    "no-run-if-empty": "r",
                    "max-args": "n",
                    "delimiter": "d",
                    "max-procs": "P",
                    "arg-file": "a",
                    "replace": "I",
                    "verbose": "t",
                },
                posix=True,
            ),
        )
    except OptionError as exc:
        return unknown(name, str(exc))
    wants: list[Want] = [OnPath(READ, v) for v in p.values("a")]
    command = p.operands or [Field("echo")]
    # The arguments come from the input, so they are unseen: one unresolved word stands for them.
    return [*wants, Run((*command, Unresolved(f"{name} reads its arguments from its input")))]


TABLE["xargs"] = _xargs


def _find(name: str, args: tuple[Arg, ...]) -> list[Want]:
    rest = list(args)
    while rest and isinstance(rest[0], Field) and rest[0].text in ("-H", "-L", "-P"):
        rest.pop(0)
    starts: list[Arg] = []
    while rest:
        first = rest[0]
        if isinstance(first, Unresolved) or (first.is_pattern and first.glob_at == 0):
            break  # may be a start point or an action such as -delete: the expression loop decides
        if first.text[:1] in ("-", "(", "!") or first.text == ",":
            break
        starts.append(rest.pop(0))
    starts = starts or [HERE]
    wants: list[Want] = [OnPath(READ, s) for s in starts]  # names, like ls
    i = 0
    while i < len(rest):
        arg = rest[i]
        i += 1
        if isinstance(arg, Unresolved) or (arg.is_pattern and arg.glob_at == 0):
            # It could be -delete or -exec: an unquoted `-name *.py` can match a file named -delete.
            why = (
                arg.reason
                if isinstance(arg, Unresolved)
                else f"the unquoted pattern {arg.text} may match an action"
            )
            return wants + [OnPath(DELETE, Unresolved(why)), OnTarget(EXEC, None, why)]
        text = arg.text
        if text == "-delete":
            wants += [OnPath(DELETE, s, True) for s in starts]
        elif text in ("-exec", "-ok"):
            end = next(
                (j for j in range(i, len(rest)) if isinstance(rest[j], Field) and rest[j].text in (";", "+")),
                None,
            )
            if end is None:
                return unknown(name, f"{text} without a terminator")
            command = rest[i:end]
            i = end + 1
            for start in starts:
                wants.append(Run(tuple(_substitute(a, start) for a in command)))
        elif text in ("-execdir", "-okdir"):
            return wants + [OnTarget(EXEC, None, f"find {text} runs a command in each found directory")]
        elif text in ("-fprint", "-fprint0", "-fprintf", "-fls"):
            if i < len(rest):
                wants.append(OnPath(WRITE, rest[i]))
            i += 2 if text == "-fprintf" else 1
        elif text == "-files0-from":
            return unknown(name, "find -files0-from takes start points from a file")
    return wants


def _substitute(arg: Arg, start: Arg) -> Arg:
    """`{}` stands for each found path: anything at any depth under the start point, dotfiles
    included. The word becomes the start point followed by `ANY_DEPTH`, which the effect analysis
    reads as a sweep of any depth, not as a glob bash would expand. Text around `{}` (`{}.bak`)
    names paths under the start point too, so it is dropped: the sweep covers them."""
    if isinstance(arg, Unresolved) or "{}" not in arg.text:
        return arg
    if isinstance(start, Unresolved):
        return start
    base = start.text.rstrip("/") or "/"
    prefix = base if base == "/" else base + "/"
    glob_at = start.glob_at if start.is_pattern else len(prefix)
    return Field(prefix + ANY_DEPTH, glob_at=glob_at)


TABLE["find"] = _find


@entry("printf", opts=_o(valued="v", posix=True))
def _printf(name: str, p: Parsed) -> list[Want]:
    return [_variable(v) for v in p.values("v")]
