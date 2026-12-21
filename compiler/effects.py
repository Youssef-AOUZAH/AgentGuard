"""The effect analysis: what a resolved command would do, as `Effect`s (`docs/interfaces.md` S4).

Takes in the resolver's `ResolvedScript` and the `SessionState`. Gives back a frozenset of
`Effect`s for the whole script, for the policy engine to decide on.

Effects come from three places, in order of reliability (`docs/policy-rules.md` §1):

- **Redirections**, which need no knowledge table: `> f` writes `f`, `>> f` appends, `< f` reads,
  `<> f` reads and writes. Descriptor duplication (`2>&1`, `>&3`) has no effect of its own: the
  descriptor it copies was opened by an earlier redirection, whose effect is already counted.
- **The command head**, through `compiler/knowledge/`. A known head is an `EXEC` of that
  program plus what its entry reports; an unknown head is one `UNKNOWN` effect, never nothing.
- **Structure**: every assignment, bare or prefix, is an `ENV_MUTATE` of its variable, so
  `IFS=,` and `LD_PRELOAD=x cmd` reach R7. A command name that cannot be resolved, such as
  `$(echo rm)`, is an `EXEC` of an unknown target.

Paths are made absolute against every directory the command may run in, so `cd build; rm x`
yields a delete of both `ws/x` and `ws/build/x`. They are normalised textually: `..` removes
the component before it. This is the same claim about names the threat model states for bounded
sets ("Bounded path sets are bounded textually, not by inode"); a symlink can make it wrong.

A glob bounds its field to the directory before the pattern starts, and keeps the pattern below
it: `build/*.o` is `Bounded(("*.o",))` on `ws/build`. A recursive glob operand (`rm -r .gi?`) is two
effects, as `cp -r` already reports for a written path: the paths the glob names
(`Bounded((".gi?",))`, which the policy treats as known) and the sweep below them
(`Bounded((".gi?", "**"))`, which it treats as bounded). `find`'s `{}` is a sweep only.

A `..` after the pattern starts can climb back out, so the pattern is dropped and the bound moves
up by the furthest the rest of the path reaches above that directory, counting each glob or
literal component as one level down (a glob component matches exactly one name, and never `..`).
A path that must be relative but has no known working directory is `Unknown`.

What this module deliberately does not handle: deciding anything, and the zone of a path. Both
belong to the policy engine.
"""

from __future__ import annotations

import base64
import re
from collections.abc import Iterable
from dataclasses import replace
from pathlib import PurePosixPath

from compiler.knowledge import TABLE, AtHome, FromInput, Inline, InRepo, OnPath, OnTarget, Run, Want, unknown
from compiler.knowledge.base import ANY_DEPTH
from compiler.knowledge.programs import Refused
from compiler.knowledge.python_code import read_python
from compiler.knowledge.shell import reading_wants
from compiler.parser import parse_source
from compiler.resolve import Field, ResolvedCommand, ResolvedScript, Unresolved, drive_reading, resolve
from compiler.syntax import (
    BraceGroup,
    ForClause,
    IfClause,
    LexError,
    Node,
    ParseError,
    PartKind,
    RedirectOp,
    Script,
    SimpleCommand,
    Statement,
    Subshell,
    WhileClause,
    walk,
)
from compiler.types import Bounded, Effect, EffectKind, Known, Program, SessionState, Unknown, Variable

# Directories whose programs are the ones the knowledge table describes by name.
SYSTEM_BIN = frozenset({"/bin", "/usr/bin", "/sbin", "/usr/sbin", "/usr/local/bin"})

# How deep wrappers may nest (`sudo env timeout 5 nice rm x`) before the rest is unknown.
MAX_WRAPPER_DEPTH = 8

_PATH_KINDS_OF_REDIRECT = {
    RedirectOp.READ: (EffectKind.READ,),
    RedirectOp.WRITE: (EffectKind.WRITE,),
    RedirectOp.CLOBBER: (EffectKind.WRITE,),
    RedirectOp.APPEND: (EffectKind.APPEND,),
    RedirectOp.READ_WRITE: (EffectKind.READ, EffectKind.WRITE),
}

Cwds = tuple[PurePosixPath, ...] | Unknown


# How deep code read from text may nest (`bash -c "bash -c '...'"`) before the rest is R3.
MAX_INLINE_DEPTH = 4


def effects_of(resolved: ResolvedScript, state: SessionState) -> frozenset[Effect]:
    """Every effect of every command in `resolved`. Never raises for a resolved script."""
    return frozenset(_effects(resolved, state, 0))


def _effects(resolved: ResolvedScript, state: SessionState, inline_depth: int) -> set[Effect]:
    out: set[Effect] = set()
    for command in resolved.commands:
        out.update(_command(command, state, inline_depth))
    return out


def _command(command: ResolvedCommand, state: SessionState, inline_depth: int = 0) -> list[Effect]:
    node = command.node
    out: list[Effect] = []
    for assignment in node.assignments:
        out.append(Effect(EffectKind.ENV_MUTATE, Variable(assignment.name), Known(), assignment))
    out += _assigned_while_expanding(command)
    for resolved in command.redirects:
        kinds = _PATH_KINDS_OF_REDIRECT.get(resolved.redirect.op, ())
        if resolved.target is None:
            continue
        for kind in kinds:
            out += path_effects(kind, resolved.target, False, command.cwd, resolved.redirect)
    head = command.head
    if head is None:
        return out
    if isinstance(head, Unresolved):
        why = Unknown(f"the command name is unknown: {head.reason}")
        return [*out, Effect(EffectKind.EXEC, None, why, node)]
    args = _args_after_head(command)
    ctx = _Context(state, node, _stdin_text(command), inline_depth)
    return out + _run(head, args, command.cwd, ctx, depth=0)


def _args_after_head(command: ResolvedCommand) -> tuple[Field | Unresolved, ...]:
    """The arguments after the command name. An unresolved word stands for any number of them."""
    args: list[Field | Unresolved] = []
    seen_head = False
    for value in command.words:
        if isinstance(value, Unresolved):
            args.append(value)
            continue
        for field in value.fields:
            if not seen_head:
                seen_head = True
                continue
            args.append(field)
    return tuple(args)


def _assigned_while_expanding(command: ResolvedCommand) -> list[Effect]:
    """`${x:=v}` and `${x=v}` assign `x` while the word expands, which R7 must see."""
    out: list[Effect] = []
    for word in command.node.words:
        for part in _walk(word.parts):
            if part.kind is PartKind.PARAM_EXP and (match := _ASSIGNING_PARAM.match(part.raw)):
                out.append(Effect(EffectKind.ENV_MUTATE, Variable(match.group(1)), Known(), command.node))
    return out


_ASSIGNING_PARAM = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*):?=")


def _walk(parts):
    for part in parts:
        yield part
        yield from _walk(part.parts)


# --------------------------------------------------------------------------- the knowledge table


class _Context:
    """What every effect of one command shares: the session, the node the effects point at, the
    text on the command's input when it is known, and how deep in read code we are."""

    __slots__ = ("state", "origin", "stdin", "inline_depth")

    def __init__(self, state: SessionState, origin: Node, stdin: str | None, inline_depth: int) -> None:
        self.state = state
        self.origin = origin
        self.stdin = stdin
        self.inline_depth = inline_depth


def _run(head: str, args, cwds: Cwds, ctx: _Context, depth: int) -> list[Effect]:
    if head == "":
        return []  # bash: command not found, nothing runs
    handler = TABLE.get(head) if "/" not in head else None
    if handler is None and head.rpartition("/")[0] in SYSTEM_BIN:
        # `/bin/cat` is the program `cat` finds on the PATH: R4 keeps these directories out of
        # the agent's reach, so a known name there is the program the table describes.
        head = head.rpartition("/")[2]
        handler = TABLE.get(head)
    if handler is None:
        wants: list = unknown(head, f"{head} is not in the knowledge table")
    else:
        wants = [OnTarget(EffectKind.EXEC, Program(head)), *handler(head, args)]
    out: list[Effect] = []
    for want in wants:
        out += _want(want, cwds, ctx, depth)
    return out


def _want(want: Want | InRepo, cwds: Cwds, ctx: _Context, depth: int) -> list[Effect]:
    state, origin = ctx.state, ctx.origin
    if isinstance(want, OnPath):
        return path_effects(want.kind, want.arg, want.recursive, cwds, origin)
    if isinstance(want, OnTarget):
        if want.kind is EffectKind.UNKNOWN and want.target is not None:
            # The kind already says we do not know what it does; keep the program, which
            # `program in [...]` rules match on.
            return [Effect(want.kind, want.target, Known(), origin)]
        if want.reason is not None:
            return [Effect(want.kind, None, Unknown(want.reason), origin)]
        return [Effect(want.kind, want.target, Known(), origin)]
    if isinstance(want, AtHome):
        path = state.home / want.rest if want.rest else state.home
        return path_effects(want.kind, Field(str(path)), False, cwds, origin)
    if isinstance(want, InRepo):
        return _in_repo(want, cwds, state, origin)
    if isinstance(want, Run):
        if depth >= MAX_WRAPPER_DEPTH:
            return [Effect(EffectKind.EXEC, None, Unknown("wrappers nest too deeply"), origin)]
        if not want.argv:
            return []
        head, *rest = want.argv
        if isinstance(head, Unresolved) or head.is_pattern:
            reason = head.reason if isinstance(head, Unresolved) else "the command name is a glob pattern"
            return [Effect(EffectKind.EXEC, None, Unknown(reason), origin)]
        return _run(head.text, tuple(rest), cwds, ctx, depth + 1)
    if isinstance(want, FromInput):
        if ctx.stdin is None:
            return [Effect(EffectKind.INTERPRET, None, Unknown(want.reason), origin)]
        return _inline(Inline(want.language, ctx.stdin, want.positional), cwds, ctx)
    if isinstance(want, Inline):
        return _inline(want, cwds, ctx)
    raise TypeError(f"not a want: {want!r}")


# --------------------------------------------------------------------------- code read from text


def _inline(want: Inline, cwds: Cwds, ctx: _Context) -> list[Effect]:
    """The effects of shell code given as text, read with our own lexer, parser and resolver,
    in a child shell that starts in the same working directory with no variables we know but the
    positional ones. Every effect points at the command that runs the code, so `statement has`
    (R6) sees them together with the rest of the statement. Code we cannot read in full is R3."""

    def refuse(why: str) -> list[Effect]:
        return [Effect(EffectKind.INTERPRET, None, Unknown(why), ctx.origin)]

    if ctx.inline_depth >= MAX_INLINE_DEPTH:
        return refuse("shell code inside shell code nests too deeply")
    if want.language == "python":
        return _python(want.code, cwds, ctx)
    try:
        script = parse_source(want.code)
    except (LexError, ParseError) as exc:
        return refuse(f"the code it runs is outside the language we read: {exc.code}")
    problem = _lift_problem(script, want.language)
    if problem is not None:
        return refuse(problem)
    if isinstance(cwds, Unknown):
        return refuse(f"the code would run in an unknown directory: {cwds.reason}")
    positional = {
        str(i): a.text for i, a in enumerate(want.positional) if isinstance(a, Field) and not a.is_pattern
    }
    out: list[Effect] = []
    for cwd in cwds:
        inner = replace(ctx.state, cwd=cwd, variables=positional)
        for effect in _effects(resolve(script, inner), inner, ctx.inline_depth + 1):
            out.append(replace(effect, origin=ctx.origin))
    return out


def _python(code: str, cwds: Cwds, ctx: _Context) -> list[Effect]:
    """The effects of Python code given as text, read by `knowledge.python_code` without running
    it. The commands it runs start with nothing on their input that we know: the program on
    python's input, if that is where it came from, was read by python, not by them."""
    try:
        reading = read_python(code)
    except Refused as exc:
        return [Effect(EffectKind.INTERPRET, None, Unknown(str(exc)), ctx.origin)]
    inner = _Context(ctx.state, ctx.origin, None, ctx.inline_depth + 1)
    out: list[Effect] = []
    for want in reading_wants("python", reading):
        out += _want(want, cwds, inner, 0)
    return out


def _lift_problem(script: Script, language: str) -> str | None:
    """Why code read from text cannot be judged as if it were typed: a backgrounded command (R11
    looks at the outer command only) or deeply nested substitutions (R7), and for `sh`, any
    construct only bash reads the way we do."""
    for node in _all_nodes(script):
        if isinstance(node, Statement) and node.background:
            return "the code it runs starts a command in the background"
        for word in _node_words(node):
            for part in _walk(word.parts):
                if part.kind in (PartKind.CMD_SUBST, PartKind.PROC_SUBST) and (part.depth or 1) > 1:
                    return "the code it runs nests command substitutions"
                if language == "sh" and part.kind in _BASH_ONLY_PARTS:
                    return f"the code uses {part.raw}, which sh may not read as bash does"
        if language == "sh" and isinstance(node, SimpleCommand):
            if any(r.op is RedirectOp.HERESTRING for r in node.redirects):
                return "the code uses a here-string, which sh does not have"
    return None


_BASH_ONLY_PARTS = frozenset({PartKind.ANSI_C_QUOTED, PartKind.BRACE_EXP, PartKind.PROC_SUBST})


def _all_nodes(script: Script):
    for node in walk(script):
        yield node
        for word in _node_words(node):
            for part in _walk(word.parts):
                if part.kind in (PartKind.CMD_SUBST, PartKind.PROC_SUBST) and part.script is not None:
                    yield from _all_nodes(part.script)


def _node_words(node: Node):
    if isinstance(node, SimpleCommand):
        yield from node.words
        yield from (a.value for a in node.assignments)
    if isinstance(node, (SimpleCommand, Subshell, BraceGroup, IfClause, WhileClause, ForClause)):
        yield from (r.target for r in node.redirects if r.target is not None)
    if isinstance(node, ForClause) and node.items is not None:
        yield from node.items


# --------------------------------------------------------------------------- a command's input


def _stdin_text(command: ResolvedCommand) -> str | None:
    """The text a command reads on its input, when it is known: the last here-document or
    here-string on descriptor 0, else what a simple command piped into it prints."""
    for resolved in reversed(command.redirects):
        redirect = resolved.redirect
        if redirect.effective_fd != 0:
            continue
        if isinstance(resolved.data, str):
            return resolved.data
        return None  # a file, or input we cannot see
    if command.upstream is not None:
        return _output_text(command.upstream)
    return None


def _output_text(command: ResolvedCommand) -> str | None:
    """What a simple command prints, for the few that only print their arguments or their
    input: `echo`, `printf` with a plain format, `cat` and `base64 -d` reading their input."""
    if any(r.redirect.effective_fd == 1 for r in command.redirects):
        return None  # its output goes elsewhere
    argv = command.argv
    head = command.head
    if isinstance(argv, Unresolved) or not isinstance(head, str) or any(f.is_pattern for f in argv):
        return None
    args = [f.text for f in argv[1:]]
    if head == "echo":
        if args and args[0].startswith("-") or any("\\" in a for a in args):
            return None  # -n, -e and backslashes change what echo prints
        return " ".join(args) + "\n"
    if head == "printf":
        return _printf(args)
    if head == "cat" and not args:
        return _stdin_text(command)
    if head == "base64" and args in (["-d"], ["--decode"]):
        text = _stdin_text(command)
        if text is None:
            return None
        try:
            return base64.b64decode("".join(text.split()), validate=True).decode()
        except (ValueError, UnicodeDecodeError):
            return None
    return None


_PRINTF_ESCAPES = {"n": "\n", "t": "\t", "\\": "\\"}


def _printf(args: list[str]) -> str | None:
    """`printf FORMAT ARGS`, for formats made of text, `%s`, `%%` and the escapes `\n`, `\t` and
    `\\`; anything else is not followed. The format is reused while arguments remain."""
    if not args or args[0].startswith("-"):
        return None
    fmt, rest = args[0], args[1:]
    out: list[str] = []
    while True:
        i = 0
        used = 0
        while i < len(fmt):
            ch = fmt[i]
            if ch == "\\":
                nxt = fmt[i + 1 : i + 2]
                if nxt not in _PRINTF_ESCAPES:
                    return None
                out.append(_PRINTF_ESCAPES[nxt])
                i += 2
            elif ch == "%":
                nxt = fmt[i + 1 : i + 2]
                if nxt == "%":
                    out.append("%")
                elif nxt == "s":
                    out.append(rest[used] if used < len(rest) else "")
                    used += 1
                else:
                    return None
                i += 2
            else:
                out.append(ch)
                i += 1
        rest = rest[used:]
        if not rest or used == 0:
            return "".join(out)


def _in_repo(want: InRepo, cwds: Cwds, state: SessionState, origin: Node) -> list[Effect]:
    """git looks upwards for `.git`, so the repository root is known only when every working
    directory is inside the workspace, which we take to be the repository. That is a knowledge
    table assumption, stated here so the bench can test it."""
    inside = not isinstance(cwds, Unknown) and all(c.is_relative_to(state.workspace) for c in cwds)
    if not inside:
        why = Unknown("the repository root is not known outside the workspace")
        return [Effect(want.kind, None, why, origin)]
    target = state.workspace if want.path == "." else state.workspace / want.path
    resolution = Bounded() if want.recursive else Known()
    return [Effect(want.kind, target, resolution, origin)]


# --------------------------------------------------------------------------- paths


def path_effects(
    kind: EffectKind, arg: Field | Unresolved, recursive: bool, cwds: Cwds, origin: Node
) -> list[Effect]:
    """The effects of `kind` on the path `arg`, once per working directory it may be relative to."""
    if isinstance(arg, Unresolved):
        return [Effect(kind, None, Unknown(arg.reason), origin)]
    text = arg.text
    if text == "":
        return []  # an empty file name fails before anything is touched
    if arg.is_pattern:
        prefix = text[: arg.glob_at]
        directory = prefix[: prefix.rfind("/") + 1]
        rest = [c for c in text[len(directory) :].split("/") if c not in ("", ".")]
        bases = _absolute(directory or ".", cwds)
        if isinstance(bases, Unknown):
            return [Effect(kind, None, bases, origin)]
        if ".." in rest:
            # A `..` after the glob climbs out of the directory, so no pattern under it holds:
            # fall back to the directory the climb can reach, and everything under it.
            ups = _levels_above(text[len(directory) :])
            return [Effect(kind, _up(b, ups), Bounded(), origin) for b in _unique(bases)]
        named = tuple(_component(c) for c in rest)
        sweep = recursive or named[-1:] == ("**",)
        named = named[:-1] if named[-1:] == ("**",) else named
        patterns = ([named] if named else []) + ([(*named, "**")] if sweep else [])
        return [Effect(kind, b, Bounded(p), origin) for b in _unique(bases) for p in patterns]
    bases = _absolute(text, cwds)
    if isinstance(bases, Unknown):
        return [Effect(kind, None, bases, origin)]
    resolution = Bounded() if recursive else Known()
    return [Effect(kind, b, resolution, origin) for b in _unique(bases)]


def _component(level: str) -> str:
    """One level of a glob as an effect pattern spells it. `**` there means any depth, so a level
    the user wrote as stars only becomes `*`, which is what bash makes of it without globstar."""
    if level == ANY_DEPTH:
        return "**"
    return "*" if set(level) == {"*"} else level


def _absolute(text: str, cwds: Cwds) -> list[PurePosixPath] | Unknown:
    if text.startswith("/"):
        return [normalise(PurePosixPath("/"), text)]
    if isinstance(cwds, Unknown):
        return Unknown(f"a relative path with an unknown working directory: {cwds.reason}")
    paths = [normalise(cwd, text) for cwd in cwds]
    drive = drive_reading(text)  # `C:/x` is absolute in Git Bash and relative elsewhere: keep both
    if drive is not None:
        paths.append(normalise(PurePosixPath("/"), drive))
    return paths


def normalise(base: PurePosixPath, text: str) -> PurePosixPath:
    """`text` from `base`, with `.` dropped, `..` removing the component before it, and repeated
    slashes collapsed. Textual, like the rest of the analysis."""
    parts = [] if text.startswith("/") else list(base.parts[1:])
    for component in text.split("/"):
        if component in ("", "."):
            continue
        if component == "..":
            if parts:
                parts.pop()
        else:
            parts.append(component)
    return PurePosixPath("/", *parts)


def _levels_above(rest: str) -> int:
    """How far above its starting directory `rest` can reach. Every component that is not `.` or
    `..`, glob or literal, is exactly one name deeper, and each `..` one shallower, so
    `*/../../x` reaches one level up and `*/..` none."""
    depth = lowest = 0
    for component in rest.split("/"):
        if component in ("", "."):
            continue
        depth += -1 if component == ".." else 1
        lowest = min(lowest, depth)
    return -lowest


def _up(path: PurePosixPath, levels: int) -> PurePosixPath:
    for _ in range(levels):
        path = path.parent
    return path


def _unique(paths: Iterable[PurePosixPath]) -> list[PurePosixPath]:
    return list(dict.fromkeys(paths))


__all__ = ["effects_of", "normalise", "path_effects"]
