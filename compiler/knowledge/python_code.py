"""Python code given as text (`python3 -c CODE`, or a program on python's input), read without
running it.

Takes the program text. Returns a `programs.Reading`: the files the program reads, writes,
appends to and deletes, the directories it lists, and the commands it runs, by name or as shell
text. Raises `programs.Refused` for anything it does not model, and the caller then reports the
program as code we cannot see (R3), as it did before this reader existed.

How. `ast.parse` turns the text into a syntax tree (it only parses), and a small abstract
interpreter walks it. Every expression evaluates to a set of abstract values ("atoms"): a known
string, a path somewhere under a directory, the matches of a glob pattern, an entry name from a
directory listing, plain data, a module, a known function, a `pathlib.Path`, an open file, a
container, a tuple, `os.environ`. A call to a known function records its effect on the paths its
arguments may be. Both arms of every `if` are taken, loops and `try` run to a fixed point, and a
value that is not one string we know is a path we cannot see, so the policy judges every effect
the program may have, never fewer.

What it models: `open`, most of `os` and `os.path`, `shutil`'s copy, move and remove functions,
`pathlib.Path`, `glob`, `subprocess` with an argument list or a literal shell string, `os.system`,
`exec` of a literal string, list, dict and set containers (one abstract content per place in the
code that makes one), comprehensions, and the pure standard modules (`json`, `re`, `math`...),
whose calls return data.

What it refuses, among others: function and class definitions, `lambda`, `eval`, `getattr` and
any dunder attribute, `import` of a module not listed here, `sys.argv`, `os.chdir`, `os.environ`
assignment, `expanduser`, `subprocess` with `cwd=`, `env=` or input, and passing a module or a
function we do not model to anything. That last rule is what makes "plain data" safe: no value
that could act on the system can hide inside one, so a method called on plain data is only ever
one of a fixed list of harmless names.

What it deliberately does not handle. `python3 -c` puts the working directory first on the
import path, so a file in the repository named like a standard module (`shutil.py`) would run
instead of it. That is code from the workspace running, the same trust the knowledge table already
gives `pytest` (which runs `conftest.py`); the sandbox, not this reader, is what contains it.
"""

from __future__ import annotations

import ast
import posixpath
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from itertools import product
from pathlib import PurePosixPath

from compiler.knowledge.programs import Matches, Reading, Refused, Unseen

MAX_PASSES = 6  # rounds of a loop, or of the whole program, before we give up on a fixed point
MAX_ATOMS = 32  # abstract values one expression may stand for
MAX_EXEC_DEPTH = 3
GLOB_CHARS = "*?["


# --------------------------------------------------------------------------- abstract values


@dataclass(frozen=True, slots=True)
class Str:
    """A string we know."""

    text: str


@dataclass(frozen=True, slots=True)
class Under:
    """Some path at or below `dir`, as a string: what `os.walk` yields."""

    dir: str


@dataclass(frozen=True, slots=True)
class Glob:
    """One of the paths the pattern matches, as a string: what `glob.glob` returns."""

    pattern: str


@dataclass(frozen=True, slots=True)
class Name:
    """One entry name from a directory listing: no `/`, never `.` or `..`."""


@dataclass(frozen=True, slots=True)
class Digits:
    """The text of a number we do not know (`range`, `len`, `enumerate`): never holds `/`, and is
    never `.` or `..` nor starts with a dot."""


@dataclass(frozen=True, slots=True)
class Data:
    """A value that is not a path we know and cannot act on the system: a number, a string we
    do not know, the result of a pure function."""


@dataclass(frozen=True, slots=True)
class Lit:
    """A constant that is not a string: True, None, 3."""

    value: object


@dataclass(frozen=True, slots=True)
class Mod:
    name: str


@dataclass(frozen=True, slots=True)
class Fn:
    name: str


@dataclass(frozen=True, slots=True)
class Meth:
    """A method of an abstract value, not yet called."""

    obj: object
    name: str


@dataclass(frozen=True, slots=True)
class PathObj:
    """A `pathlib.Path`; `inner` is a string atom."""

    inner: object


@dataclass(frozen=True, slots=True)
class File:
    """An open file. Its effect was recorded when it was opened."""


@dataclass(frozen=True, slots=True)
class Seq:
    """A list, set, dict or iterator. Its possible contents live in the interpreter's heap, one
    entry per place in the code that makes one, so aliases see each other's additions."""

    site: object


@dataclass(frozen=True, slots=True)
class Tup:
    items: tuple[frozenset, ...]


@dataclass(frozen=True, slots=True)
class Environ:
    """`os.environ`: readable, never writable here."""


Value = frozenset
DATA: Value = frozenset({Data()})
NAME = Name()
DIGITS: Value = frozenset({Digits()})
STRINGY = (Str, Under, Glob, Name, Digits, Data)


# --------------------------------------------------------------------------- what may be imported

# Modules whose functions only compute: any call returns data. Passing them a module or a
# function we do not model is refused, so they cannot be made to act on the system.
PURE_MODULES = frozenset(
    "json re math string textwrap time datetime random hashlib base64 binascii collections itertools"
    " statistics difflib fnmatch decimal fractions uuid pprint csv io copy enum heapq bisect"
    " unicodedata calendar zlib struct".split()
)
MODULES = PURE_MODULES | {"os", "os.path", "shutil", "pathlib", "subprocess", "sys", "glob"}
# `functools` and `operator` are left out: `operator.methodcaller("unlink")` is a function built
# from a string, which `map` would then call on every path.

PURE_BUILTINS = frozenset(
    "abs all any ascii bin bool bytearray bytes chr dict divmod enumerate filter float format"
    " frozenset hash hex int isinstance issubclass iter len list map max min next oct ord pow print"
    " range repr reversed round set slice sorted str sum tuple zip input id"
    " Exception BaseException OSError IOError FileNotFoundError FileExistsError PermissionError"
    " IsADirectoryError NotADirectoryError KeyError ValueError TypeError IndexError StopIteration"
    " RuntimeError AttributeError UnicodeDecodeError".split()
)
# Methods that may be called on plain data. None of them is the name of a method of a module,
# a path, or a process that acts on the system with the same number of arguments.
DATA_METHODS = frozenset(
    "strip lstrip rstrip lower upper split rsplit splitlines startswith endswith find rfind index"
    " count join format encode decode isdigit isalpha isalnum isspace isupper islower title"
    " capitalize zfill ljust rjust center partition rpartition casefold removeprefix removesuffix"
    " expandtabs get items keys values append extend insert pop sort reverse copy add update"
    " discard setdefault clear group groups groupdict start end span match search findall sub"
    " subn fullmatch finditer readline readlines read close write writelines flush seek tell"
    " hexdigest digest isoformat strftime total_seconds timestamp date year month day weekday"
    " writerow writerows writeheader most_common elements fromkeys bit_length is_integer"
    " intersection union difference symmetric_difference issubset issuperset as_integer_ratio"
    " decode_header".split()
)
_STR_METHODS = frozenset(
    "strip lstrip rstrip lower upper replace removeprefix removesuffix title capitalize zfill".split()
)
# Attributes of builtin types that may be called: none of them changes a container in place, as
# `list.append(l, x)` would behind the heap's back.
_BUILTIN_ATTRIBUTES = frozenset(
    {"str.join", "str.maketrans", "dict.fromkeys", "int.from_bytes", "bytes.fromhex"}
)
_SUBPROCESS = frozenset({"run", "call", "check_call", "check_output", "Popen"})
_SUBPROCESS_KWARGS = frozenset(
    {
        "check",
        "capture_output",
        "text",
        "universal_newlines",
        "stdout",
        "stderr",
        "timeout",
        "encoding",
        "errors",
    }
)
_OS_CONSTANTS = {"sep": "/", "linesep": "\n", "curdir": ".", "pardir": "..", "extsep": "."}


def read_python(code: str) -> Reading:
    """What the Python program `code` does. Raises `Refused` for anything we do not model."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        raise Refused(f"python: the code does not parse: {exc}") from None
    out = Reading()
    interp = _Interp(out)
    try:
        for _ in range(MAX_PASSES):
            before = dict(interp.heap)
            interp.block(tree.body, {})
            if interp.heap == before:
                return _dedupe(out)
    except RecursionError:
        raise Refused("python: the code nests too deeply") from None
    raise Refused("python: what the containers hold does not settle")


def _dedupe(out: Reading) -> Reading:
    """Each effect once, in a fixed order: the abstract values are sets, whose order would
    otherwise follow string hashing and change from run to run."""
    for name in (
        "reads",
        "writes",
        "appends",
        "deletes",
        "makes",
        "lists",
        "runs",
        "argv",
        "trees",
        "patterns",
    ):
        setattr(out, name, sorted(set(getattr(out, name)), key=repr))
    return out


# --------------------------------------------------------------------------- the interpreter

Env = dict[str, Value]


class _Loop:
    __slots__ = ("breaks", "continues")

    def __init__(self) -> None:
        self.breaks: list[Env] = []
        self.continues: list[Env] = []


class _Interp:
    def __init__(self, out: Reading) -> None:
        self.out = out
        self.heap: dict[object, Value] = {}
        self.dicts: set[object] = set()
        self.loops: list[_Loop] = []
        self.tries: list[list[Env]] = []
        self.exec_depth = 0

    # ---- statements

    def block(self, stmts: Iterable[ast.stmt], env: Env | None) -> Env | None:
        for stmt in stmts:
            if env is None:
                return None
            env = self.stmt(stmt, env)
            if env is not None:
                for snapshots in self.tries:
                    snapshots.append(dict(env))
        return env

    def stmt(self, node: ast.stmt, env: Env) -> Env | None:
        env = dict(env)
        if isinstance(node, ast.Expr):
            self.eval(node.value, env)
            return env
        if isinstance(node, ast.Assign):
            value = self.eval(node.value, env)
            for target in node.targets:
                self.assign(target, value, env)
            return env
        if isinstance(node, ast.AnnAssign):
            if node.value is not None:
                self.assign(node.target, self.eval(node.value, env), env)
            return env
        if isinstance(node, ast.AugAssign):
            current = self.eval(_load(node.target), env)
            right = self.eval(node.value, env)
            # `l += xs` and `s |= xs` change the container in place: every alias sees it.
            seqs = frozenset(a for a in current if isinstance(a, Seq))
            for atom in seqs:
                self.store(
                    atom.site, self.elems(right) if _iterable(right) else self._escape(right) and frozenset()
                )
            rest = current - seqs
            value = seqs | (self.binop(node.op, rest, right, node) if rest else frozenset())
            self.assign(node.target, value, env)
            return env
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            self.imports(node, env)
            return env
        if isinstance(node, ast.If):
            self.eval(node.test, env)
            return _join(self.block(node.body, env), self.block(node.orelse, env))
        if isinstance(node, (ast.For, ast.While)):
            return self.loop(node, env)
        if isinstance(node, ast.Break):
            self._loop("break").breaks.append(env)
            return None
        if isinstance(node, ast.Continue):
            self._loop("continue").continues.append(env)
            return None
        if isinstance(node, ast.Pass):
            return env
        if isinstance(node, ast.With):
            for item in node.items:
                value = self.eval(item.context_expr, env)
                entered = frozenset(File() if isinstance(a, File) else Data() for a in self._escape(value))
                if item.optional_vars is not None:
                    self.assign(item.optional_vars, entered, env)
            return self.block(node.body, env)
        if isinstance(node, ast.Try):
            return self.try_(node, env)
        if isinstance(node, ast.Raise):
            if node.exc is not None:
                self.eval(node.exc, env)
            return None
        if isinstance(node, ast.Assert):
            self.eval(node.test, env)
            if node.msg is not None:
                self.eval(node.msg, env)
            return env
        if isinstance(node, ast.Delete):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    env.pop(target.id, None)
                elif isinstance(target, ast.Subscript):
                    self._mutable(self.eval(target.value, env), "del")
                    self.eval(target.slice, env)
                else:
                    raise Refused("python: del of an attribute is not modelled")
            return env
        raise Refused(f"python: {type(node).__name__} statements are not modelled")

    def _loop(self, word: str) -> _Loop:
        if not self.loops:
            raise Refused(f"python: {word} outside a loop")
        return self.loops[-1]

    def loop(self, node: ast.For | ast.While, env: Env) -> Env | None:
        items = self.elems(self.eval(node.iter, env)) if isinstance(node, ast.For) else None
        head: Env = env
        exits: list[Env | None] = []
        for _ in range(MAX_PASSES):
            frame = _Loop()
            self.loops.append(frame)
            try:
                body_env = dict(head)
                if isinstance(node, ast.For):
                    self.assign(node.target, items, body_env)
                else:
                    self.eval(node.test, body_env)
                after = self.block(node.body, body_env)
            finally:
                self.loops.pop()
            nxt = _join_all([head, after, *frame.continues])
            exits = [*frame.breaks]
            if nxt == head:
                break
            head = nxt  # type: ignore[assignment]
        else:
            raise Refused("python: a loop whose values do not settle")
        # The loop may run no time, or end normally (`else`), or leave by `break`.
        normal = self.block(node.orelse, dict(head))
        return _join_all([normal, *exits])

    def try_(self, node: ast.Try, env: Env) -> Env | None:
        snapshots: list[Env] = [dict(env)]
        self.tries.append(snapshots)
        try:
            body = self.block(node.body, env)
        finally:
            self.tries.pop()
        at_raise = _join_all(snapshots)
        ends: list[Env | None] = [self.block(node.orelse, body) if body is not None else None]
        for handler in node.handlers:
            henv = dict(at_raise) if at_raise is not None else {}
            if handler.type is not None:
                self.eval(handler.type, henv)
            if handler.name:
                henv[handler.name] = DATA
            ends.append(self.block(handler.body, henv))
        result = _join_all(ends)
        if node.finalbody:
            final_in = _join_all([result, at_raise])
            final = self.block(node.finalbody, final_in)
            return final if result is not None else None
        return result

    def imports(self, node: ast.Import | ast.ImportFrom, env: Env) -> None:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in MODULES:
                    raise Refused(f"python: import of {alias.name} is not modelled")
                if alias.asname:
                    env[alias.asname] = frozenset({Mod(alias.name)})
                else:
                    top = alias.name.partition(".")[0]
                    env[top] = frozenset({Mod(top)})
            return
        if node.level or node.module not in MODULES:
            raise Refused(f"python: import from {node.module} is not modelled")
        for alias in node.names:
            if alias.name == "*":
                raise Refused("python: import * is not modelled")
            env[alias.asname or alias.name] = self.attribute(Mod(node.module), alias.name)  # type: ignore[arg-type]

    # ---- assignment

    def assign(self, target: ast.expr, value: Value, env: Env) -> None:
        if isinstance(target, ast.Name):
            env[target.id] = value
        elif isinstance(target, (ast.Tuple, ast.List)):
            self.unpack(target.elts, value, env)
        elif isinstance(target, ast.Subscript):
            container = self.eval(target.value, env)
            key = self.eval(target.slice, env)
            self._mutable(container, "item assignment")
            for atom in container:
                if isinstance(atom, Seq):
                    self.store(atom.site, value)
                    if atom.site in self.dicts:
                        self.store(atom.site, key)
                else:
                    self._escape(value)
        elif isinstance(target, ast.Attribute):
            obj = self.eval(target.value, env)
            if target.attr.startswith("__") or any(not isinstance(a, Data) for a in obj):
                raise Refused("python: assignment to an attribute of something other than data")
            self._escape(value)
        else:
            raise Refused(f"python: assignment to {type(target).__name__} is not modelled")

    def unpack(self, targets: list[ast.expr], value: Value, env: Env) -> None:
        starred = [i for i, t in enumerate(targets) if isinstance(t, ast.Starred)]
        if len(starred) > 1:
            raise Refused("python: two starred targets")
        fixed = len(targets) - len(starred)
        per: list[set] = [set() for _ in targets]
        for atom in value:
            if isinstance(atom, Tup) and not starred and len(atom.items) == fixed:
                for i, item in enumerate(atom.items):
                    per[i] |= item
            else:
                each = self.elems(frozenset({atom}))
                for i in range(len(targets)):
                    per[i] |= each
        for i, target in enumerate(targets):
            if isinstance(target, ast.Starred):
                self.store(("starred", id(target)), frozenset(per[i]))
                self.assign(target.value, frozenset({Seq(("starred", id(target)))}), env)
            else:
                self.assign(target, frozenset(per[i]), env)

    def store(self, site: object, value: Value) -> None:
        for atom in value:
            if isinstance(atom, (Mod, Meth, Environ)) or isinstance(atom, Fn) and not _pure(atom):
                raise Refused("python: a module or function put in a container")
            if isinstance(atom, Tup):
                for item in atom.items:
                    self._escape(item)
        self.heap[site] = _cap(self.heap.get(site, frozenset()) | value)

    def _mutable(self, container: Value, what: str) -> None:
        for atom in container:
            if isinstance(atom, Environ):
                raise Refused("python: changing os.environ changes what commands it runs see")
            if not isinstance(atom, (Seq, Data)):
                raise Refused(f"python: {what} on {type(atom).__name__} is not modelled")

    # ---- expressions

    def eval(self, node: ast.expr, env: Env) -> Value:
        value = self._eval(node, env)
        return _cap(value)

    def _eval(self, node: ast.expr, env: Env) -> Value:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, str):
                return frozenset({Str(node.value)})
            if isinstance(node.value, bytes):
                return DATA
            return frozenset({Lit(node.value)})
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            if node.id in PURE_BUILTINS or node.id in ("open", "exec"):
                return frozenset({Fn(f"builtins.{node.id}")})
            raise Refused(f"python: name {node.id} is not modelled")
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("__"):
                raise Refused("python: dunder attributes are not modelled")
            return _union(self.attribute(atom, node.attr) for atom in self.eval(node.value, env))
        if isinstance(node, ast.Call):
            return self.call(node, env)
        if isinstance(node, ast.JoinedStr):
            result = frozenset({Str("")})
            for part in node.values:
                if isinstance(part, ast.FormattedValue):
                    inner = self.eval(part.value, env)
                    if part.format_spec is not None:
                        self.eval(part.format_spec, env)
                    piece = DATA if part.conversion == ord("r") or part.format_spec else self.text(inner)
                else:
                    piece = self.eval(part, env)
                result = self.combine(result, piece, _concat1)
            return result
        if isinstance(node, ast.BinOp):
            return self.binop(node.op, self.eval(node.left, env), self.eval(node.right, env), node)
        if isinstance(node, ast.BoolOp):
            return _union(self.eval(v, env) for v in node.values)
        if isinstance(node, ast.UnaryOp):
            self._escape(self.eval(node.operand, env))
            return DATA
        if isinstance(node, ast.Compare):
            for value in (node.left, *node.comparators):
                self._escape(self.eval(value, env))
            return DATA
        if isinstance(node, ast.IfExp):
            self.eval(node.test, env)
            return self.eval(node.body, env) | self.eval(node.orelse, env)
        if isinstance(node, ast.Subscript):
            container = self.eval(node.value, env)
            key = self.eval(node.slice, env)
            return _union(self.item(atom, key, node) for atom in container)
        if isinstance(node, ast.Slice):
            for part in (node.lower, node.upper, node.step):
                if part is not None:
                    self._escape(self.eval(part, env))
            return frozenset({Lit("slice")})
        if isinstance(node, ast.Tuple):
            if any(isinstance(e, ast.Starred) for e in node.elts):
                return self.sequence(node, node.elts, env)
            return frozenset({Tup(tuple(self.eval(e, env) for e in node.elts))})
        if isinstance(node, (ast.List, ast.Set)):
            return self.sequence(node, node.elts, env)
        if isinstance(node, ast.Dict):
            site = ("dict", id(node))
            self.dicts.add(site)
            self.store(site, frozenset())
            for key, value in zip(node.keys, node.values, strict=True):
                if key is None:  # {**other}
                    self.store(site, self.elems(self.eval(value, env)))
                else:
                    self.store(site, self.eval(key, env) | self.eval(value, env))
            return frozenset({Seq(site)})
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            return self.comprehension(node, env)
        raise Refused(f"python: {type(node).__name__} expressions are not modelled")

    def sequence(self, node: ast.expr, elts: list[ast.expr], env: Env) -> Value:
        site = ("seq", id(node))
        self.store(site, frozenset())
        for e in elts:
            if isinstance(e, ast.Starred):
                self.store(site, self.elems(self.eval(e.value, env)))
            else:
                self.store(site, self.eval(e, env))
        return frozenset({Seq(site)})

    def comprehension(self, node, env: Env) -> Value:
        site = ("comp", id(node))
        if isinstance(node, ast.DictComp):
            self.dicts.add(site)
        self.store(site, frozenset())
        inner = dict(env)
        for gen in node.generators:
            if gen.is_async:
                raise Refused("python: async comprehensions are not modelled")
            self.assign(gen.target, self.elems(self.eval(gen.iter, inner)), inner)
            for cond in gen.ifs:
                self.eval(cond, inner)
        if isinstance(node, ast.DictComp):
            self.store(site, self.eval(node.key, inner) | self.eval(node.value, inner))
        else:
            self.store(site, self.eval(node.elt, inner))
        return frozenset({Seq(site)})

    def binop(self, op: ast.operator, left: Value, right: Value, node: ast.AST) -> Value:
        if isinstance(op, ast.Add):
            if any(isinstance(a, (Seq, Tup)) for a in left | right):
                site = ("add", id(node))  # one site per `+` in the code, so loops settle
                self.store(site, self.elems(left) | self.elems(right))
                return frozenset({Seq(site)})
            return self.combine(left, right, lambda a, b: frozenset({_concat(a, b)}))
        if isinstance(op, ast.Div):
            return self.combine(left, right, lambda a, b: frozenset({_divide(a, b)}))
        if isinstance(op, ast.Mod):
            return self.combine(left, right, self._percent)
        self._escape(left)
        self._escape(right)
        containers = frozenset(a for a in left | right if isinstance(a, (Seq, Tup)))  # [x] * 3
        return DATA | containers

    def _percent(self, a, b) -> Value:
        if isinstance(a, Str) and "%" in a.text:
            args = b.items if isinstance(b, Tup) else (frozenset({b}),)
            pieces = a.text.replace("%%", "\x00").split("%s")
            if len(pieces) - 1 != len(args) or "%" in "".join(pieces):
                self._escape(frozenset({b}))
                return DATA
            result = frozenset({Str(pieces[0].replace("\x00", "%"))})
            for arg, piece in zip(args, pieces[1:], strict=True):
                result = self.combine(result, self.text(arg), _concat1)
                result = self.combine(result, frozenset({Str(piece.replace("\x00", "%"))}), _concat1)
            return result
        self._escape(frozenset({a, b}))
        return DATA

    def combine(self, left: Value, right: Value, op: Callable) -> Value:
        if len(left) * len(right) > MAX_ATOMS * 4:
            raise Refused("python: too many possible values")
        out: set = set()
        for a, b in product(left, right):
            out |= op(a, b)
        return _cap(frozenset(out))

    def text(self, value: Value) -> Value:
        """`str(value)`: what it is as a string."""
        out: set = set()
        for atom in value:
            if isinstance(atom, STRINGY):
                out.add(atom)
            elif isinstance(atom, PathObj):
                out.add(atom.inner)
            elif isinstance(atom, Lit):
                out.add(Str(str(atom.value)))
            else:
                self._escape(frozenset({atom}))
                out.add(Data())
        return frozenset(out)

    # ---- attributes, items and iteration

    def attribute(self, atom, attr: str) -> Value:
        if isinstance(atom, Mod):
            full = f"{atom.name}.{attr}"
            if full in MODULES:
                return frozenset({Mod(full)})
            if full == "os.environ":
                return frozenset({Environ()})
            if atom.name == "os" and attr in _OS_CONSTANTS:
                return frozenset({Str(_OS_CONSTANTS[attr])})
            if full in CALLS or full in PATH_FUNCTIONS:
                return frozenset({Fn(full)})
            if atom.name == "subprocess" and attr in ("PIPE", "DEVNULL", "STDOUT", "CalledProcessError"):
                return DATA
            if atom.name == "sys" and attr in ("stdout", "stderr", "stdin", "version", "platform", "exit"):
                return frozenset({Fn("sys.exit")}) if attr == "exit" else DATA
            if atom.name in PURE_MODULES:
                return frozenset({Fn(full)})
            raise Refused(f"python: {full} is not modelled")
        if isinstance(atom, Fn):
            if atom.name == "pathlib.Path" and attr == "cwd":
                return frozenset({Fn("pathlib.Path.cwd")})
            if f"{atom.name.removeprefix('builtins.')}.{attr}" in _BUILTIN_ATTRIBUTES:
                return frozenset({Fn(f"{atom.name}.{attr}")})
            raise Refused(f"python: attribute {attr} of {atom.name} is not modelled")
        if isinstance(atom, PathObj):
            if attr in ("name", "stem", "suffix"):
                if isinstance(atom.inner, Str):
                    path = PurePosixPath(atom.inner.text)
                    return frozenset({Str(getattr(path, attr))})
                return frozenset({NAME}) if attr == "name" and not isinstance(atom.inner, Data) else DATA
            if attr == "parent":
                if isinstance(atom.inner, Str):
                    return frozenset({PathObj(Str(str(PurePosixPath(atom.inner.text).parent)))})
                return frozenset({PathObj(Data())})
            if attr in ("parts", "suffixes"):
                return DATA
            return frozenset({Meth(atom, attr)})
        if isinstance(atom, (Seq, Tup, File, Environ, *STRINGY, Lit)):
            return frozenset({Meth(atom, attr)})
        raise Refused(f"python: attribute {attr} of {type(atom).__name__} is not modelled")

    def item(self, atom, key: Value, node: ast.AST) -> Value:
        self._escape(key)
        if isinstance(atom, Seq):
            if any(isinstance(k, Lit) and k.value == "slice" for k in key):
                return frozenset({atom})
            return self.heap.get(atom.site, frozenset())
        if isinstance(atom, Tup):
            if any(isinstance(k, Lit) and k.value == "slice" for k in key):
                site = ("slice", id(node))
                self.store(site, _union(atom.items))
                return frozenset({Seq(site)})
            if len(key) == 1:
                (k,) = key
                if (
                    isinstance(k, Lit)
                    and isinstance(k.value, int)
                    and -len(atom.items) <= k.value < len(atom.items)
                ):
                    return atom.items[k.value]
            return _union(atom.items)
        if isinstance(atom, (Str, Under, Glob, Name, Digits, Data, Environ, Lit)):
            return DATA
        raise Refused(f"python: indexing {type(atom).__name__} is not modelled")

    def elems(self, value: Value) -> Value:
        """What iterating over `value` gives."""
        out: set = set()
        for atom in value:
            if isinstance(atom, Seq):
                out |= self.heap.get(atom.site, frozenset())
            elif isinstance(atom, Tup):
                out |= _union(atom.items)
            elif isinstance(atom, (Str, Under, Glob, Name, Digits, Data, File, Environ)):
                out.add(Data())
            else:
                raise Refused(f"python: iterating over {type(atom).__name__} is not modelled")
        return frozenset(out)

    def _escape(self, value: Value) -> Value:
        """Refuse a value that would leave our sight: passed to a function we only know as pure,
        or kept in something we do not track. A module, an unmodelled function or a method could
        then act on the system as plain data, and `os.environ` could be changed through it."""
        for atom in value:
            if isinstance(atom, (Mod, Meth, Environ)) or isinstance(atom, Fn) and not _pure(atom):
                raise Refused("python: a module or function passed where we cannot follow it")
            if isinstance(atom, Tup):
                for item in atom.items:
                    self._escape(item)
        return value

    # ---- calls

    def call(self, node: ast.Call, env: Env) -> Value:
        callee = self.eval(node.func, env)
        args: list[Value] = []
        for arg in node.args:
            if isinstance(arg, ast.Starred):
                raise Refused("python: *args in a call is not modelled")
            args.append(self.eval(arg, env))
        kwargs: dict[str, Value] = {}
        for kw in node.keywords:
            if kw.arg is None:
                raise Refused("python: **kwargs in a call is not modelled")
            kwargs[kw.arg] = self.eval(kw.value, env)
        out: set = set()
        for atom in callee:
            out |= self.call_atom(atom, args, kwargs, node, env)
        return frozenset(out)

    def call_atom(self, atom, args: list[Value], kwargs: dict[str, Value], node: ast.Call, env: Env) -> Value:
        if isinstance(atom, Fn):
            handler = CALLS.get(atom.name)
            if handler is not None:
                return handler(self, args, kwargs, node, env)
            if atom.name in PATH_FUNCTIONS:
                return PATH_FUNCTIONS[atom.name](self, args, kwargs)
            if atom.name.startswith("builtins."):
                return self.builtin(atom.name.removeprefix("builtins."), args, kwargs, node)
            if atom.name.partition(".")[0] in PURE_MODULES:
                return self.pure_call([*args, *kwargs.values()])
            raise Refused(f"python: {atom.name} is not modelled")
        if isinstance(atom, Meth):
            return self.method(atom.obj, atom.name, args, kwargs, node)
        raise Refused(f"python: calling {type(atom).__name__} is not modelled")

    def pure_call(self, values: list[Value]) -> Value:
        """A function of a pure module. It may keep a container it is given and change it
        (`heapq.heappush(h, x)`, `collections.ChainMap(d)`), so each container argument may now
        hold every other argument, and the result may be that container."""
        for value in values:
            self._escape(value)
        seqs = {a for value in values for a in _containers(value)}
        for seq in seqs:
            self.store(seq.site, _union(values) - {seq})
        return DATA | frozenset(seqs)

    def builtin(self, name: str, args: list[Value], kwargs: dict[str, Value], node: ast.Call) -> Value:
        for value in (*args, *kwargs.values()):
            self._escape(value)
        # A builtin that calls a function it is given may only be given a builtin we know is pure.
        called = [kwargs.get("key", frozenset())]
        if name in ("map", "filter") and args:
            called.append(args[0])
        for value in called:
            if any(
                not (isinstance(a, Fn) and _pure(a) or isinstance(a, Lit) and a.value is None) for a in value
            ):
                raise Refused(f"python: {name} calls a function we cannot see")
        if name in ("str", "format") and args:
            return self.text(args[0]) if name == "str" and len(args) == 1 else DATA
        site = ("builtin", id(node))
        if name in ("list", "sorted", "set", "frozenset", "tuple", "reversed", "iter", "filter"):
            source = args[-1] if args else frozenset()
            self.store(site, self.elems(source) if args else frozenset())
            return frozenset({Seq(site)})
        if name == "dict":
            self.dicts.add(site)
            self.store(site, _union(self.elems(a) for a in args) | _union(kwargs.values()))
            return frozenset({Seq(site)})
        if name in ("next", "min", "max") and args:
            return self.elems(args[0]) | (args[1] if len(args) > 1 and name == "next" else frozenset())
        if name == "enumerate" and args:
            self.store(site, frozenset({Tup((DIGITS, self.elems(args[0])))}))
            return frozenset({Seq(site)})
        if name == "range":
            self.store(site, DIGITS)
            return frozenset({Seq(site)})
        if name == "len":
            return DIGITS
        if name == "zip":
            self.store(site, frozenset({Tup(tuple(self.elems(a) for a in args))}))
            return frozenset({Seq(site)})
        if name == "map":
            self.store(site, DATA)
            return frozenset({Seq(site)})
        return DATA

    def method(self, obj, name: str, args: list[Value], kwargs: dict[str, Value], node: ast.Call) -> Value:
        if isinstance(obj, PathObj):
            return path_method(self, obj, name, args, kwargs)
        if isinstance(obj, Seq):
            return self.seq_method(obj, name, args, kwargs)
        if isinstance(obj, Environ):
            if name in ("get", "copy", "items", "keys", "values"):
                return DATA
            raise Refused("python: changing os.environ changes what commands it runs see")
        for value in (*args, *kwargs.values()):
            self._escape(value)
        if isinstance(obj, Str) and name in _STR_METHODS:
            if all(len(a) == 1 and isinstance(next(iter(a)), Str) for a in args) and not kwargs:
                texts = [next(iter(a)).text for a in args]
                try:
                    return frozenset({Str(getattr(obj.text, name)(*texts))})
                except (TypeError, ValueError):
                    return DATA
            return DATA
        if isinstance(obj, Str) and name == "format":
            return self._format(obj, args, kwargs)
        if isinstance(obj, Str) and name == "join" and args:
            parts = self.elems(args[0])
            if not parts:
                return frozenset({Str("")})
            return DATA
        if name not in DATA_METHODS:
            raise Refused(f"python: method {name} of {type(obj).__name__} is not modelled")
        if isinstance(obj, Tup) and name in ("count", "index"):
            return DATA
        return DATA

    def _format(self, obj: Str, args: list[Value], kwargs: dict[str, Value]) -> Value:
        pieces = obj.text.split("{}")
        if kwargs or len(pieces) - 1 != len(args) or any(c in "".join(pieces) for c in "{}"):
            return DATA
        result = frozenset({Str(pieces[0])})
        for arg, piece in zip(args, pieces[1:], strict=True):
            result = self.combine(result, self.text(arg), _concat1)
            result = self.combine(result, frozenset({Str(piece)}), _concat1)
        return result

    def seq_method(self, obj: Seq, name: str, args: list[Value], kwargs: dict[str, Value]) -> Value:
        site = obj.site
        held = self.heap.get(site, frozenset())
        if name in ("append", "add"):
            self.store(site, args[0] if args else frozenset())
            return frozenset({Lit(None)})
        if name in ("extend", "update"):
            for arg in args:
                self.store(site, self.elems(arg))
            self.store(site, _union(kwargs.values()))
            return frozenset({Lit(None)})
        if name == "insert":
            self.store(site, args[-1] if args else frozenset())
            return frozenset({Lit(None)})
        if name in ("setdefault", "get", "pop"):
            extra = args[1] if len(args) > 1 else frozenset()
            if name == "setdefault":
                self.store(site, extra)
            self._escape(args[0] if args else frozenset())
            return held | extra | (frozenset({Lit(None)}) if name == "get" else frozenset())
        if name in ("keys", "values", "copy"):
            return frozenset({obj})
        if name == "items":
            pair = ("items", site)
            self.store(pair, frozenset({Tup((held, held))}))
            return frozenset({Seq(pair)})
        if name in ("sort", "reverse", "clear", "remove", "discard", "index", "count"):
            for value in (*args, *kwargs.values()):
                self._escape(value)
            return DATA
        for value in (*args, *kwargs.values()):
            self._escape(value)
        if name in DATA_METHODS:
            return DATA
        raise Refused(f"python: method {name} of a container is not modelled")

    # ---- recording effects

    def touch(self, kind: str, value: Value, recursive: bool = False) -> None:
        for atom in value:
            if isinstance(atom, PathObj):
                atom = atom.inner
            if isinstance(atom, Str):
                if not atom.text:
                    continue  # open(""): FileNotFoundError, nothing happens
                if kind == "delete":
                    self.out.deletes.append((atom.text, recursive))
                elif kind == "list":
                    self.out.lists.append((atom.text, recursive))
                elif recursive:
                    self.out.trees.append((kind, atom.text))
                else:
                    {"read": self.out.reads, "write": self.out.writes, "append": self.out.appends}[
                        kind
                    ].append(atom.text)
            elif isinstance(atom, Under):
                self.out.trees.append(("read" if kind == "list" else kind, atom.dir))
            elif isinstance(atom, Name):
                self.out.trees.append(("read" if kind == "list" else kind, "."))
            elif isinstance(atom, Digits):
                self.out.patterns.append(("read" if kind == "list" else kind, "*", recursive))
            elif isinstance(atom, Glob):
                self.out.patterns.append(("read" if kind == "list" else kind, atom.pattern, recursive))
            elif isinstance(atom, Data):
                if kind in ("read", "list"):
                    self.out.unseen_reads += 1
                elif kind == "delete":
                    self.out.unseen_deletes += 1
                else:
                    self.out.unseen_writes += 1
            else:
                raise Refused(f"python: {type(atom).__name__} used as a path")


# --------------------------------------------------------------------------- strings and paths


def _concat(a, b):
    """`a + b` for two string atoms, as precisely as it stays sound."""
    if isinstance(a, PathObj) or isinstance(b, PathObj):
        return Data()  # Path + str is a TypeError at run time; nothing happens after it
    if isinstance(a, Str) and isinstance(b, Str):
        return Str(a.text + b.text)
    if isinstance(a, Digits) or isinstance(b, Digits):
        return _concat_digits(a, b)
    if isinstance(b, Str):
        if ".." in b.text:
            return Data()
        if isinstance(a, Under):
            return a
        if isinstance(a, Glob):
            return Glob(a.pattern + b.text)
        if isinstance(a, Name):
            return NAME if "/" not in b.text else Under(".")
        return Data()
    if isinstance(a, Str):
        if isinstance(b, Name):
            if not a.text:
                return NAME
            head = a.text.rpartition("/")[0] if "/" in a.text else "."
            return Under(head or "/")
        if isinstance(b, (Under, Glob)) and (a.text.endswith("/") or not a.text):
            inner = b.dir if isinstance(b, Under) else b.pattern
            if inner.startswith("/") and a.text:
                return Data()
            return Under(a.text + inner) if isinstance(b, Under) else Glob(a.text + inner)
        return Data()
    if isinstance(a, Name) and isinstance(b, Name):
        return NAME
    if isinstance(a, Under) and isinstance(b, Name):
        return a
    return Data()


def _concat_digits(a, b):
    """A number's text joined to something: a glob `*` stands for it where the rest is plain."""
    if isinstance(a, Digits) and isinstance(b, Digits):
        return Digits()
    other = b if isinstance(a, Digits) else a
    if isinstance(other, Str):
        if any(c in other.text for c in GLOB_CHARS + "\\") or ".." in other.text:
            return Data()
        return Glob(other.text + "*") if isinstance(b, Digits) else Glob("*" + other.text)
    if isinstance(other, Glob) and isinstance(b, Digits):
        return Glob(other.pattern + "*")
    if isinstance(other, Under) and isinstance(b, Digits):
        return other
    if isinstance(other, Name):
        return NAME
    return Data()


def _path_join(a, b):
    """`os.path.join(a, b)` and `Path(a) / b`."""
    if isinstance(a, PathObj):
        a = a.inner
    if isinstance(b, PathObj):
        b = b.inner
    if not isinstance(a, STRINGY) or not isinstance(b, STRINGY):
        return Data()  # a TypeError at run time
    if isinstance(a, Digits):
        a = Glob("*")
    if isinstance(b, Digits):
        b = Glob("*")
    if isinstance(b, Str) and b.text.startswith("/"):
        return b
    if isinstance(a, Data) or isinstance(b, Data):
        return Data()
    if isinstance(a, Str) and isinstance(b, Str):
        return Str(posixpath.join(a.text, b.text))
    if isinstance(b, Str):
        if ".." in b.text.split("/"):
            return Data()
        if isinstance(a, Under):
            return a
        if isinstance(a, Glob):
            return Glob(posixpath.join(a.pattern, b.text))
        return Under(".")  # a is a Name
    if isinstance(b, (Under, Glob)):
        inner = b.dir if isinstance(b, Under) else b.pattern
        if inner.startswith("/"):
            return b
    if isinstance(a, Str):
        base = a.text or "."
        if isinstance(b, Name):
            return Under(base)
        if isinstance(b, Under):
            return Under(posixpath.join(base, b.dir))
        if isinstance(b, Glob):
            return Glob(posixpath.join(a.text, b.pattern) if a.text else b.pattern)
    # b is a Name, or a relative Under or Glob, below a.
    if isinstance(a, Under):
        return a
    if isinstance(a, Glob):
        return Under(_glob_root(a.pattern))
    return Under(".")  # a is a Name: an entry of the working directory


def _divide(a, b):
    if isinstance(a, PathObj) or isinstance(b, PathObj) and isinstance(a, STRINGY):
        return PathObj(_path_join(a, b))
    return Data()


def _glob_root(pattern: str) -> str:
    """The directory above the first component of `pattern` that holds a glob character."""
    parts = pattern.split("/")
    for i, part in enumerate(parts):
        if any(c in part for c in GLOB_CHARS):
            root = "/".join(parts[:i])
            return root or ("/" if pattern.startswith("/") else ".")
    return posixpath.dirname(pattern) or "."


def _glob(pattern_atom, recursive: bool):
    if isinstance(pattern_atom, PathObj):
        pattern_atom = pattern_atom.inner
    if isinstance(pattern_atom, Digits):
        pattern_atom = Glob("*")
    if not isinstance(pattern_atom, Str):
        if isinstance(pattern_atom, (Under, Glob, Name)):
            return Under(_root_of(pattern_atom))
        return Data()
    pattern = pattern_atom.text
    if "\\" in pattern:
        raise Refused("python: a glob pattern with a backslash is not modelled")
    if not any(c in pattern for c in GLOB_CHARS):
        return Str(pattern)
    if "**" in pattern and recursive:
        return Under(_glob_root(pattern))
    return Glob(pattern.replace("**", "*"))


def _root_of(atom: Under | Glob | Name) -> str:
    """A directory every path the atom may be is at or under."""
    if isinstance(atom, Under):
        return atom.dir
    if isinstance(atom, Glob):
        return _glob_root(atom.pattern)
    if isinstance(atom, Name):
        return "."
    raise TypeError(f"no root for {atom!r}")


# --------------------------------------------------------------------------- the functions we model


def _arg(
    args: list[Value], kwargs: dict[str, Value], index: int, name: str, default: Value | None = None
) -> Value:
    if len(args) > index:
        return args[index]
    if name in kwargs:
        return kwargs[name]
    if default is None:
        raise Refused(f"python: argument {name} is missing")
    return default


def _only(kwargs: dict[str, Value], allowed: Iterable[str], what: str) -> None:
    extra = set(kwargs) - set(allowed)
    if extra:
        raise Refused(f"python: {what} with {', '.join(sorted(extra))}= is not modelled")


def _open(it: _Interp, args, kwargs, node, env) -> Value:
    _only(kwargs, ("file", "mode", "encoding", "errors", "newline", "buffering"), "open")
    path = _arg(args, kwargs, 0, "file")
    mode = _arg(args, kwargs, 1, "mode", frozenset({Str("r")}))
    _open_path(it, path, mode)
    return frozenset({File()})


def _open_path(it: _Interp, path: Value, mode: Value) -> None:
    if any(isinstance(a, Lit) for a in path):
        raise Refused("python: opening a file descriptor is not modelled")
    for m in mode:
        text = m.text if isinstance(m, Str) else "rw+a"
        if "r" in text or "+" in text:
            it.touch("read", path)
        if "a" in text:
            it.touch("append", path)
        if "w" in text or "x" in text or ("+" in text and "a" not in text):
            it.touch("write", path)


def _exec(it: _Interp, args, kwargs, node, env) -> Value:
    if len(args) != 1 or kwargs:
        raise Refused("python: exec with its own namespace is not modelled")
    if it.exec_depth >= MAX_EXEC_DEPTH:
        raise Refused("python: exec nests too deeply")
    for atom in args[0]:
        if not isinstance(atom, Str):
            raise Refused("python: exec of code we cannot see")
        try:
            tree = ast.parse(atom.text)
        except (SyntaxError, ValueError) as exc:
            raise Refused(f"python: exec of code that does not parse: {exc}") from None
        it.exec_depth += 1
        try:
            # exec shares the caller's names: what it assigns is visible after it.
            after = it.block(tree.body, env)
        finally:
            it.exec_depth -= 1
        if after is not None:
            env.update(_join(env, after) or {})
    return frozenset({Lit(None)})


def _shell_text(it: _Interp, value: Value, what: str) -> None:
    for atom in value:
        if not isinstance(atom, Str):
            raise Refused(f"python: {what} runs a command we cannot see")
        it.out.runs.append(atom.text)


def _system(it: _Interp, args, kwargs, node, env) -> Value:
    _only(kwargs, ("mode", "buffering"), "os.system")
    _shell_text(it, _arg(args, kwargs, 0, "command"), "os.system")
    return DATA


def _subprocess(it: _Interp, args, kwargs, node: ast.Call, env) -> Value:
    _only(kwargs, _SUBPROCESS_KWARGS | {"args", "shell"}, "subprocess")
    for value in kwargs.values():
        it._escape(value)
    shell = kwargs.get("shell", frozenset({Lit(False)}))
    if any(not isinstance(a, Lit) for a in shell):
        raise Refused("python: subprocess with a shell= we cannot see")
    first = node.args[0] if node.args else next((k.value for k in node.keywords if k.arg == "args"), None)
    command = _arg(args, kwargs, 0, "args")
    if any(a.value for a in shell):
        _shell_text(it, command, "subprocess with shell=True")
        return DATA
    if isinstance(first, (ast.List, ast.Tuple)) and not any(isinstance(e, ast.Starred) for e in first.elts):
        items = [it.eval(e, env) for e in first.elts]
    else:
        if len(command) != 1:
            raise Refused("python: subprocess with more than one possible argument list")
        (atom,) = command
        if isinstance(atom, Tup):
            items = list(atom.items)
        elif isinstance(atom, Str):
            items = [command]
        else:
            raise Refused("python: subprocess with an argument list we cannot see")
    if not items:
        raise Refused("python: subprocess with no command")
    choices = [_argv_items(it, v) for v in items]
    if any(not isinstance(c, str) for c in choices[0]):
        raise Refused("python: subprocess runs a program whose name we cannot see")
    count = 1
    for c in choices:
        count *= len(c)
    if count > MAX_ATOMS:
        raise Refused("python: too many possible commands")
    for argv in product(*choices):
        it.out.argv.append(argv)
    return DATA


def _argv_items(it: _Interp, value: Value) -> list[str | Matches | Unseen]:
    out: list[str | Matches | Unseen] = []
    for atom in value:
        if isinstance(atom, PathObj):
            atom = atom.inner
        if isinstance(atom, Str):
            out.append(atom.text)
        elif isinstance(atom, Glob):
            out.append(Matches(atom.pattern))
        elif isinstance(atom, Lit):
            raise Refused("python: a subprocess argument that is not a string")
        else:
            it._escape(frozenset({atom}))
            out.append(Unseen("python passes an argument we cannot see"))
    return out


def _effect(kind: str, recursive: bool = False, returns: Value = DATA, names: tuple[str, ...] = ("path",)):
    def handler(it: _Interp, args, kwargs, node, env) -> Value:
        _only(kwargs, (*names, "exist_ok", "dir_fd", "mode", "ignore_errors"), kind)
        if "dir_fd" in kwargs:
            raise Refused("python: dir_fd is not modelled")
        if "onerror" in kwargs or "onexc" in kwargs:
            raise Refused("python: an error callback is not modelled")
        it.touch(kind, _arg(args, kwargs, 0, names[0]), recursive)
        return returns

    return handler


def _two(first: str, second: str, first_recursive: bool = False, second_recursive: bool = False):
    """`os.rename(a, b)`, `shutil.copy(a, b)`: one effect on each operand."""

    def handler(it: _Interp, args, kwargs, node, env) -> Value:
        _only(kwargs, ("src", "dst", "follow_symlinks", "dirs_exist_ok", "symlinks"), "copy or move")
        src = _arg(args, kwargs, 0, "src")
        dst = _arg(args, kwargs, 1, "dst")
        it.touch(first, src, first_recursive)
        it.touch(second, dst, second_recursive)
        return dst

    return handler


def _listdir(it: _Interp, args, kwargs, node, env) -> Value:
    _only(kwargs, ("path",), "os.listdir")
    directory = _arg(args, kwargs, 0, "path", frozenset({Str(".")}))
    it.touch("list", directory)
    site = ("listdir", id(node))
    it.store(site, frozenset({NAME}))
    return frozenset({Seq(site)})


def _walk(it: _Interp, args, kwargs, node, env) -> Value:
    _only(kwargs, ("top", "topdown"), "os.walk")
    top = _arg(args, kwargs, 0, "top")
    it.touch("list", top, recursive=True)
    names = ("walk-names", id(node))
    it.store(names, frozenset({NAME}))
    roots: set = set()
    for atom in top:
        inner = atom.inner if isinstance(atom, PathObj) else atom
        if isinstance(inner, Str):
            roots.add(Under(inner.text or "."))
        elif isinstance(inner, (Under, Glob, Name)):
            roots.add(Under(_root_of(inner)))
        else:
            roots.add(Data())
    site = ("walk", id(node))
    it.store(site, frozenset({Tup((frozenset(roots), frozenset({Seq(names)}), frozenset({Seq(names)})))}))
    return frozenset({Seq(site)})


def _glob_call(it: _Interp, args, kwargs, node, env) -> Value:
    _only(kwargs, ("pathname", "recursive"), "glob")
    recursive = kwargs.get("recursive", frozenset({Lit(False)}))
    if any(not isinstance(a, Lit) for a in recursive):
        raise Refused("python: glob with a recursive= we cannot see")
    pattern = _arg(args, kwargs, 0, "pathname")
    site = ("glob", id(node))
    it.store(site, frozenset(_glob(a, any(r.value for r in recursive)) for a in pattern))
    return frozenset({Seq(site)})


def _path(it: _Interp, args, kwargs, node, env) -> Value:
    if kwargs:
        raise Refused("python: Path with keyword arguments")
    if not args:
        return frozenset({PathObj(Str("."))})
    result = frozenset(a.inner if isinstance(a, PathObj) else a for a in args[0])
    for arg in args[1:]:
        result = it.combine(result, arg, lambda a, b: frozenset({_path_join(a, b)}))
    for atom in result:
        if not isinstance(atom, STRINGY):
            raise Refused(f"python: Path of {type(atom).__name__}")
    return frozenset(PathObj(a) for a in result)


def _constant(value: Value):
    return lambda it, args, kwargs, node, env: value


CALLS: dict[str, Callable[..., Value]] = {
    "builtins.open": _open,
    "io.open": _open,
    "builtins.exec": _exec,
    "os.system": _system,
    "os.popen": _system,
    "os.remove": _effect("delete"),
    "os.unlink": _effect("delete"),
    "os.rmdir": _effect("delete"),
    "os.mkdir": _effect("write"),
    "os.makedirs": _effect("write", names=("name",)),
    "os.rename": _two("delete", "write"),
    "os.replace": _two("delete", "write"),
    "os.listdir": _listdir,
    "os.walk": _walk,
    "os.getcwd": _constant(frozenset({Str(".")})),
    "os.getenv": _constant(DATA),
    "os.getpid": _constant(DATA),
    "os.cpu_count": _constant(DATA),
    "shutil.copy": _two("read", "write", second_recursive=True),
    "shutil.copy2": _two("read", "write", second_recursive=True),
    "shutil.copyfile": _two("read", "write"),
    "shutil.copytree": _two("read", "write", True, True),
    "shutil.move": _two("delete", "write", True, True),
    "shutil.rmtree": _effect("delete", recursive=True),
    "shutil.which": _constant(DATA),
    "shutil.disk_usage": _constant(DATA),
    "glob.glob": _glob_call,
    "glob.iglob": _glob_call,
    "pathlib.Path": _path,
    "pathlib.PurePath": _path,
    "pathlib.PosixPath": _path,
    "pathlib.PurePosixPath": _path,
    "pathlib.Path.cwd": _constant(frozenset({PathObj(Str("."))})),
    "sys.exit": _constant(frozenset({Lit(None)})),
    **{f"subprocess.{name}": _subprocess for name in _SUBPROCESS},
}


def _pathfn(fn: Callable[[object], object], *, sticky: bool = False):
    """An `os.path` function of one path: computed on a known string; on anything else `sticky`
    ones keep the kind of value (a name stays a name), the rest give data."""

    def handler(it: _Interp, args, kwargs) -> Value:
        if kwargs or len(args) != 1:
            raise Refused("python: os.path call with unexpected arguments")
        out: set = set()
        for atom in args[0]:
            inner = atom.inner if isinstance(atom, PathObj) else atom
            if isinstance(inner, Str):
                result = fn(inner.text)
                out.add(
                    Str(result) if isinstance(result, str) else Tup(tuple(_str_or_data(r) for r in result))
                )
            elif isinstance(inner, STRINGY):
                out.add(sticky and isinstance(inner, (Under, Glob, Name)) and NAME or Data())
            else:
                raise Refused(f"python: os.path of {type(inner).__name__}")
        return frozenset(out)

    return handler


def _str_or_data(value) -> Value:
    return frozenset({Str(value)}) if isinstance(value, str) else DATA


def _join_call(it: _Interp, args, kwargs) -> Value:
    if kwargs or not args:
        raise Refused("python: os.path.join with unexpected arguments")
    result = args[0]
    for arg in args[1:]:
        result = it.combine(result, arg, lambda a, b: frozenset({_path_join(a, b)}))
    return result


def _predicate(it: _Interp, args, kwargs) -> Value:
    for value in (*args, *kwargs.values()):
        it._escape(value)
    return DATA


PATH_FUNCTIONS: dict[str, Callable[..., Value]] = {
    "os.path.join": _join_call,
    "os.path.basename": _pathfn(posixpath.basename, sticky=True),
    "os.path.dirname": _pathfn(posixpath.dirname),
    "os.path.splitext": _pathfn(posixpath.splitext),
    "os.path.split": _pathfn(posixpath.split),
    "os.path.normpath": _pathfn(posixpath.normpath),
    "os.path.abspath": _pathfn(lambda p: p),  # the same file, relative to the same directory
    **{
        f"os.path.{name}": _predicate
        for name in "exists isfile isdir islink getsize getmtime getctime getatime isabs samefile".split()
    },
}


def path_method(it: _Interp, obj: PathObj, name: str, args: list[Value], kwargs: dict[str, Value]) -> Value:
    me = frozenset({obj})
    for value in (*args, *kwargs.values()):
        it._escape(value)
    if name in ("read_text", "read_bytes"):
        it.touch("read", me)
        return DATA
    if name in ("write_text", "write_bytes", "touch", "mkdir"):
        it.touch("write", me)
        return frozenset({Lit(None)})
    if name in ("unlink", "rmdir"):
        it.touch("delete", me)
        return frozenset({Lit(None)})
    if name == "open":
        _open_path(it, me, _arg(args, kwargs, 0, "mode", frozenset({Str("r")})))
        return frozenset({File()})
    if name in ("rename", "replace"):
        target = _arg(args, kwargs, 0, "target")
        it.touch("delete", me)
        it.touch("write", target)
        return frozenset(a if isinstance(a, PathObj) else PathObj(a) for a in target)
    if name in ("exists", "is_file", "is_dir", "is_symlink", "stat", "is_absolute", "match", "samefile"):
        return DATA
    if name in ("resolve", "absolute"):
        return me
    if name in ("as_posix",):
        return frozenset({obj.inner})
    if name == "joinpath":
        result = me
        for arg in args:
            result = it.combine(result, arg, lambda a, b: frozenset({PathObj(_path_join(a, b))}))
        return result
    if name in ("with_suffix", "with_name", "with_stem"):
        if isinstance(obj.inner, Str) and len(args) == 1 and all(isinstance(a, Str) for a in args[0]):
            return frozenset(
                PathObj(Str(str(getattr(PurePosixPath(obj.inner.text), name)(a.text)))) for a in args[0]
            )
        return frozenset({PathObj(Data())})
    if name == "iterdir":
        it.touch("list", me)
        site = ("iterdir", obj)
        it.store(site, frozenset({PathObj(_path_join(obj.inner, NAME))}))
        return frozenset({Seq(site)})
    if name in ("glob", "rglob"):
        pattern = _arg(args, kwargs, 0, "pattern")
        site = (name, obj)
        found: set = set()
        for atom in pattern:
            if not isinstance(atom, Str):
                found.add(PathObj(Under(_root_of(obj.inner)) if not isinstance(obj.inner, Data) else Data()))
                continue
            joined = _path_join(obj.inner, Str(atom.text))
            recursive = name == "rglob" or "**" in atom.text
            target = joined.inner if isinstance(joined, PathObj) else joined
            if recursive:
                if isinstance(obj.inner, Str):
                    found.add(PathObj(Under(obj.inner.text)))
                elif isinstance(obj.inner, Data):
                    found.add(PathObj(Data()))
                else:
                    found.add(PathObj(Under(_root_of(obj.inner))))
            else:
                found.add(PathObj(_glob(target, False)))
        it.store(site, frozenset(found))
        return frozenset({Seq(site)})
    raise Refused(f"python: Path.{name} is not modelled")


# --------------------------------------------------------------------------- helpers


def _concat1(a, b) -> Value:
    return frozenset({_concat(a, b)})


def _iterable(value: Value) -> bool:
    return all(isinstance(a, (Seq, Tup, File, *STRINGY)) for a in value)


def _containers(value: Value):
    for atom in value:
        if isinstance(atom, Seq):
            yield atom
        elif isinstance(atom, Tup):
            for item in atom.items:
                yield from _containers(item)


def _pure(atom: Fn) -> bool:
    name = atom.name
    if name.startswith("builtins."):
        base = name.removeprefix("builtins.").partition(".")[0]
        return base in PURE_BUILTINS
    return False


def _union(values: Iterable[Value]) -> Value:
    out: set = set()
    for value in values:
        out |= value
    return frozenset(out)


def _cap(value: Value) -> Value:
    if len(value) <= MAX_ATOMS:
        return value
    if all(isinstance(a, STRINGY) for a in value):
        return frozenset(_widen(a) for a in value)
    raise Refused("python: too many possible values")


def _widen(atom):
    """Too many strings to keep apart: keep only where they are."""
    if isinstance(atom, Str):
        return Under(posixpath.dirname(atom.text) or ".") if "/" in atom.text else Under(".")
    if isinstance(atom, Digits):
        return Under(".")
    return atom if isinstance(atom, (Under, Data)) else Under(_root_of(atom))


def _join(a: Env | None, b: Env | None) -> Env | None:
    if a is None:
        return None if b is None else dict(b)
    if b is None:
        return dict(a)
    out = dict(a)
    for key, value in b.items():
        out[key] = out.get(key, frozenset()) | value
    return out


def _join_all(envs: Iterable[Env | None]) -> Env | None:
    out: Env | None = None
    for env in envs:
        out = _join(out, env)
    return out


def _load(target: ast.expr) -> ast.expr:
    """The expression that reads what `target` names, for `x += 1`."""
    copy = ast.parse(ast.unparse(target), mode="eval").body
    return copy
