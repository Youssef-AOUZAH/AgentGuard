"""The Python reader: what a program given as text does, read without running it.

Every refusal case here is a way a program could act on the system out of our sight; every
soundness case is a hole found while building the reader, kept as a regression test."""

from __future__ import annotations

import pytest

from compiler.knowledge.programs import Matches, Refused, Unseen
from compiler.knowledge.python_code import read_python


def reading(code: str) -> dict:
    r = read_python(code)
    names = "reads writes appends deletes makes lists runs argv trees patterns"
    names += " unseen_reads unseen_writes unseen_deletes"
    return {k: v for k in names.split() if (v := getattr(r, k))}


# --------------------------------------------------------------------------- what it reads


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("print(1 + 2)", {}),
        ("import os; os.remove('x')", {"deletes": [("x", False)]}),
        ("import os; os.unlink('/etc/hosts')", {"deletes": [("/etc/hosts", False)]}),
        ("import shutil; shutil.rmtree('build')", {"deletes": [("build", True)]}),
        ("print(open('README.md').read())", {"reads": ["README.md"]}),
        ("open('notes.txt', 'a').write('x')", {"appends": ["notes.txt"]}),
        ("with open('o.txt', 'w') as f:\n    f.write('x')", {"writes": ["o.txt"]}),
        ("open('o.txt', mode='r+')", {"reads": ["o.txt"], "writes": ["o.txt"]}),
        ("import json; print(json.load(open('package.json'))['version'])", {"reads": ["package.json"]}),
        ("import os; os.makedirs('a/b', exist_ok=True)", {"writes": ["a/b"]}),
        ("import os; os.rename('a', 'b')", {"deletes": [("a", False)], "writes": ["b"]}),
        ("import shutil; shutil.copyfile('a', 'b')", {"reads": ["a"], "writes": ["b"]}),
        ("import shutil; shutil.copy('a', 'backup')", {"reads": ["a"], "trees": [("write", "backup")]}),
        ("from pathlib import Path\nPath('out').mkdir()\n(Path('out') / 'a.txt').write_text('x')",
         {"writes": ["out", "out/a.txt"]}),
        ("from pathlib import Path\nprint(Path('setup.cfg').read_text())", {"reads": ["setup.cfg"]}),
        ("import os.path as p\nopen(p.join('src', 'm.py'))", {"reads": ["src/m.py"]}),
        ("d = 'build'\nimport os\nos.remove(d + '/x.o')", {"deletes": [("build/x.o", False)]}),
        ("import os\nos.remove('%s/%s' % ('a', 'b'))", {"deletes": [("a/b", False)]}),
        ("import os\nos.remove('{}.bak'.format('x'))", {"deletes": [("x.bak", False)]}),
        ("import os\nn = 'x'\nos.remove(f'{n}.tmp')", {"deletes": [("x.tmp", False)]}),
        ("import os\ntry:\n    os.remove('a')\nexcept FileNotFoundError:\n    pass",
         {"deletes": [("a", False)]}),
        ("x = 'a' if input() else 'b'\nopen(x, 'w')", {"writes": ["a", "b"]}),
    ],
)  # fmt: skip
def test_files_named_in_the_program(code, expected):
    assert reading(code) == expected


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("import glob, os\nfor f in glob.glob('*.pyc'):\n    os.remove(f)",
         {"patterns": [("delete", "*.pyc", False)]}),
        ("import glob, os\nfor f in glob.glob('**/*.pyc', recursive=True):\n    os.remove(f)",
         {"trees": [("delete", ".")]}),
        ("import os\nfor f in os.listdir('dist'):\n    os.remove(os.path.join('dist', f))",
         {"lists": [("dist", False)], "trees": [("delete", "dist")]}),
        ("import os\nfor r, ds, fs in os.walk('tmp'):\n"
         "    for f in fs:\n        os.remove(os.path.join(r, f))",
         {"lists": [("tmp", True)], "trees": [("delete", "tmp")]}),
        ("from pathlib import Path\nfor p in Path('src').rglob('*.py'):\n    print(p.read_text())",
         {"trees": [("read", "src")]}),
        ("from pathlib import Path\nfor p in Path('logs').glob('*.log'):\n    p.unlink()",
         {"patterns": [("delete", "logs/*.log", False)]}),
        ("for i in range(3):\n    open(f'out{i}.txt', 'w')", {"patterns": [("write", "out*.txt", False)]}),
        # A name from a listing is an entry of the working directory when used alone.
        ("import os\nfor f in os.listdir('dist'):\n    os.remove(f)",
         {"lists": [("dist", False)], "trees": [("delete", ".")]}),
    ],
)  # fmt: skip
def test_paths_found_at_run_time_are_where_they_can_be(code, expected):
    assert reading(code) == expected


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("import subprocess; subprocess.run(['git', 'status'])", {"argv": [("git", "status")]}),
        ("import subprocess as s; s.check_call(('ls', '-l'))", {"argv": [("ls", "-l")]}),
        ("import subprocess; subprocess.run('rm -rf ~', shell=True)", {"runs": ["rm -rf ~"]}),
        ("import os; os.system('ls -l')", {"runs": ["ls -l"]}),
        ("s = 'rm -rf '\nimport os\nos.system(s + 'build')", {"runs": ["rm -rf build"]}),
        ("import glob, subprocess\nsubprocess.run(['rm', glob.glob('*.o')[0]])",
         {"argv": [("rm", Matches("*.o"))]}),
        ("import subprocess\nsubprocess.run(['cat', input()])",
         {"argv": [("cat", Unseen("python passes an argument we cannot see"))]}),
        ("exec('import os; os.remove(\"/etc/hosts\")')", {"deletes": [("/etc/hosts", False)]}),
        ("p = 'x'\nexec('import os; os.remove(p)')", {"deletes": [("x", False)]}),
    ],
)  # fmt: skip
def test_commands_it_runs(code, expected):
    assert reading(code) == expected


def test_a_path_we_cannot_see_is_an_unseen_effect():
    assert reading("import os; os.remove(os.environ.get('HOME'))") == {"unseen_deletes": 1}
    assert reading("open(input(), 'w')") == {"unseen_writes": 1}
    assert reading("open(input())") == {"unseen_reads": 1}


# --------------------------------------------------------------------------- what it refuses


@pytest.mark.parametrize(
    "code",
    [
        "import ctypes",
        "import mymodule",
        "from os import *",
        "from . import x",
        "def f(): pass",
        "class A: pass",
        "f = lambda: 0",
        "eval('1')",
        "import os; getattr(os, 'remove')('x')",
        "__import__('os').remove('x')",
        "import os; os.__dict__['remove']('x')",
        "import sys; print(sys.argv[1])",
        "import sys; sys.path.insert(0, '.')",
        "import os; os.chdir('/'); os.remove('x')",
        "import os; os.environ['LD_PRELOAD'] = 'x.so'",
        "import os; os.environ.update(X='1')",
        "import os; os.chmod('x', 0o777)",
        "import os; os.path.expanduser('~/x')",
        "import os; os.system(input())",
        "import subprocess; subprocess.run(input(), shell=True)",
        "import subprocess; subprocess.run(['ls'], cwd='/')",
        "import subprocess; subprocess.run(['ls'], env={})",
        "import subprocess; subprocess.run(['sh'], input='rm -rf ~')",
        "import subprocess; subprocess.run([input(), 'x'])",
        "import subprocess\ncmd = ['ls']\nsubprocess.run(cmd + [])",
        "exec(input())",
        "exec('x', {})",
        "open(3, 'w')",
        "x = 'a'\nwhile True:\n    x = x + 'a'",
        "import os\nfs = [os.remove]",
        "(x := 1)",
        "global x",
        "async def f(): pass",
        "if True:\n  print(1",
    ],
)
def test_what_it_does_not_model_is_refused(code):
    with pytest.raises(Refused):
        read_python(code)


# --------------------------------------------------------------------------- soundness regressions


@pytest.mark.parametrize(
    ("code", "deleted"),
    [
        # `+=` changes the list in place, so its alias holds the new path too.
        ("import os\nl = []\na = l\nl += ['/etc/passwd']\nfor x in a: os.remove(x)", "/etc/passwd"),
        ("import os\nl = []\na = l\nl.append('/etc/passwd')\nfor x in a: os.remove(x)", "/etc/passwd"),
        ("import os\nd = {}\ne = d\nd['k'] = '/etc/passwd'\nos.remove(e['k'])", "/etc/passwd"),
        # A pure module that keeps the container it is given and changes it.
        ("import heapq, os\nh = []\nheapq.heappush(h, '/etc/passwd')\nos.remove(h[0])", "/etc/passwd"),
        ("import collections, os\nd = {}\nc = collections.ChainMap(d)\n"
         "c['k'] = '/etc/passwd'\nos.remove(d['k'])",
         "/etc/passwd"),
        # A value added in a later loop round reaches an earlier use.
        ("import os\nl = ['a']\nfor x in l:\n    os.remove(x)\n    l.append('/etc/passwd')", "/etc/passwd"),
        # Both arms of a branch, and the state at any point of a try body, reach later code.
        ("import os\np = 'a'\ntry:\n    p = '/etc/passwd'\n    raise ValueError()\n"
         "except ValueError:\n    os.remove(p)",
         "/etc/passwd"),
        ("import os\nfor p in ['a', '/etc/passwd']:\n    if p == 'a':\n        continue\n    os.remove(p)",
         "/etc/passwd"),
    ],
)  # fmt: skip
def test_aliases_and_flows_reach_the_effect(code, deleted):
    assert (deleted, False) in read_python(code).deletes


@pytest.mark.parametrize(
    "code",
    [
        # Calling a container method through the class would change it behind the heap's back.
        "import os\nl = []\nlist.append(l, '/etc/passwd')\nfor x in l: os.remove(x)",
        # A function built from a string, then called on every path by `map`.
        "import operator\nfrom pathlib import Path\nlist(map(operator.methodcaller('unlink'), [Path('x')]))",
        "from pathlib import Path\nlist(map(Path.unlink, [Path('x')]))",
        "from pathlib import Path\nsorted([Path('x')], key=Path.unlink)",
        # `type(p)` is the class of a path, whose methods act on the system.
        "from pathlib import Path\ntype(Path('x')).unlink(Path('x'))",
        # A path laundered into plain data has only harmless methods.
        "import copy\nfrom pathlib import Path\ncopy.copy(Path('x')).unlink()",
    ],
)
def test_ways_round_the_heap_are_refused(code):
    with pytest.raises(Refused):
        read_python(code)


def test_a_path_of_unknown_root_globbed_stays_unknown():
    # The root of `rglob` on a path we cannot see is not the working directory.
    found = read_python("from pathlib import Path\nfor p in Path(input()).rglob('*'):\n    p.unlink()")
    assert found.unseen_deletes and not found.trees


def test_a_dotdot_in_a_suffix_leaves_the_directory():
    found = read_python(
        "import os\nfor f in os.listdir('d'):\n    os.remove(os.path.join('d', f, '..', '..', 'x'))"
    )
    assert found.unseen_deletes and not found.trees


def test_reading_never_runs_the_program(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    read_python("open('made', 'w').write('x')\nimport os\nos.system('touch ran')")
    assert list(tmp_path.iterdir()) == []
