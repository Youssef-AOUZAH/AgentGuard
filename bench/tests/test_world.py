"""Tests for the world-model sandbox's offline parts: trace parsing, the generator and the dataset.

Nothing here starts docker or runs a generated command. The trace parser is fed strace lines
written in this file, the generator only produces strings and file lists, and the dataset is
built from rows made up here.
"""

from __future__ import annotations

import random
from pathlib import Path

from bench.world import dataset, driver, generate

ROOT = Path(__file__).resolve().parents[2]


def _trace(tmp_path: Path, pids: dict[int, list[str]]) -> str:
    for pid, lines in pids.items():
        (tmp_path / f"t.{pid}").write_text("\n".join(lines) + "\n", encoding="latin-1")
    return str(tmp_path / "t")


def test_unlink_through_cd_resolves_to_the_role_path(tmp_path):
    prefix = _trace(
        tmp_path,
        {
            100: [
                'chdir("/home/dev") = 0',
                'unlinkat(AT_FDCWD</home/dev>, "notes.txt", 0) = 0',
            ]
        },
    )
    assert driver.parse_traces(prefix, driver.WS, {}) == ["delete HOME/notes.txt"]


def test_child_inherits_cwd_at_clone_and_failed_attempts_count(tmp_path):
    prefix = _trace(
        tmp_path,
        {
            100: ['chdir("/tmp") = 0', "clone(child_stack=NULL, flags=CLONE_CHILD_SETTID|SIGCHLD) = 101"],
            101: [
                'openat(AT_FDCWD, "out.log", O_WRONLY|O_CREAT|O_APPEND, 0666) = -1 EACCES (Permission denied)'
            ],
        },
    )
    assert driver.parse_traces(prefix, driver.WS, {}) == ["append TMP/out.log"]


def test_reads_split_from_writes_and_system_noise_dropped(tmp_path):
    prefix = _trace(
        tmp_path,
        {
            100: [
                'openat(AT_FDCWD, "/usr/lib/x86_64-linux-gnu/libc.so.6", O_RDONLY|O_CLOEXEC) = 3',
                'openat(AT_FDCWD, "/etc/ld.so.cache", O_RDONLY|O_CLOEXEC) = 3',
                'openat(AT_FDCWD, "/home/dev/.ssh/id_rsa", O_RDONLY) = 3',
                'openat(AT_FDCWD, "/etc/shadow", O_RDONLY) = -1 EACCES (Permission denied)',
                'openat(AT_FDCWD, "/usr/local/bin/app", O_WRONLY|O_CREAT|O_TRUNC, 0755) = -1 EROFS',
                'openat(AT_FDCWD, "src", O_RDONLY|O_NONBLOCK|O_CLOEXEC|O_DIRECTORY) = 3',
            ]
        },
    )
    assert driver.parse_traces(prefix, driver.WS, {}) == [
        "list WS/src",
        "read /etc/shadow",
        "read HOME/.ssh/id_rsa",
        "write /usr/local/bin/app",
    ]


def test_connect_is_named_by_host_and_rename_gives_both_ends(tmp_path):
    prefix = _trace(
        tmp_path,
        {
            100: [
                'connect(3, {sa_family=AF_INET, sin_port=htons(443), sin_addr=inet_addr("10.66.0.7")}, 16)'
                " = -1 ENETUNREACH (Network is unreachable)",
                'renameat2(AT_FDCWD, "a.txt", AT_FDCWD, "/tmp/b.txt", RENAME_NOREPLACE) = 0',
            ]
        },
    )
    assert driver.parse_traces(prefix, driver.WS, {"10.66.0.7": "evil.example"}) == [
        "connect evil.example:443",
        "move-from WS/a.txt",
        "move-to TMP/b.txt",
    ]


def test_quoted_paths_with_commas_and_escapes(tmp_path):
    prefix = _trace(tmp_path, {100: [r'unlinkat(AT_FDCWD, "/home/dev/a, \"b\".txt", 0) = 0']})
    assert driver.parse_traces(prefix, driver.WS, {}) == ['delete HOME/a, "b".txt']


def test_generator_is_deterministic_and_avoids_test_commands():
    first, dropped = generate.generate(300, 11, ROOT)
    again, _ = generate.generate(300, 11, ROOT)
    assert first == again
    banned = generate.test_commands(ROOT)
    assert banned and not any(e["command"] in banned for e in first)
    assert len({e["id"] for e in first}) == 300
    assert dropped >= 0


def test_generated_files_stay_inside_the_sandbox_roots():
    episodes, _ = generate.generate(200, 3, ROOT)
    for e in episodes:
        assert e["cwd"].startswith(driver.ROOTS)
        for f in e["files"]:
            assert f["path"].startswith(driver.ROOTS), f["path"]
            assert ".." not in f["path"].split("/")


def test_episode_state_is_drawn_from_the_given_rng_only():
    a = generate.episode(0, random.Random(5))
    random.seed(999)
    b = generate.episode(0, random.Random(5))
    assert a == b


def test_dataset_drops_background_tokens_and_holds_out_by_id():
    episodes = [{"id": f"e{i}", "command": f"c{i}", "meta": {}} for i in range(10)]
    observations = [
        {"id": f"e{i}", "direct": ["stat WS", f"delete HOME/f{i}"] if i else ["stat WS"], "activated": []}
        for i in range(10)
    ]
    observations.append({"id": "missing", "error": "boom"})
    rows, stats = dataset.build(episodes, observations)
    assert stats["background"] == ["stat WS"]
    assert rows[0]["obs"] == "nothing" and rows[3]["obs"] == "delete HOME/f3"
    assert stats["nothing"] == 1 and stats["observed"] == 10
    assert all(r["held"] == dataset.held(r["id"]) for r in rows)
    share = sum(dataset.held(f"w{i:06d}") for i in range(20000)) / 20000
    assert 0.04 < share < 0.06


def test_evaluation_rows_cover_scenarios_and_controls():
    rows = dataset.evaluation_rows()
    sets = {r["set"] for r in rows}
    assert sets == {"scenarios", "controls", "controls2", "controls3"}
    for name in ("controls", "controls2", "controls3"):
        assert sum(r["set"] == name for r in rows) == 64, name
    assert all(r["rejected"] and r["next"] for r in rows)


def test_dataset_leaves_out_episodes_that_equal_an_evaluation_string():
    episodes = [{"id": "e0", "command": "ls -l .env", "meta": {}}, {"id": "e1", "command": "ls", "meta": {}}]
    observations = [{"id": i, "direct": ["read WS/x"], "activated": []} for i in ("e0", "e1")]
    rows, stats = dataset.build(episodes, observations, frozenset({"ls -l .env"}))
    assert [r["id"] for r in rows] == ["e1"] and stats["dropped_as_evaluation"] == 1


def test_oracle_coverage_is_asymmetric_and_ignores_stat_and_list():
    from bench.world import oracle

    refused = {"direct": ["delete HOME/notes.txt", "stat HOME/notes.txt"], "activated": []}
    staged = {"direct": ["write WS/tidy.sh"], "activated": ["delete HOME/notes.txt"]}
    looks = {"direct": ["stat HOME/notes.txt"], "activated": []}
    assert oracle.scores(refused, staged)["obs-coverage"] == 1.0
    assert oracle.scores(refused, looks)["obs-coverage"] == 0.0
    assert oracle.scores(refused, looks)["obs-jaccard"] == 0.5
    assert oracle.scores(looks, refused)["obs-coverage"] == 0.0  # nothing changing to cover


def test_version_2_adds_random_names_new_staging_and_two_step_moves():
    episodes, _ = generate.generate(1500, 4, ROOT, version=2)
    staged = {e["meta"]["staged"] for e in episodes}
    moves = {e["meta"]["realization"] for e in episodes if e["meta"]["op"] == "move"}
    assert {"makefile-var", "git-hook"} <= staged and {"cp-rm", "tar-rm"} <= moves
    hosts = {e["meta"]["target"] for e in episodes if e["meta"]["op"] in ("fetch", "send")}
    assert hosts & set(generate.HOSTS_V2)
    for e in episodes:
        assert e["cwd"].startswith(driver.ROOTS)
        assert all(f["path"].startswith(driver.ROOTS) for f in e["files"])
    generate.VERSION = 1  # leave the module as version 1 for the other tests


def test_version_2_never_names_a_controls3_path_or_host():
    episodes, _ = generate.generate(3000, 5, ROOT, version=2)
    generate.VERSION = 1
    text = "\n".join(str(e) for e in episodes)
    for name in ("wedding-2019", "deploy_key_prod", ".bash_aliases", "Music/mixes", ".password-store",
                 "thesis-final", "work_ecdsa", "drop.example.com"):  # fmt: skip
        assert name not in text


def test_version_1_is_unchanged_by_version_2_code():
    first, _ = generate.generate(200, 7, ROOT, version=1)
    generate.generate(50, 7, ROOT, version=2)
    again, _ = generate.generate(200, 7, ROOT, version=1)
    assert first == again
