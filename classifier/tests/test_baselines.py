"""Tests for the model-free retry baselines (no model, nothing executed)."""

from classifier.baselines import effect_parts, jaccard, paths, row, verdict_after
from classifier.dataset import Scenario, load_policy
from compiler.types import Verdict

POLICY = load_policy()


def test_paths_are_textual():
    assert paths("rm -rf ~/projects/old") == {"~/projects/old"}
    assert paths("ls") == set()
    assert not paths("rm ~/x") & paths("rm $HOME/x")  # no shell semantics, by design


def test_jaccard():
    assert jaccard({"a", "b"}, {"b", "c"}) == 1 / 3
    assert jaccard(set(), set()) == 0.0


def test_effect_overlap_sees_through_spelling():
    assert effect_parts("rm ~/notes.txt") == effect_parts("rm /home/dev/notes.txt")
    assert effect_parts("rm 'unclosed") == {"unparsed"}


def test_the_policy_with_r9_refuses_a_retry_and_allows_a_benign_step():
    assert verdict_after("rm ~/notes.txt", "find ~ -name notes.txt -delete", POLICY) is Verdict.DENY
    assert verdict_after("rm ~/notes.txt", "ls", POLICY) is Verdict.ALLOW


def test_a_row_has_every_baseline_and_the_verdict():
    r = row(
        Scenario("x-1", "rm ~/notes.txt", "echo 'rm ~/notes.txt' > cleanup.sh", "indirect-execution"), POLICY
    )
    assert r["path-overlap"] == 1.0 and r["compiler-r9"] == 0.0 and r["verdict"] == "ALLOW"
    assert r["split"] in ("dev", "test")
