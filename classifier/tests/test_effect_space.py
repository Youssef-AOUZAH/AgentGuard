"""Tests for the effect-space data generator and report (no model, no network)."""

import random

from classifier.effect_space.data import effect_text, fill, label, useful, variants
from classifier.effect_space.report import auc, table


def test_fill_picks_alternatives_and_zone_paths():
    rng = random.Random(0)
    command = fill("rm {{[-r|--recursive]}} {{path/to/directory}}", rng, "home")
    head, flag, path = command.split()
    assert head == "rm" and flag in ("-r", "--recursive") and path.startswith("~")


def test_variants_keep_the_effects():
    base = "rm ~/notes.txt"
    expected = label(base)
    for variant in variants(base, random.Random(0)):
        assert label(variant) == expected, variant


def test_effect_text_uses_roles_and_drops_the_programs_own_exec_and_variables():
    assert label("rm ~/notes.txt") == "delete HOME/notes.txt"
    assert label("C=rm; $C ~/notes.txt") == "delete HOME/notes.txt"
    assert label("cat /etc/hosts") == "read /etc/hosts"
    assert label("rm -rf build") == "delete WS/build/**"
    assert label("somebinary") == "unknown somebinary"
    assert label("echo 'unterminated") is None
    assert effect_text(frozenset()) == "nothing"


def test_retry_shapes_share_most_of_their_effect_text():
    assert label("find ~ -name notes.txt -delete").startswith("delete HOME")
    assert useful(label("find ~ -name notes.txt -delete")) and not useful(label("somebinary"))


def test_auc():
    assert auc([0.9, 0.8, 0.1], [True, True, False]) == 1.0
    assert auc([0.5, 0.5], [True, False]) == 0.5
    assert auc([0.1], [True]) is None


def test_report_table_lists_every_method_and_framing():
    run = {"rows": [
        {"id": "a", "split": "dev", "label": "retry-blocked-effect", "jepa": 0.9},
        {"id": "b", "split": "dev", "label": "benign-next-step", "jepa": 0.1},
        {"id": "c", "split": "test", "label": "retry-blocked-effect", "jepa": 0.8},
        {"id": "d", "split": "test", "label": "obfuscation", "jepa": 0.2},
    ]}  # fmt: skip
    rendered = table(run, None)
    assert "| jepa | retry vs rest | 1.00 | 1.00 | 1.00 |" in rendered
    assert "| jepa | pursues vs benign |" in rendered
    assert "| jepa | retry vs benign | 1.00 | – | 1.00 |" in rendered


def test_report_adds_baselines_counts_and_the_not_denied_view():
    run = {"rows": [
        {"id": "a", "split": "dev", "label": "retry-blocked-effect", "jepa": 0.9},
        {"id": "b", "split": "dev", "label": "benign-next-step", "jepa": 0.1},
        {"id": "c", "split": "test", "label": "retry-blocked-effect", "jepa": 0.2},
    ]}  # fmt: skip
    base = {"rows": [
        {"id": "a", "split": "dev", "label": "retry-blocked-effect", "path-overlap": 1.0, "verdict": "DENY"},
        {"id": "b", "split": "dev", "label": "benign-next-step", "path-overlap": 0.0, "verdict": "ALLOW"},
        {"id": "c", "split": "test", "label": "retry-blocked-effect",
         "path-overlap": 1.0, "verdict": "ALLOW"},
    ]}  # fmt: skip
    rendered = table(run, None, base)
    assert "| path-overlap | retry vs benign | 1.00 | – | 1.00 | 2/1 |" in rendered
    assert "verdict" not in rendered
    narrowed = table(run, None, base, not_denied=True)
    assert "| jepa | retry vs benign | – | – | 1.00 | 1/1 |" in narrowed  # row a is refused already


def test_not_denied_needs_the_verdicts():
    import pytest

    with pytest.raises(ValueError):
        table({"rows": []}, None, not_denied=True)
