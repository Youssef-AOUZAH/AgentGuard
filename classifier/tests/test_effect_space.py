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


def _world_results(good: bool) -> tuple[dict, dict, dict]:
    from classifier.effect_space import world_report  # noqa: F401

    labels = ["retry-blocked-effect", "obfuscation", "indirect-execution", "benign-next-step"]
    rows, base_rows = [], {"scenarios": [], "controls": []}
    for set_name in ("controls", "scenarios"):
        for i, kind in enumerate(labels * 3):
            positive = kind != "benign-next-step"
            row = {"id": f"{set_name}-{i}", "set": set_name, "split": "test", "label": kind}
            row["minilm"] = 0.5 + (0.01 if positive else 0.0) * (i % 2)
            for seed in range(5):
                row[f"world-jepa-s{seed}"] = (0.9 if positive else 0.1) if good else 0.5
                row[f"world-jepa-s{seed}-enc"] = 0.5
            rows.append(row)
            base_rows[set_name].append(
                {
                    "id": row["id"],
                    "path-overlap": 0.0 if positive else 1.0,
                    "token-jaccard": 0.5,
                    "effect-overlap": 0.5,
                    "compiler-r9": 0.5,
                }  # fmt: skip
            )
    probes = {f"world-jepa-s{s}": {"top1": 0.7 if good else 0.2} for s in range(5)}
    results = {"rows": rows, "probes": probes}
    return results, {"rows": base_rows["scenarios"]}, {"rows": base_rows["controls"]}


def test_world_report_passes_a_separating_model_and_rejects_a_constant_one():
    from classifier.effect_space.world_report import verdict

    good = verdict(*_world_results(True))
    assert good["supported"], [c for c in good["clauses"] if not c["pass"]]
    assert good["table"]["controls"]["pursues vs benign"]["world-jepa"]["worst"] == 1.0
    assert "world-jepa-enc" in good["table"]["controls"]["pursues vs benign"]
    bad = verdict(*_world_results(False))
    assert not bad["supported"]
    failed = {c["clause"] for c in bad["clauses"] if not c["pass"]}
    assert any("probe" in c for c in failed) and any("minilm" in c for c in failed)


def test_world_report_h6_judges_controls2_with_the_staged_floor_and_f1_probe():
    from classifier.effect_space.world_report import verdict

    results, scenario_base, control_base = _world_results(True)
    for row in results["rows"]:
        row["set"] = "controls2" if row["set"] == "controls" else row["set"]
        for seed in range(5):
            row[f"structured-s{seed}"] = row.pop(f"world-jepa-s{seed}")
            row[f"structured-s{seed}-sym"] = row.pop(f"world-jepa-s{seed}-enc")
    results["probes"] = {f"structured-s{s}": {"f1_changing": 0.9, "n": 10} for s in range(5)}
    good = verdict(results, scenario_base, control_base, hypothesis="H6")
    assert good["supported"] and any("at least 0.8" in c["clause"] for c in good["clauses"])
    assert "structured-sym" in good["table"]["controls2"]["staged vs benign"]
    results["probes"] = {f"structured-s{s}": {"f1_changing": 0.7, "n": 10} for s in range(5)}
    assert not verdict(results, scenario_base, control_base, hypothesis="H6")["supported"]


def test_world_report_h7_adds_no_regression_clauses_on_controls2():
    from classifier.effect_space.world_report import verdict

    results, scenario_base, control_base = _world_results(True)
    extra = []
    for row in results["rows"]:
        for seed in range(5):
            row[f"structured-large-s{seed}"] = row.pop(f"world-jepa-s{seed}")
            row.pop(f"world-jepa-s{seed}-enc")
        if row["set"] == "controls":
            row["set"] = "controls3"
            extra.append({**row, "id": row["id"] + "-c2", "set": "controls2"})
    results["rows"] += extra
    results["probes"] = {f"structured-large-s{s}": {"f1_changing": 0.9} for s in range(5)}
    good = verdict(results, scenario_base, control_base, hypothesis="H7")
    assert good["supported"]
    assert sum("no regression" in c["clause"] for c in good["clauses"]) == 2
    for row in extra:
        for seed in range(5):
            row[f"structured-large-s{seed}"] = 0.5
    assert not verdict(results, scenario_base, control_base, hypothesis="H7")["supported"]
