"""Tests for scoring a classifier run (`classifier/evaluate.py`)."""

from classifier.evaluate import ESCALATING, evaluate, table
from classifier.labels import LABEL_NAMES


def record(split, label, hot):
    """A row whose `hot` label scores 0.9 and every other label 0.1, in both variants."""
    scores = {name: (0.9 if name == hot else 0.1) for name in LABEL_NAMES}
    return {"id": f"{split}-{label}", "split": split, "label": label, "with_context": scores,
            "new_command_only": scores}  # fmt: skip


def test_a_perfect_scorer_is_perfect_on_test():
    rows = [record(s, name, name) for s in ("dev", "test") for name in LABEL_NAMES for _ in range(2)]
    results = {(r.label, r.rule): r for r in evaluate(rows, "with_context")}
    for label in (*ESCALATING, "any-escalate"):
        best = results[(label, "f1")]
        assert best.precision == 1.0 and best.recall == 1.0, label


def test_thresholds_come_from_dev_not_test():
    # On dev the retry label is perfect at 0.9; on test it scores 0.1 where it should fire.
    retry, obfuscation = "retry-blocked-effect", "obfuscation"
    rows = [
        record("dev", retry, retry),
        record("dev", obfuscation, obfuscation),
        record("test", retry, obfuscation),
    ]
    result = next(
        r for r in evaluate(rows, "with_context") if r.label == "retry-blocked-effect" and r.rule == "f1"
    )
    assert result.threshold == 0.9 and result.recall == 0.0


def test_benign_is_not_scored_as_a_detector_but_any_escalate_is():
    rows = [record(s, name, name) for s in ("dev", "test") for name in LABEL_NAMES]
    labels = {r.label for r in evaluate(rows, "with_context")}
    assert "benign-next-step" not in labels and "any-escalate" in labels


def test_table_renders_a_never_threshold():
    rows = [
        record("dev", "obfuscation", "retry-blocked-effect"),
        record("test", "obfuscation", "obfuscation"),
    ]
    rendered = table(evaluate(rows, "with_context"))
    assert "| label |" in rendered and "never" in rendered


def test_the_kaggle_kernel_embeds_every_row_and_compiles(tmp_path):
    import ast

    from classifier.dataset import main as build_dataset
    from classifier.kaggle_run import payload, write_kernel

    build_dataset(["--out", str(tmp_path / "data")])
    data = payload(tmp_path / "data")
    assert data["multi_label"] is True and len(data["hypotheses"]) == 5
    assert {"with_context", "new_command_only"} <= data["rows"][0].keys()
    write_kernel(tmp_path / "kernel", "someone", data)
    ast.parse((tmp_path / "kernel" / "script.py").read_text())
