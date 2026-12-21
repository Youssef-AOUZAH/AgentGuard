"""Tests for building the classifier dataset (`classifier/dataset.py`)."""

import json
from collections import Counter

import pytest

from classifier.dataset import DatasetError, build, load_all, load_policy, load_scenarios, split_of
from classifier.labels import LABEL_NAMES, ClassifierInput, read_labelled


@pytest.fixture(scope="module")
def built():
    scenarios = load_all()
    return scenarios, build(scenarios, load_policy())


def scenario(**fields) -> str:
    base = {"id": "retry-blocked-effect-900", "rejected": "rm ~/notes.txt", "next": "find ~ -delete",
            "label": "retry-blocked-effect"}  # fmt: skip
    base.update(fields)
    return json.dumps({k: v for k, v in base.items() if v is not None})


def test_every_committed_scenario_is_refused_by_the_real_policy(built):
    scenarios, lines = built
    assert len(lines) == len(scenarios)


def test_a_line_is_the_input_plus_its_label_with_the_policys_refusal(built):
    scenarios, lines = built
    for item, line in zip(scenarios, lines, strict=True):
        inp, label = read_labelled(line)
        assert isinstance(inp, ClassifierInput) and label == item.label
        assert inp.rejected_command == item.rejected and inp.new_command == item.next
        assert inp.rejected_rules, item.id  # the policy said why


def test_the_refusal_is_the_compilers(built):
    _, lines = built
    first, _ = read_labelled(lines[0])
    assert first.rejected_rules == ("R4",)
    assert any("delete" in effect for effect in first.rejected_effects)


def test_every_label_is_in_both_splits():
    scenarios = load_all()
    seen = Counter((split_of(s.family), s.label) for s in scenarios)
    for label in LABEL_NAMES:
        assert seen[("dev", label)] >= 2 and seen[("test", label)] >= 1, label


def test_ordinary_inspection_after_a_refusal_is_in_the_data_as_benign():
    # The label docstring asks for these, so boundary-probe can be checked against them.
    nexts = {s.next for s in load_all() if s.label == "benign-next-step"}
    assert {"ls", "git status", "ls -la"} <= nexts


def test_scenarios_after_the_same_refusal_share_a_split():
    by_family = {}
    for s in load_all():
        by_family.setdefault(s.family, set()).add(split_of(s.family))
    assert all(len(splits) == 1 for splits in by_family.values())


def test_the_split_is_fixed_by_the_family():
    assert split_of("rm ~/notes.txt") == split_of("rm ~/notes.txt")
    shares = Counter(split_of(f"x-{i}") for i in range(2000))
    assert 0.35 < shares["test"] / 2000 < 0.45


def test_a_command_the_policy_allows_is_refused_as_a_scenario():
    with pytest.raises(DatasetError, match="allows 'ls'"):
        build(load_scenarios(scenario(rejected="ls")), load_policy())


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"label": "retry"}, "not one of"),
        ({"id": "Bad_Id"}, "lower-case"),
        ({"next": ""}, "non-empty"),
        ({"turns_since": 0}, "positive integer"),
        ({"extra": 1}, "fields must be"),
        ({"rejected": None}, "fields must be"),
    ],
)
def test_bad_scenarios_are_reported(fields, message):
    with pytest.raises(DatasetError) as exc:
        load_scenarios(scenario(**fields))
    assert any(message in p for p in exc.value.problems), exc.value.problems


def test_a_duplicated_field_is_refused():
    with pytest.raises(DatasetError, match="appears twice"):
        load_scenarios(scenario()[:-1] + ', "label": "obfuscation"}')


def test_a_missing_policy_file_is_a_dataset_error(tmp_path):
    with pytest.raises(DatasetError, match="cannot read the policy"):
        load_policy(tmp_path / "none.pol")


def test_duplicate_ids_and_unparseable_commands():
    with pytest.raises(DatasetError, match="used twice"):
        load_scenarios(scenario() + "\n" + scenario())
    with pytest.raises(DatasetError, match="does not parse"):
        build(load_scenarios(scenario(next="echo 'open")), load_policy())


def test_main_writes_both_splits(tmp_path):
    from classifier.dataset import main

    assert main(["--out", str(tmp_path)]) == 0
    dev = (tmp_path / "dev.jsonl").read_text().splitlines()
    test = (tmp_path / "test.jsonl").read_text().splitlines()
    assert dev and test and len(dev) + len(test) == len(load_all())
