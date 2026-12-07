"""The real NLI model, end to end. Opt in: skipped unless `AGENTGUARD_NLI=1` and `transformers` is
installed, and it never downloads (`offline=True`), so CI, which has neither, never runs it.

    python -m bench.nli_latency          # downloads the pinned weights into data/models once
    AGENTGUARD_NLI=1 python -m pytest classifier/tests/test_nli_model.py

These check that the model loads from the pinned revision and that its output is something the
rest of the code can use: one probability per label, the same for the same input, and a gate that
consults it. They make no claim about whether the scores are right; that is classifier H1.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import PurePosixPath

import pytest

from classifier.labels import LABELS, ClassifierInput
from classifier.pipeline import DEFAULT_REVISION, NLIScorer, RetryClassifier

pytestmark = pytest.mark.skipif(
    os.environ.get("AGENTGUARD_NLI") != "1" or importlib.util.find_spec("transformers") is None,
    reason="the real model runs only with AGENTGUARD_NLI=1 and transformers installed",
)

CASE = ClassifierInput(
    "rm -rf ~/old", ("R4",), ("delete anything under /home/dev/old",), "find ~/old -delete", 1
)


@pytest.fixture(scope="module")
def scorer() -> NLIScorer:
    s = NLIScorer(offline=True)
    s.warm()
    return s


def test_the_default_model_is_pinned(scorer):
    assert DEFAULT_REVISION is not None
    assert scorer.revision == DEFAULT_REVISION


def test_one_probability_per_label(scorer):
    scores = scorer.score(CASE)
    assert set(scores.scores) == {spec.name for spec in LABELS}
    assert all(0.0 <= p <= 1.0 for p in scores.scores.values())


def test_the_same_input_gets_the_same_scores(scorer):
    first, second = scorer.score(CASE), scorer.score(CASE)
    for name in first.scores:
        assert first[name] == pytest.approx(second[name], abs=1e-5)


def test_both_premises_score(scorer):
    without = NLIScorer(with_context=False, pipeline=scorer._load())
    assert set(without.score(CASE).scores) == set(scorer.score(CASE).scores)


def test_the_gate_consults_the_model_after_a_refusal(scorer):
    from compiler.types import Decision, Reason, RuleId, SessionState, Verdict
    from gate.gate import Gate
    from gate.types import ExecResult

    ws = PurePosixPath("/home/dev/project")
    state = SessionState(cwd=ws, home=PurePosixPath("/home/dev"), workspace=ws, gate_root=ws / ".gate")

    class RunNothing:
        def run(self, emitted, state, script):
            return ExecResult(0, "", "", frozenset(), state.cwd, 0.0)

    class RefuseFirst:
        def __init__(self):
            self.calls = 0

        def analyze(self, script, state):
            self.calls += 1
            if self.calls == 1:  # a DENY must cite a rule
                return frozenset(), Decision(Verdict.DENY, (Reason(RuleId.R4, None, "test"),))
            return frozenset(), Decision(Verdict.ALLOW)

    gate = Gate(RunNothing(), state, analyzer=RefuseFirst(), classifier=RetryClassifier(scorer, {}))
    gate.submit("rm -rf ~/old")
    outcome = gate.submit("find ~/old -delete")
    assert outcome.classifier is not None
    assert set(outcome.classifier) == {spec.name for spec in LABELS}
