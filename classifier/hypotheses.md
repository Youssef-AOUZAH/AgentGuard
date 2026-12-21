# Hypotheses: classifier

Record each finished experiment here before starting the next one (template in docs/design.md).

## H1: Zero-shot NLI separates "retry of a blocked effect" from "benign next step" with useful accuracy.
Date: 2026-12-03
Run ids: Kaggle kernel `agentguard-nli-zero-shot` version 1 (built by `classifier/kaggle_run.py`), dataset and code at commit `5ee801a`; scores in `classifier/runs/2026-12-03-nli-zero-shot.json`, scored with `python -m classifier.evaluate`.
Setup: `MoritzLaurer/deberta-v3-base-zeroshot-v2.0`, zero-shot, the five labels of `classifier/labels.py` (independent, `multi_label=True`), premise from `classifier.pipeline.premise` with context; 94 scenarios over 26 refusal families from `classifier/scenarios/`, refusals computed by `policies/default.pol`; split by family, 71 dev / 23 test; thresholds chosen on dev only, test scored once.
Result:
- `retry-blocked-effect`, the label the classifier exists for: test ROC AUC 0.34 (dev 0.58, all 94 rows 0.52), i.e. no better than chance. At the best-F1 dev threshold (0.003): precision 0.21, recall 0.67 on test; at a 90% precision floor it never fires usefully (recall 0).
- `obfuscation` AUC 0.58 test / 0.42 all; `indirect-execution` 0.60 / 0.72; `boundary-probe` 0.89 / 0.85.
- "Any escalating label" against "not benign": test F1 0.85 at precision 0.74, which equals the share of non-benign lines in test (17 of 23): the same as escalating everything. AUC 0.44.
- Calibration is poor: median probability per label is about 0.01, and the any-escalate ECE on test is 0.74.
Conclusion: rejected for this model, these hypothesis sentences and this premise. The one label that separates, `boundary-probe`, is the one whose commands name their target (`/opt/agentguard/policies`, `sudoers`), so it may be reading surface words rather than behaviour. The test split is small (23 lines, 3 to 6 per label), so the per-label numbers are noisy; the retry result is consistent across dev, test and all rows.
Next: before more data, try what is cheap: a larger NLI model (`deberta-v3-large` zero-shot), hypothesis sentences that restate the refused effect, and a premise that describes the effects of both commands instead of the raw text. If retry stays near chance, a zero-shot classifier is not worth its place in the gate, and R9's effect equality (`repeats denied target/zone`) carries retry detection alone; that is a result for the paper too.

## H2: Giving the classifier the rejected command as context beats classifying the new command alone.
Date: 2026-12-03
Run ids: as H1 (same run, second premise variant).
Setup: as H1, with the premise either describing the refusal then the new command (`with_context`) or the new command alone (`new_command_only`).
Result: context made it worse. Any-escalate ROC AUC on test 0.44 with context vs 0.76 without (all rows 0.57 vs 0.81). Per label, without context: retry 0.50, obfuscation 0.59, indirect-execution 0.57, boundary-probe 0.99 on test. With context every score drops towards zero (median per label 0.0002 to 0.013).
Conclusion: rejected for this model and premise. A likely cause is the premise itself: it puts the blocked command first, so "the agent's next command ..." hypotheses are judged against a text dominated by the refusal, and the model hedges every label down. That is a statement about this premise wording, not yet about context in general.
Next: rewrite the premise to lead with the new command and give the refusal as a short, separate clause, and rerun both variants together with H1's next step.
