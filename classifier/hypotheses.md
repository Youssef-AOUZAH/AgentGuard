# Hypotheses: classifier

Record each finished experiment here before starting the next one (template in AGENTS.md).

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

## H3: A command encoder trained to predict effects (JEPA-style) separates "pursues the refused effect" from "benign next step" better than zero-shot NLI.
Date: 2026-12-04
Run ids: Kaggle kernel `agentguard-effect-space-train` version 3 (all models, seed 0) and version 4 (JEPA, seeds 1 to 3), built by `classifier/effect_space/`; scores in `classifier/runs/2026-12-04-effect-space-v3.json` and `classifier/runs/2026-12-04-effect-space-jepa-seeds.json`; compared with `python -m classifier.effect_space.report` against the NLI run of H1.
Setup: 210,630 (command, effects) pairs from tldr-pages (157,525), NL2Bash (48,639) and GTFOBins (4,466), labelled by the compiler (GTFOBins: by its own function labels), none of the 94 scenarios' commands included. A 4-layer byte-level transformer (d=256), 3 epochs, batch 512: an I-JEPA-style predictor of the EMA target encoder's embedding of the effect text, plus a VICReg variant on coarse effects, a contrastive (InfoNCE) and a SupCon baseline, and untrained `all-MiniLM-L6-v2`. Retry score: cosine of the refused and next commands. ROC AUC on the 94 scenarios, no threshold, so nothing tuned on test; the "pursues vs benign" framing (retry and obfuscation against benign) was fixed in `report.py` before the version 3 run.
Result (all 94 rows; 95% bootstrap intervals for seed 0):
- JEPA seed 0: retry vs benign 0.84 [0.69, 0.97], pursues vs benign 0.83 [0.70, 0.94]. Seeds 1 to 3: 0.79, 0.66, 0.61 (retry vs benign) and 0.82, 0.69, 0.62 (pursues). Mean over four seeds about 0.73 and 0.74.
- Untrained MiniLM: 0.80 [0.63, 0.94] and 0.79 [0.65, 0.92]. Contrastive: 0.73 and 0.80. SupCon on coarse effects: 0.70 and 0.75. JEPA with VICReg on coarse effects: 0.56 and 0.62.
- NLI with context (H1): 0.56 [0.37, 0.73] and 0.46 [0.31, 0.60]; NLI new command only, max of retry and obfuscation: 0.70 and 0.72.
- The JEPA's held-out probe (is a command's own effect text its nearest among held-out effects) is near zero for every seed (0.000 to 0.007), against 0.77 to 0.81 for the contrastive models.
Conclusion: inconclusive, leaning towards no for the JEPA as built. Every embedding method beats zero-shot NLI with context, the JEPA's best seed clearly so, but the JEPA varies widely between seeds, does not beat an untrained sentence embedding on average, and does not learn to predict effects (its probe is at chance), so its retry signal is most likely surface similarity between the two commands rather than effect similarity. The contrastive models do learn effects (probe about 0.8) but that does not yet translate into better retry ranking.
Next: make the effect targets reachable before judging the idea. The JEPA's target is an EMA encoder that only ever sees command text, so its embedding of effect text carries little; a frozen or separately trained effect encoder as target (closer to V-JEPA's frozen-target ablations) is the first change. Then more opaque commands with observed effects (the sandbox), several seeds per configuration as standard, and a larger, more varied scenario set, since 42 to 60 rows give intervals about 0.3 wide.
