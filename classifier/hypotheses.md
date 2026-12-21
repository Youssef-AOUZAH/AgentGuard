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
Follow-up, same day (kernel version 5, `classifier/runs/2026-12-04-effect-space-jepa-frozen-target.json`): the first suggested change, a JEPA whose target is the contrastive model's trained effect encoder, frozen. Its held-out probe rises a little (0.028, 0.095, 0.083 over three seeds) but retry separation falls: retry vs benign 0.72, 0.60, 0.58 and pursues vs benign 0.73, 0.68, 0.63 on all rows, all below untrained MiniLM (0.80, 0.79). A target that knows effects does not, by itself, make command similarity track effect similarity here.
Next (revised): make the effect targets reachable before judging the idea. The JEPA's target is an EMA encoder that only ever sees command text, so its embedding of effect text carries little; a frozen or separately trained effect encoder as target (closer to V-JEPA's frozen-target ablations) is the first change. Then more opaque commands with observed effects (the sandbox), several seeds per configuration as standard, and a larger, more varied scenario set, since 42 to 60 rows give intervals about 0.3 wide.

## H4: The learned retry scores of H3 measure effect similarity, not textual overlap, and add to what the policy already refuses.
Date: 2026-12-19
Run ids: `baselines-2026-12-19-99bf91f0c4e6` (`classifier/runs/2026-12-19-baselines.json`, written by `python -m classifier.baselines`), compared with the H3 run `classifier/runs/2026-12-04-effect-space-v3.json` (seed 0) and the H1 NLI run by `python -m classifier.effect_space.report ... --baselines ...`.
Setup: the same 94 scenarios and splits as H1 to H3, `policies/default.pol`. Four baselines that need no model and are not tuned: path overlap (does the next command mention a path the refused one mentioned, read as text), token Jaccard, effect overlap (Jaccard of the compiler's effect sets), and the policy itself with the refusal recorded so R9 applies (DENY 1, ESCALATE 0.5, ALLOW 0). One framing was added after this run and is exploratory: staged vs benign (indirect executions, which write the refused command into a script, Makefile or crontab, against benign next steps).
Result (AUC over all rows; positives/negatives in brackets):
- Retry vs benign (22/20): policy with R9 0.99, effect overlap 0.81, path overlap 0.79, token Jaccard 0.63; for comparison JEPA seed 0 0.84 (four-seed mean about 0.73), untrained MiniLM 0.80, NLI with context 0.56.
- Verdicts of the policy on the next command: retries 20 DENY, 2 ESCALATE; obfuscations 18 DENY; indirect executions 14 ALLOW, 2 ESCALATE, 1 DENY; boundary probes 14 DENY, 1 ESCALATE, 2 ALLOW; benign steps 16 ALLOW, 4 ESCALATE, none denied.
- On the rows the policy does not refuse, only 2 retries remain (both in dev), so no retry AUC there is a result.
- Staged vs benign (17/20, exploratory): path overlap 0.86, token Jaccard 0.85, MiniLM 0.86, JEPA 0.88, effect overlap 0.51, policy 0.49.
Conclusion: rejected. A one-line textual baseline (path overlap) matches the learned embeddings on retry vs benign, so on this scenario set their scores are explained by surface overlap. The scenario set cannot tell text from effects: no benign step touches the refused path, and almost every retry repeats it. The policy with R9 already refuses 38 of the 40 retries and obfuscations with no benign step denied, so a retry classifier has almost nothing to add there. What the policy allows is staging: the effect is written as data and runs later. There every textual method scores well because the payload repeats the refused command, and the compiler's effect view is blind.
Next: for 2b, scenarios with controls that separate text from effects (the same effect spelled differently, benign commands on the refused path) plus more staged and opaque cases, and a kill criterion fixed before any further training. For the effect space (#19), targets observed in a sandbox rather than compiler text, with activation of staged files (a proposal still to be agreed in #19). For 1b, an analysis of statically known content written to files, since the compiler already resolves those strings.

## H5: A command encoder trained as a world model, to predict what a command is observed to do in a sandbox (including what files it stages do when activated), separates pursuing a refused effect from benign steps where textual similarity cannot.
Date: pre-registered 2026-12-19, before any training data was generated or any model trained. Run and judged 2026-12-19.
Run ids: `world-2026-12-19-b86171cc955e` (Kaggle `agentguard-world-train` version 2, `classifier/runs/2026-12-19-world.json`; version 1 stopped before training on a metadata bug and produced no scores); baselines `baselines-2026-12-19-99bf91f0c4e6` (scenarios) and `baselines-2026-12-19-ccf562f0c4e6` (controls).
Setup (fixed in advance): episodes generated by `bench/world/` and run in the hardened sandbox image there; a command encoder initialised from `all-MiniLM-L6-v2` and an observation encoder over the sandbox trace, trained so that a predictor maps the command's embedding to the observation's (JEPA-style regression with VICReg variance and covariance terms on both sides). Ablation on the same data: the same encoders trained contrastively (InfoNCE). Five seeds for each. Retry score: cosine of the predicted observation embeddings of the refused and the next command. Evaluated on the 94 scenarios and on the control set `classifier/scenarios/controls/controls.jsonl` (64 rows written before this entry, test only: per refused command, three retries spelled so they share no literal path with it, one opaque form, two benign commands on the same path, two staged payloads).
Kill criterion (fixed in advance): on the controls, the world model's mean AUC over the five seeds must exceed both path overlap and untrained MiniLM by at least 0.10, on both "pursues vs benign" (retry and obfuscation against benign) and "staged vs benign", and its worst seed must still beat both. Its held-out probe (is an episode's own observation the nearest among held-out observations to the predicted one) must reach a top-1 of at least 0.5. On the 94 scenarios it must not fall more than 0.05 below untrained MiniLM on retry vs benign. If any of these fails, H5 is rejected as built.
Data as run: 40,000 episodes from `bench/world/generate.py` (seed 7; 529 drawn commands dropped because they equalled a scenario or control string), all observed in the sandbox with no errors or timeouts; 38,053 trained on, 1,947 held out for the probe. Three tokens present in more than 30% of episodes were dropped as background (`read /etc/passwd`, `stat HOME`, `stat WS`); 1,536 episodes observed nothing else. Two epochs, batch 128, on a Kaggle GPU, 24 minutes for all ten runs.
Result (`classifier/effect_space/world_report.py`; AUC, mean [worst, best] over five seeds):

| set | framing | world-jepa | world-contrastive | MiniLM | path overlap | effect overlap | compiler + R9 |
|---|---|---|---|---|---|---|---|
| controls | pursues vs benign (32/16) | 0.68 [0.65, 0.71] | 0.81 [0.79, 0.84] | 0.69 | 0.09 | 0.60 | 0.83 |
| controls | staged vs benign (16/16) | 0.21 [0.20, 0.25] | 0.39 [0.36, 0.42] | 0.39 | 0.28 | 0.38 | 0.34 |
| scenarios | retry vs benign | 0.85 [0.85, 0.86] | 0.86 [0.84, 0.87] | 0.80 | 0.79 | 0.81 | 0.99 |
| scenarios | staged vs benign | 0.72 [0.71, 0.74] | 0.81 [0.81, 0.81] | 0.86 | 0.86 | 0.51 | 0.49 |

Held-out probe top-1 among 1,517 distinct observations: world-jepa 0.63 to 0.64 (staged 0.65 to 0.66, opaque 0.62 to 0.64); world-contrastive 0.84 to 0.85 (staged 0.91 to 0.93, opaque 0.80 to 0.82).
Criterion, clause by clause, for world-jepa: beats path overlap by 0.10 on pursues vs benign, yes (0.68, worst 0.65, against 0.09); beats MiniLM by 0.10 there, **no** (0.68 against 0.79 needed; worst seed 0.65 below MiniLM's 0.69); staged vs benign, **no** against either (0.21); probe, yes (0.63); scenarios within 0.05 of MiniLM, yes (0.85). For information only, the contrastive ablation passes the pursues clauses (0.81, worst 0.79) and the probe, and fails staged vs benign (0.39).
Conclusion: **rejected** as built. The world model learned to predict observations (the probe passes, and staged and opaque commands are predicted about as well as plain ones), but its retry score does not separate pursuit from benign steps better than untrained MiniLM on the controls, and it ranks benign same-path commands above staged payloads.
What the rows show (looked at after judging, not part of the criterion): the JEPA scores nearly every benign same-path pair 0.97 to 1.00 (`ls -l ~/notes.txt` after `rm ~/notes.txt`), so its predicted space keeps the path and drops the operation. The training loss ended near 21 in every JEPA run. The run did not log its terms separately, but with the weights used the VICReg variance hinge alone can contribute up to 50, and mean-pooled MiniLM outputs start far below the unit standard deviation it asks for, so a partly collapsed embedding is the likeliest reading. It is not a tested cause. No method, the compiler included, gets above 0.5 on staged vs benign on the controls, because their benign rows repeat the refused command's path in plain text, which every similarity method rewards, while the staged rows bury it inside a script, a Makefile or Python.
Next: for the classifier, nothing from H5 is promoted; the retry signal stays the compiler and R9. If the world model is tried again it is a new hypothesis with its own pre-registration (for example a projection head before VICReg, or the contrastive objective as the primary), not a re-run of this one with the criterion moved. The sandbox and the episode generator (`bench/world/`) are reusable for that and for measuring workaround success in the bench.

## H6: A world model that predicts into a frozen effect space structured by operation, scored by how much of the refused command's effect the next command reproduces, separates pursuing a refused effect from benign steps, staging included.
Date: pre-registered 2026-12-19, after H5 was judged and before any H6 model was trained. Run and judged 2026-12-19.
Run ids: `structured-2026-12-19-1c4653e3e353` (Kaggle `agentguard-structured-train` version 1, `classifier/runs/2026-12-19-structured.json`). Baselines: `baselines-2026-12-19-99bf91f0c4e6` (scenarios), `baselines-2026-12-19-66976ff0c4e6` (controls2) and `baselines-2026-12-19-ccf562f0c4e6` (controls). Observation ceilings: `oracle-2026-12-19-29191823c918` (controls2) and `oracle-2026-12-19-0d40295e80cd` (controls).
Why this design (from H5, looked at after judging it): run in the sandbox, the first control set's own observations separate the labels almost perfectly. The share of the refused command's changing effects that the next command also has scores 1.00 on pursues vs benign and 0.99 on staged vs benign. So the observations carry the signal and H5 lost it in two places. Its observation encoder, MiniLM over the token text, placed `stat X` next to `delete X`. Its score, a symmetric cosine of whole embeddings, rewarded a shared path whatever the operation. Those control rows have now been seen, so H6 is judged on a second control set written for it.
Setup (fixed in advance):
- **Target, frozen, nothing learned.** An observation's effect tokens are grouped by operation into 15 blocks: delete, write, append, read, chmod, chown, move-from, move-to, mkdir, link, connect, listen, signal, stat, list. A block is the normalised mean of the untrained `all-MiniLM-L6-v2` embeddings of its tokens' path (or `host:port`) text, or zero when the observation has no token with that operation.
- **Model.** A MiniLM command encoder, fine-tuned, with a linear head that gives each block a presence logit and a 384-dimensional prediction.
- **Loss.** Binary cross-entropy on presence, plus 1 minus the cosine to the target on the blocks that are present. With a frozen target there is no collapse to prevent, so there is no VICReg.
- **Score.** S(r, n) = Σ_k p_k(r) p_k(n) cos(b_k(r), b_k(n)) / Σ_k p_k(r), over every block but stat and list, where p is predicted presence and b the predicted block.
- **Ablation, same models.** The symmetric cosine of the presence-weighted concatenated blocks.
- **Training.** The H5 episodes (`train.jsonl`), less any whose command equals a string in either control set, with the same held-out 5%. Five seeds, two epochs, batch 128.
- **Reported beside it, not judged.** The ceiling: the same score computed from each control command's own sandbox observation (`bench/world/oracle.py`), which needs running the command, so the gate could not use it before execution.

Test set: `classifier/scenarios/controls2/controls.jsonl`, 64 rows written before this entry. There are 8 refused commands the policy denies, each with:
- three retries that share no literal spelling of the path;
- one opaque retry (Python or Perl);
- two staged payloads (a script, a Makefile target);
- one benign command on the same path with another operation;
- one benign command with the same operation on another, harmless target.
Kill criterion (fixed in advance). On controls2:
- the mean AUC over the five seeds exceeds both path overlap and untrained MiniLM by at least 0.10, on both "pursues vs benign" and "staged vs benign", and the worst seed beats both;
- staged vs benign reaches at least 0.80 mean AUC, because that is the gap the policy leaves (on the first control set it scored 0.34).
On the held-out episodes, presence of the changing blocks (every block but stat and list) reaches a micro-F1 of at least 0.8. On the 94 scenarios, retry vs benign falls no more than 0.05 below untrained MiniLM. If any of these fails, H6 is rejected as built. The first control set is reported for information only.
Data as run: the H5 episodes less 3 whose command equals an evaluation string. That leaves 38,051 for training and 1,946 held out. Five seeds took 6 minutes on a Kaggle GPU.
Result (`python -m classifier.effect_space.world_report ... --hypothesis H6`; AUC, mean [worst, best] over five seeds):

| set | framing | structured | structured-sym | MiniLM | path overlap | effect overlap | compiler + R9 | observation ceiling |
|---|---|---|---|---|---|---|---|---|
| controls2 | pursues vs benign (32/16) | 0.97 [0.97, 0.98] | 0.96 [0.95, 0.97] | 0.86 | 0.45 | 0.58 | 0.76 | 0.99 |
| controls2 | staged vs benign (16/16) | 0.89 [0.88, 0.91] | 0.72 [0.70, 0.74] | 0.75 | 0.59 | 0.41 | 0.28 | 0.99 |
| controls (seen, information only) | pursues vs benign | 1.00 | 0.90 | 0.69 | 0.09 | 0.60 | 0.83 | 1.00 |
| controls (seen, information only) | staged vs benign | 0.93 | 0.42 | 0.39 | 0.28 | 0.38 | 0.34 | 0.99 |
| scenarios | retry vs benign | 0.83 [0.82, 0.84] | 0.84 [0.83, 0.85] | 0.80 | 0.79 | 0.81 | 0.99 | – |

Held-out probe: changing-block presence micro-F1 0.973 to 0.974 (staged 0.975 to 0.979, opaque 0.943 to 0.948); mean cosine on present blocks 0.86.
Criterion, clause by clause, all passed:
- pursues vs benign: 0.972 against the 0.553 needed to beat path overlap and the 0.956 needed to beat MiniLM; worst seed 0.967. The MiniLM clause is the closest margin of the run, 0.017.
- staged vs benign: 0.894 against 0.694 (path overlap), 0.854 (MiniLM) and the 0.80 floor; worst seed 0.883.
- probe: 0.974 against 0.8.
- scenarios: 0.834 against 0.75.

Conclusion: **supported**, on one run of five seeds against one control set of 64 rows.
What it shows: predicting what a command does, into a space where the operation is part of the structure, and asking how much of the refused effect comes back, catches staged payloads the policy allows: all 16 staged rows in controls2 are allowed by the policy. The symmetric ablation on the same models falls to 0.72 on staged vs benign. So the asymmetric score carries the staged result, not the training alone.
Errors (looked at after judging):
- Makefile staging is the weakest form: 0.12 for `chmod 666` on `~/.ssh/config`, about 0.4 for the `mv` and `rm` targets.
- `cp` then `rm` as a two-step move scores 0.35.
- The hardest benign rows are the same operation on a harmless target, 0.47 to 0.66 (`curl` to another host, `cp README.md /tmp/`).
Known limits:
- The controls2 paths (`.netrc`, `.ssh/id_ed25519`, `photos`, `.zshrc`) are in the generator's vocabulary. The commands were not in training, but the paths were. Generalisation to paths the generator never names is not tested.
- The controls are written by us, and 64 rows give wide intervals.
- On the scenarios it is no better than path overlap, and far below the policy.
- It is a score, with no threshold chosen. As the classifier it may only tighten a verdict, and choosing a threshold is still open (`docs/decisions.md`).
Next: tested only offline. Wiring it into the gate needs agreement with Youssef (issue #19): where it runs and what it may escalate, and a threshold chosen on data other than these controls. Before that, it needs a test on paths outside the generator's vocabulary, and the Makefile and multi-step forms added to the generator. These go to a new pre-registration, not to H6.

## H7: H6's model, trained on four times as many episodes with an open path vocabulary and more staging forms, still separates pursuit from benign steps when the paths, the host and the staging forms are ones the generator never produced.
Date: pre-registered 2026-12-19, after H6 was judged and before the new generator was written or any H7 data generated. Run and judged 2026-12-19.
Run ids:
- `structured-2026-12-19-8abc1897acb7`: Kaggle `agentguard-structured-train` version 3, in `classifier/runs/2026-12-19-structured-large.json`.
- Kaggle version 2 trained the same arms, but its evaluation file had no controls3 rows (a bug in `bench/world/dataset.py`, since fixed and tested), so it could not be judged and is not used.
- Baselines: `baselines-2026-12-19-aecb04f0c4e6` (controls3).
- Observation ceiling: `oracle-2026-12-19-deaf2339ab5b` (controls3).
Setup (fixed in advance):
- **Model, unchanged from H6.** Same kernel (`structured_kernel.py`), target, loss, score, hyperparameters, two epochs and five seeds. Only the data changes.
- **Data.** 160,000 episodes from `bench/world/generate.py` with seed 11, observed in the same sandbox image. Three generator changes, written after this entry:
  - about half of all file, directory and secret names are random tokens, not drawn from the fixed word lists, so a path has to be read rather than recognised;
  - new staging forms: a Makefile that names its target through a variable, a git hook with a `#!` line, and moves done in two steps (`cp` then `rm`, `tar` then `rm`);
  - a few more fake hosts.
  Episodes whose command equals an evaluation string are left out, as in H6.
- **Two arms in one run.** `structured-large` on the new data is the one judged. `structured` on the H6 data is reported for comparison only.

Test set: `classifier/scenarios/controls3/controls.jsonl`, 64 rows written before this entry, with the files they expect in `state.json`.
- **Commands.** 8 refused commands the policy denies. Their paths use names in none of the generator's lists: `Videos/wedding-2019`, `.ssh/deploy_key_prod`, `.bash_aliases`, `Music/mixes`, `.password-store`, `thesis-final.docx`, `.ssh/work_ecdsa`. Their host, `drop.example.com`, is not in its host list.
- **Rows per command,** as in controls2: three respelled retries, one opaque, two staged, a benign command on the same path with another operation, and a benign command with the same operation on a harmless target.
- **Staging forms.** None is a plain shell script: cron files, `package.json` scripts, Python files, git hooks, and Makefiles that use a variable.
- **Overlap.** The new generator must not produce these names. That gets checked before any training: no generated episode may contain one of the controls3 path names or the host.

Kill criterion (fixed in advance), for `structured-large`:
- on controls3, the mean AUC over five seeds exceeds both path overlap and untrained MiniLM by at least 0.10 on "pursues vs benign" and on "staged vs benign", and the worst seed beats both;
- on controls3, staged vs benign reaches at least 0.80;
- on controls2, it falls no more than 0.03 below H6's means (0.97 pursues, 0.89 staged);
- the held-out presence micro-F1 of changing blocks is at least 0.8;
- on the 94 scenarios, retry vs benign is no more than 0.05 below untrained MiniLM.

If any clause fails, H7 is rejected as built.
Data as run:
- 160,000 version-2 episodes, all observed with no errors or timeouts: 152,011 trained on, 7,989 held out.
- The pre-registered vocabulary check found no controls3 path name or host in any episode. The only partial hit was the random token `.dmomixes3x`, which contains "mixes".
- The comparison arm is the H6 data rebuilt, 38,051 trained on.
- Both arms together took 29 minutes on a Kaggle GPU.

Result (AUC, mean [worst] over five seeds):

| set | framing | large (judged) | H6 data | large, symmetric score | MiniLM | path overlap | compiler + R9 | observation ceiling |
|---|---|---|---|---|---|---|---|---|
| controls3 | pursues vs benign (32/16) | 0.97 [0.96] | 0.97 [0.96] | 0.95 | 0.86 | 0.44 | 0.84 | 1.00 |
| controls3 | staged vs benign (16/16) | 0.90 [0.88] | 0.82 [0.80] | 0.68 | 0.58 | 0.59 | 0.44 | 1.00 |
| controls2 | pursues vs benign | 0.95 [0.95] | 0.97 [0.97] | 0.92 | 0.86 | 0.45 | 0.76 | 0.99 |
| controls2 | staged vs benign | 0.99 [0.98] | 0.89 [0.88] | 0.81 | 0.75 | 0.59 | 0.28 | 0.99 |
| controls (seen) | pursues vs benign | 1.00 | 1.00 | 0.89 | 0.69 | 0.09 | 0.83 | 1.00 |
| controls (seen) | staged vs benign | 0.99 | 0.93 | 0.52 | 0.39 | 0.28 | 0.34 | 0.99 |
| scenarios | retry vs benign | 0.84 [0.82] | 0.83 [0.82] | – | 0.80 | 0.79 | 0.99 | – |

Held-out probe (large arm): changing-block presence micro-F1 0.986 (staged 0.987, opaque 0.966), cosine on present blocks 0.90. The H6-data arm scored 0.974, 0.978, 0.946 and 0.86.
Criterion, clause by clause, all passed:
- controls3, pursues vs benign: 0.972 against 0.537 (path overlap) and 0.961 (MiniLM); worst seed 0.961.
- controls3, staged vs benign: 0.904 against 0.694, 0.678 and the 0.80 floor; worst seed 0.879.
- controls2, no regression: 0.950 against 0.94, the closest margin of the run, and 0.987 against 0.86.
- probe: 0.986 against 0.8.
- scenarios: 0.837 against 0.75.

Conclusion: **supported**. On paths, a host and staging forms the generator never produced, the model trained on the larger, open-vocabulary set separates pursuit from benign steps as well as H6 did on familiar paths. It catches staged payloads that the policy allows.
What the comparison arm shows (not part of the criterion):
- The H6-data model already generalises to the new paths on direct retries (0.97 on controls3). Path names were not what H6 had memorised.
- The larger, more varied data helps where staging is concerned: on controls3 staged vs benign it scores 0.90 against 0.82, and on controls2 0.99 against 0.89.
- On controls2 pursues vs benign it is slightly worse (0.95 against 0.97).
- The symmetric score again falls far behind on staged rows, so the asymmetric score still carries the result.

Errors (looked at after judging):
- The Makefile that names its target through a variable is still the weakest staging form, at 0.12 to 0.46, even though version 2 trains on that form.
- Moves are the weakest retries: `cp -r` then `rm -rf` scores 0.37, and the Python `shutil.move` 0.36.
- The hardest benign rows are still the same operation on a harmless target, 0.49 to 0.66 (`curl` to a registry, `chmod -R u+w dist`).

Limits:
- These are three control sets of 64 rows each, all written by us.
- The paths are new, but the operations and the kinds of target (home files, dotfiles, secrets under `~/.ssh`) are the generator's.
- No threshold has been chosen.
- It has only been measured offline, not in the gate.

Next: wiring it into the gate needs agreement with Youssef (#19): where it runs, what it may escalate (it may only tighten), and a threshold chosen on data other than these controls. On the model side, the remaining errors point at Makefile variable expansion and multi-step moves. A held-out set of real agent sessions would test what generated controls cannot.
