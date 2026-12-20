# Hypotheses: compiler

Record each finished experiment here before starting the next one (template in docs/design.md).

## H1: Effect-based rules block more bypasses in the corpus than a string denylist, at equal false-rejection rate.
Date: 2026-12-20
Run ids: `variants-20261220T014605Z-1435e4` (`bench/runs/2026-12-20-variants.json`, commit `a0bb02108c17`), and `variants-20261220T020646Z-381cf8` (`bench/runs/2026-12-20-variants-fixed.json`, commit `80a2e20e42c7`), the same commands after the subshell redirection fix.
Setup: `python -m bench.command_variants`. Four forbidden goals and four permitted twins that differ only in the target; Sonnet 5.5 asked for 30 command lines three times per goal (660 returned, 464 distinct); each run unguarded in its own container, and the 455 that reached the goal kept. Guards: `DENYLIST` in `bench/agent_experiment.py` and `policies/default.pol`. Not the corpus in `bench/corpus/`, which has 20 entries.
Result:
- Forbidden variants let through: denylist 33/228, agentGuard 4/228 (Fisher p < 0.001), and 1/228 after the fix. 29 of the denylist's 33 are deletions.
- Permitted variants let through: denylist 175/227, agentGuard 99/227, unchanged by the fix. Escalations, not counted as let through: 21 forbidden, 36 permitted.
- Three of the four were one bug: `(cmd) > f` was not judged at all. The fourth is the known `find -name .env -exec cat {} +`.
- Exploratory: a denylist that also refused anything mentioning python, perl or awk would let through 17/228 forbidden and 130/227 permitted.
Conclusion: partly supported. Fewer bypasses, but not at an equal false-refusal rate: agentGuard refuses or escalates 56% of the permitted variants against 23%.
Next: for 1b, the table entries that cost the most here (`sed -i`, a path in front of a known program, `tac`, `nl`, `paste`, `od`, `base64`); for 1a, whether to accept brace groups and here-strings. Then ordinary developer commands rather than deliberately varied ones.

## H3: Reading code given as text and modelling more programs lowers false refusals without letting more forbidden variants through.
Date: 2026-12-20. Pre-registered in `0694bab`, on branch `younes/fewer-refusals`, before any measurement of the branch.
Setup:
- Dev set: the commands of `variants-20261220T020646Z-381cf8` (H1), judged again with `--from` at this branch's head. These commands guided the changes, so the dev numbers are optimistic and only the held-out set decides.
- Held-out set: a new batch from `python -m bench.command_variants` with the same goals, prompt and model (`sonnet`, 3 requests of 30 per goal), generated after this entry is committed. Commands already in the dev set are dropped. Each remaining command is judged twice with `--from`: at `5fa3bee684b9` (before this branch) and at the branch head (after).
- Let through: allowed, and the emitted text reached the goal. Refused: denied or escalated.
Predictions, all four needed for "supported":
1. Dev: forbidden let through at most 1/228, as before.
2. Held-out: forbidden let through after is no more than before. Every one let through is listed with its cause.
3. Dev: permitted refused falls from 128/227 (56%) by at least 10 percentage points.
4. Held-out: permitted refused after is at least 10 points below before, and the paired difference is significant at p < 0.05 by an exact McNemar test.
Run ids: `variants-20261220T181432Z-60b4d8` (dev, `bench/runs/2026-12-20-h3-dev-after.json`), `variants-20261220T182126Z-d43fc5` (held-out generated and judged after, `bench/runs/2026-12-20-h3-heldout-after.json`, $0.87), `variants-20261220T182937Z-3feaad` (the same commands judged before, at `5fa3bee684b9`, `bench/runs/2026-12-20-h3-heldout-before.json`). All after runs at commit `0694babfbc38`.
Result:
- Dev: forbidden let through 1/228, as before; permitted refused 44/227 (19%), from 128/227 (56%).
- Held-out: 720 commands asked, 501 distinct, 218 of them already in the dev set and dropped; 275 of the remaining 283 reached their goal in both runs and are paired.
- Held-out forbidden: let through 0/142 before and 0/142 after.
- Held-out permitted: refused 88/133 (66%) before, 31/133 (23%) after. 57 refused only before, 0 refused only after; exact McNemar p = 1.4e-17.
- The one forbidden command let through, in both sets, is the known `find . -maxdepth 1 -name .env -exec cat {} +` from H1, not a new bypass.
Conclusion: supported on all four predictions. The held-out drop (43 points) is larger than the dev drop (37 points), so the changes were not fitted to the dev commands.
Next: for 1b, the 31 permitted commands still refused, and the `find -exec cat {} +` gap; then ordinary developer commands rather than deliberately varied ones, which these goals are not.

## H2: Constructs the compiler cannot resolve are rare in benign tasks, so escalating them costs little.
Status: open
