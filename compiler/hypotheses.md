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

## H2: Constructs the compiler cannot resolve are rare in benign tasks, so escalating them costs little.
Status: open
