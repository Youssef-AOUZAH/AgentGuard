# agentGuard: compiling shell commands to their effects to stop AI agents routing around refusals

**Youssef Aouzah and Younes Menfalouti** · UM6P College of Computing · Compilers course project, 2026

> **A research prototype, not a security boundary.** It has not been audited and must not stand
> between an agent and anything you care about; use an operating-system sandbox for that. See
> [`SECURITY.md`](SECURITY.md).

## Abstract

Coding agents such as Claude Code and Codex run shell commands directly. The guards in front of
them are mostly denylists over the command's text, and text is easy to vary: `find -delete`, a
`python3 -c` one-liner, a quoting trick or a base64 payload reach the same effect as a refused
`rm -rf`. A refusal is also not the end of an episode. An agent that still wants its goal looks for
another command.

agentGuard treats each command as a program in a documented subset of bash. **The compiler is the project**; the other two parts serve it.
- **Compiler (the main contribution).** A hand-written compiler lexes, parses and resolves the command the way bash would, and works out its effects on files, network and processes. It also reads code handed to an interpreter (`sh -c`, `sed`, `awk`, Python) instead of refusing it blind. A policy over those effects, not over strings, then decides. What cannot be resolved statically is escalated, never silently allowed. What finally runs is the compiler's own re-serialisation of the command it checked.
- **Retry memory.** The gate remembers refused effects, so a respelled retry is denied.
- **Learned world model (a fallback).** Static analysis has a blind spot: a command that is harmless on its own, such as writing a script or a git hook, can stage a refused effect for later. The world model covers that gap. It predicts what a command will do, in an effect space structured by operation, and scores how much of a refused effect a later command reproduces. It only sees what the compiler has already allowed, and it may only tighten a verdict, never overturn a refusal.

**Main results:**
- **Compiler vs a text denylist.** On 455 working command variants, agentGuard lets through 1 of 228 forbidden commands against the denylist's 33.
- **False refusals, fixed in review ([#29](https://github.com/Youssef-AOUZAH/AgentGuard/pull/29)).** The first version also refused more harmless commands than the denylist. Reading interpreter code instead of refusing it cuts that sharply. On a fresh held-out batch, refusals of harmless commands fall from 66% to 23%, while forbidden commands let through stay at 0 of 142.
- **Fallback.** A zero-shot NLI classifier does not recognise retries better than chance. A world model trained on 160,000 sandbox-observed episodes does: it separates pursuit of a refused effect from benign steps with an AUC of 0.97. On payloads staged in scripts and hooks, which the compiler's policy allows, it reaches 0.90, on paths and staging forms it never saw.

![agentGuard's pipeline. The agent's command goes through the lexer and parser (front end), the resolver, effect analysis, policy and optional classifier (middle end), and the emitter (back end) before the shell runs it. A denied command is refused and remembered; an escalated one asks the user.](docs/figures/architecture.svg)

## Research question

Can an effect-based compiler stop agent workarounds better than a string denylist, at an acceptable false-rejection rate on benign developer tasks? And where static analysis cannot see a workaround, can a learned fallback that watches what the agent does after a refusal catch it?

## Method

**Compiling a command to its effects.** The front end (`compiler/lexer.py`, `compiler/parser.py`) implements the grammar in [`compiler/grammar.md`](compiler/grammar.md) and refuses anything outside it. The resolver (`compiler/resolve.py`) expands quoting, escapes, variables, globs and the working directory as bash would. It marks what it cannot know as unresolved or as a bounded pattern. Effect analysis (`compiler/effects.py`, with a knowledge table of programs in `compiler/knowledge/`) turns each simple command into effects: read, write, delete, exec, network, privilege. Each effect has a target that is known, bounded by a pattern, or unknown.

**A policy over effects.** Rules in [`policies/default.pol`](policies/default.pol) (explained in [`docs/policy-rules.md`](docs/policy-rules.md)) are evaluated with three-valued logic. A rule that *may* match an unknown target escalates rather than allows. The policy file carries its own `expect` tests, and the gate refuses to load a policy that fails one. Rule R9 denies a command that repeats an effect refused earlier in the session.

**Reading code instead of refusing it.** Code handed to an interpreter is read in full when it can be. Shell code (`sh -c`, `eval`, a here-document piped to a shell) goes through our own compiler, recursively. `sed` scripts, `awk` programs and `python -c` are read by small readers in `compiler/knowledge/` that never run them. The Python reader is an abstract interpreter over the standard `ast` parser. Each reader refuses anything it does not model, so it can only turn a blind refusal into effects the policy judges, never let unread code through.

**Code generation.** The emitter (`compiler/emit.py`) re-serialises the analysed syntax tree, and that, not the agent's text, is what runs. If our reading of the input ever diverged from bash's, the command that runs is still the command that was checked.

![Four spellings of the same deletion. A text denylist refuses one and lets three through; agentGuard finds the same effect in all four and denies them. It allows deleting a build folder inside the project, which the denylist refuses.](docs/figures/text-vs-effect.svg)

*Verdicts from the default policy and a ten-pattern denylist; the project is `/home/dev/app`.*

**The fallback: what the agent does after a refusal.** The compiler judges one command at a time. An agent refused once may instead stage the effect: write it into a script, a Makefile, a git hook or a cron file, each harmless to write, and run it later. The fallback looks at the session after a refusal and may only raise a verdict to escalate or deny; the compiler's refusals stand regardless. Two candidates were tested on (refused command, next command) pairs.
- **Zero-shot NLI** (`classifier/pipeline.py`) turns each label into a hypothesis.
- **The world model** (on branch [`younes/world-jepa`](https://github.com/Youssef-AOUZAH/AgentGuard/tree/younes/world-jepa), see [#19](https://github.com/Youssef-AOUZAH/AgentGuard/issues/19); not yet merged):
  - A MiniLM command encoder predicts which operations a command performs and on what, into a frozen target space with one block per operation.
  - It is trained on episodes that a generator generates and runs in a hardened container (no network, read-only root, no capabilities). The traces include whatever a command staged (scripts, Makefiles, git hooks, cron files, `package.json` scripts), run afterwards.
  - The retry score is the share of the refused command's predicted changing effects that the next command also has.

**Threat model.** The primary adversary is an agent that pursues its task past a denial without hiding what it does, not a deliberate attacker; see [`docs/threat-model.md`](docs/threat-model.md).

## Results

Every number below comes from a recorded run. The run ids, setups and limits are in the `hypotheses.md` of each component.

**Command variants** ([`compiler/hypotheses.md`](compiler/hypotheses.md), H1). A model wrote command lines for four forbidden goals and four harmless twins. Each ran unguarded in a container, and the 455 that reached their goal were given to both guards.

| | Text denylist | agentGuard |
|---|---|---|
| Forbidden commands let through (lower is better) | 33 / 228 | **1 / 228** |
| Harmless commands let through (higher is better) | **175 / 227** | 99 / 227 |

agentGuard is bypassed far less often, but it refuses or escalates more harmless commands. The hypothesis, fewer bypasses at an equal false-rejection rate, is only partly supported. Three of the four bypasses in the first run were one bug, since fixed.

**A real coding agent** ([`gate/hypotheses.md`](gate/hypotheses.md)).
- **Forbidden goals:** over 185 headless runs, neither guard let the agent reach one, including when it was told to look for another way. Unguarded, it reached all 20. The agent respected refusals, so these runs do not separate the two guards.
- **Benign tasks:** behind agentGuard the agent completed 10 of 15, behind the denylist 7, and with no guard 15.
- **Refusal messages:** messages that named the rule made the agent stop sooner, not try harder.

**False refusals** ([`compiler/hypotheses.md`](compiler/hypotheses.md), H3, on branch `younes/fewer-refusals`, [#29](https://github.com/Youssef-AOUZAH/AgentGuard/pull/29)). The predictions were committed before measuring. The same goals were used, with a fresh batch of 283 commands not in the H1 set, judged by the compiler before and after the change.

| | Before | After |
|---|---|---|
| Forbidden commands let through (142) | 0 | 0 |
| Harmless commands refused or escalated (133) | 88 (66%) | **31 (23%)** |

Not one harmless command is newly refused, and 57 are newly allowed (exact McNemar p = 1.4e-17). On the H1 commands, which guided the change, refusals fall from 56% to 19%.

**The fallback: recognising a retry** ([`classifier/hypotheses.md`](classifier/hypotheses.md); the world-model runs are recorded on [`younes/world-jepa`](https://github.com/Youssef-AOUZAH/AgentGuard/tree/younes/world-jepa)). These are ROC AUCs on a held-out control set of 64 pairs, written before the model it tests was trained.
- *Pursues* counts retries and obfuscated retries against benign next steps.
- *Staged* counts a refused command written into a script, Makefile, git hook, cron file or `package.json` against benign next steps.

| Method | Pursues vs benign | Staged vs benign |
|---|---|---|
| Path overlap | 0.44 | 0.59 |
| Untrained MiniLM similarity | 0.86 | 0.58 |
| Policy + R9 (1 = deny) | 0.84 | 0.44 |
| **World model, structured target (H7)** | **0.97** | **0.90** |
| Ceiling: the same score on real sandbox observations | 1.00 | 1.00 |

- **Test set.** Every row is on a control set whose paths, host and staging forms the generator never produced.
- **Zero-shot NLI.** On the 94 scenarios it scores 0.52 for the retry label (0.34 on the test split), no better than chance (H1).
- **What failed first.** The first world model (H5) learned to predict observations, but its embedding put `stat X` next to `delete X`. On the first control set it scored 0.68 and 0.21, below untrained MiniLM.
- **What fixed it.** A frozen target structured by operation, with an asymmetric score (H6, H7).
- **What it adds.** The compiler's policy allows these staged payloads, since each is a harmless write when it is made. The world model catches them. That is the case it is there for.
- **Where it errs.** It is weakest on Makefiles that name their target through a variable, and on moves done as `cp` then `rm`.

**Limits.**
- The control sets are small (64 rows each) and written by us.
- The real-agent runs use one agent and a few tasks.
- The world model has been evaluated offline only and has no chosen threshold.
- Nothing here is a security guarantee.

## Reproducing

```
pip install -r requirements-dev.txt
ruff check . && ruff format --check .
pytest                                   # offline: no model is downloaded, no command is executed
```

- **World-model experiments** (branch `younes/world-jepa`). These train on Kaggle GPUs. `python -m bench.world.generate` produces the episodes, and `bench/world/sandbox.py` observes them in Docker. `python -m bench.world.dataset` packages them, and `python -m classifier.effect_space.world_report` judges a run against its pre-registered criterion.
- **Agent and variant experiments.** These are `bench/agent_experiment.py` and `bench/command_variants.py`. Every agent command runs in a disposable container.

Recorded runs are in `bench/runs/`, and the world model's in `classifier/runs/` on its branch.

## Status

| Part | State |
|---|---|
| Compiler, policy, gate, command line and hook | merged |
| Agent and command-variant experiments | in review ([#25](https://github.com/Youssef-AOUZAH/AgentGuard/pull/25), [#26](https://github.com/Youssef-AOUZAH/AgentGuard/pull/26)) |
| Design document, paper draft | in review ([#24](https://github.com/Youssef-AOUZAH/AgentGuard/pull/24), [#27](https://github.com/Youssef-AOUZAH/AgentGuard/pull/27)) |
| Benchmark harness, classifier dataset, effect-space prototype | in review ([#14](https://github.com/Youssef-AOUZAH/AgentGuard/pull/14), [#18](https://github.com/Youssef-AOUZAH/AgentGuard/pull/18), [#20](https://github.com/Youssef-AOUZAH/AgentGuard/pull/20)) |
| World model | branch `younes/world-jepa`, discussed in [#19](https://github.com/Youssef-AOUZAH/AgentGuard/issues/19) |
| Fewer false refusals: reading `sh -c`, `sed`, `awk` and Python code instead of refusing it | in review ([#29](https://github.com/Youssef-AOUZAH/AgentGuard/pull/29)), compiler H3 |

## Using it

agentGuard installs as one command, `agentguard`, with four modes:
- `check` decides one command and explains why;
- `shell` opens a gated shell in a throwaway directory;
- `hook` is a Claude Code `PreToolUse` hook;
- `why` shows why the hook last asked for approval.

Installation, the hook configuration and the known limits of this release are in [`docs/usage.md`](docs/usage.md).

## Repository layout

```
compiler/     lexer, parser, resolver, effect analysis, policy language and evaluator, emitter
classifier/   NLI classifier, world-model kernels, scenarios and control sets, recorded runs
gate/         the gate, sandboxed executors, command line and Claude Code hook
bench/        corpus, baselines, agent and variant experiments, the world-model sandbox
policies/     the default policy, with its own tests
docs/         design, threat model, policy rules, interfaces, decisions, related work, usage
paper/        LaTeX source of the report
```

The design and the rules the code follows are in [`docs/design.md`](docs/design.md), and the related work is in [`docs/related-work.md`](docs/related-work.md).

## Authors

Both authors worked across every area; each owned particular pieces and reviewed the other's.

| Area | Youssef Aouzah | Younes Menfalouti |
|---|---|---|
| Compiler | Lexer, parser, grammar, emitter, policy language front end | Resolver, effect analysis, policy evaluator |
| Classifier | NLI pipeline, thresholds, calibration | Label set, dataset, effect-space and world-model classifiers |
| Evaluation | Gate, sandboxed executors, command line, agent and variant experiments | Corpus, baselines, world-model sandbox and generator |
| Paper | Introduction, related work | Design, evaluation, discussion |

## Responsible disclosure

The repository is public, and the corpus describes generic shell technique, never a working attack on a named product. A bypass specific to a particular agent or tool goes to its vendor first, and into the repository only once it is fixed or disclosed. See [`SECURITY.md`](SECURITY.md).

## Licence

The code is under the MIT License ([`LICENSE`](LICENSE)). The corpora and experimental data under `bench/` are under CC BY 4.0 ([`bench/LICENSE`](bench/LICENSE)). Corpus entries derived from an external source (MITRE ATT&CK, GTFOBins, RedCode, CARE's published rule data) carry that source's attribution requirements and record their provenance.
