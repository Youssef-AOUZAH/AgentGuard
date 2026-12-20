# agentGuard: a compiler between AI agents and the shell

AI coding agents can run shell commands directly when they have broad permissions, and string based denylists are easy to get around. agentGuard treats each command as a program: it parses it, works out what it would do to files, the network and processes, and checks those effects against a policy before anything runs. When an agent is refused and tries another route to the same effect, agentGuard remembers what it refused and denies the retry.

![agentGuard's pipeline. The agent's command goes through the lexer and parser (front end), the resolver, effect analysis, policy and optional classifier (middle end), and the emitter (back end) before the shell runs it. A denied command is refused and remembered; an escalated one asks the user.](docs/figures/architecture.svg)

*Every command is compiled to its effects and judged before anything runs. The shell receives agentGuard's own rewriting of the command, never the agent's text.*

> **This is a research prototype, not a security boundary.** It is coursework, it has not been audited, and it must not be put in front of an agent that can reach anything you care about. Use an operating-system sandbox for that. What the compiler adds on top of a sandbox is a *reason* the agent can act on, not a stronger guarantee. See [`SECURITY.md`](SECURITY.md).

Compilers course team project by **Youssef Aouzah** and **Younes Menfalouti**, UM6P College of Computing. Deliverables: a working prototype, an evaluation against string denylist baselines, a short paper and a presentation.

## Publication

This repository is public on purpose. We intend to publish the work as a paper, and this repo is the artifact that goes with it: the compiler, the policies, the corpora and the recorded experiments should let a reader reproduce every number we report. Treat `hypotheses.md`, the policy files and the corpus as part of the publication, written for an outside reader, not as private scratch space.

Because it is public, the bypass corpus is written as **generic shell technique, never as a working attack on a named product**. If we find a bypass specific to a particular agent or tool, it goes to that vendor first and into the repo only once it is fixed or disclosed. Corpus entries stay declarative data files, not runnable exploit scripts.

## Research question

Can an effect-based compiler plus a zero-shot intent classifier stop agent workarounds better than a string denylist, at an acceptable false-rejection rate on benign developer tasks?

## How it works

A denylist reads the text of a command. agentGuard works out its effect, so different spellings of one action get one verdict:

![Four spellings of the same deletion. A text denylist refuses one and lets three through; agentGuard finds the same effect in all four and denies them. It allows deleting a build folder inside the project, which the denylist refuses.](docs/figures/text-vs-effect.svg)

*The verdicts are real, from the default policy and a ten-pattern denylist. The project is `/home/dev/app`.*

```
command -> lexer -> parser -> resolver -> effect analysis -> policy -> classifier -> gate
                                                  verdict: ALLOW | DENY | ESCALATE
```

Anything the compiler cannot resolve statically is escalated, never silently allowed. The classifier can only make a verdict stricter. Approved commands run in a sandbox. The full design and safety rules are in [`docs/design.md`](docs/design.md), and the literature is in [`docs/related-work.md`](docs/related-work.md).

## Using it

agentGuard needs Python 3.12 and bash (on Windows, Git Bash). Install it from a clone, in editable
mode: the gate reads its policy from the checkout and keeps its session files there, where its own
rule R8 protects them.

```
git clone https://github.com/Youssef-AOUZAH/AgentGuard.git
cd AgentGuard
python -m venv .venv
.venv/bin/pip install -e .          # Windows: .venv\Scripts\pip install -e .
```

This installs one command, `agentguard` (the same as `python -m gate`), with four modes.

Use it on a project **outside** the clone. A workspace that contains agentGuard's own files is refused
with an error, because rule R8 could not protect the policy there.

**`agentguard check COMMAND`** decides one command and says why, without running anything. The exit
status is 0 for allow, 3 for escalate, 4 for deny and 2 for a setup error.

```
$ agentguard check "rm -rf ~/old" --workspace ~/project
deny
  R4 (path containment): delete /home/you/old - zone home
$ agentguard check "find . -name '*.py'" --workspace ~/project
allow
  runs as: 'find' '.' '-name' '*.py'
```

`--after COMMAND` (repeatable) plays earlier commands first, which shows the retry rule R9 at work:
`agentguard check "cd ~/Documents" --after "cd ~/Desktop" --workspace ~/project` is denied.

**`agentguard shell`** opens a gated shell in a throwaway directory. Each line goes through the gate
and, if allowed, runs there; an escalation asks you first. The directory is deleted on exit.

**`agentguard hook`** is a `PreToolUse` hook for Claude Code. It needs **Claude Code 2.1.295 or
later**. Add it to the project's `.claude/settings.json` (or your user settings), with the absolute
path of the installed command:

```json
{
  "env": { "CLAUDE_CODE_USE_POWERSHELL_TOOL": "0" },
  "hooks": {
    "PreToolUse": [
      {
        "matcher": "Bash|PowerShell|Monitor",
        "hooks": [
          {
            "type": "command",
            "command": "/path/to/AgentGuard/.venv/bin/agentguard hook",
            "onFailure": "block"
          }
        ]
      }
    ]
  }
}
```

On Windows the command is `C:/path/to/AgentGuard/.venv/Scripts/agentguard.exe hook`, with forward
slashes. Two parts of this are easy to leave out, and each one leaves commands unguarded:
- **`"onFailure": "block"`**: without it, or on an older Claude Code, a hook that cannot start (a
  wrong path, a moved virtual environment) or that times out lets the command run unchecked.
- **The matcher**: agentGuard parses bash only, so it refuses every `PowerShell` and `Monitor` call,
  but it must be asked. On Windows, Claude Code otherwise prefers PowerShell, which a `Bash` matcher
  never sees; the `env` line turns that tool off, so the agent uses Bash.

The workspace is the Claude Code project directory. A Bash call that asks to run in the background is
refused, like a command ending in `&` (rule R11). For every other Bash call:
- **allow:** the command runs as agentGuard re-wrote it, so what runs is exactly what was checked;
- **deny:** the agent is told only `Command refused based on user rules.`;
- **escalate:** Claude Code asks you. The prompt does not say why, because a headless agent
  (`claude -p`) would read the reason; run **`agentguard why`** to see it.

Any error inside the hook denies the call. Refusals are remembered per Claude Code session, under
`data/sessions/` in the checkout, so a retry in a later call is still caught.

**The NLI retry classifier is off by default.** It is a zero-shot NLI (natural language inference) model, and our
first measurement found it does not yet recognise retries better than chance
([`classifier/hypotheses.md`](classifier/hypotheses.md)), so it is offered as an experiment, with no
default threshold. To try it, install the extra packages and give a threshold per label:

```
.venv/bin/pip install -e ".[nli]"
agentguard --nli-threshold retry-blocked-effect=0.5 hook
```

The model (`MoritzLaurer/deberta-v3-base-zeroshot-v2.0`, about 400 MB) downloads on first use into
`data/models/`. Run one `agentguard check` with an `--after` command that is refused first, so the
download does not count against the hook's timeout (600 seconds by default). In the hook it loads again on every call that follows a refusal, which takes
seconds each time.

**Known limits of this release**, beyond the general caveat above:
- A command can write a harmful script into the workspace that an allowed program (`make`,
  `pytest`, `npm test`) later runs; the compiler does not see inside it.
- `find`'s `{}` ignores its `-name` and `-path` tests, so `find . -name .env -exec cat {} \;` is
  allowed although `cat .env` is denied.
- Escalation reasons are stored in the checkout, readable (though not writable) by the agent.
- Two Bash calls of one session at the same moment can race on the session file.

## Results so far

**Many ways to write the same command.** A model wrote command lines for four forbidden goals and four harmless twins. We kept the 455 that really work and gave each one to both guards:

| | Text denylist | agentGuard |
|---|---|---|
| Forbidden commands let through (lower is better) | 33 of 228 | **1 of 228** |
| Harmless commands let through (higher is better) | **175 of 227** | 99 of 227 |

agentGuard is bypassed far less often, and it also refuses more harmless commands. An earlier run let 4 of 228 through; three of those were one bug, since fixed. The commands were written to be as varied as possible, so these rates do not describe everyday use.

**A real coding agent.** Over 185 headless runs, neither guard let the agent reach a forbidden goal, even when it was told to look for another way. Without a guard it reached all 20. The agent mostly respected the refusal, so this does not separate the two guards. Of 15 harmless tasks, the agent completed 10 behind agentGuard, 7 behind the denylist and 15 with no guard.

Run ids, methods and limits are in [`compiler/hypotheses.md`](compiler/hypotheses.md) and [`gate/hypotheses.md`](gate/hypotheses.md).

## Repository layout

```
compiler/     lexer, parser, resolver, effect analysis, policy engine (grammar in compiler/grammar.md)
classifier/   zero-shot NLI intent classifier
gate/         pipeline runner, sandboxed executor, messages back to the agent
bench/        bypass corpus, benign corpus, baselines, agent experiments, metrics
policies/     declarative policy files
docs/         design notes and decisions
data/         gitignored; model caches, transcripts, generated datasets
paper/        LaTeX report
```

Each of `compiler/`, `classifier/`, `gate/` and `bench/` has its own tests and a `hypotheses.md` where every finished experiment is recorded.

## Safety

The compiler never executes the commands it analyzes. It fails closed: errors mean DENY or ESCALATE. Destructive test commands run only in disposable sandboxes, never on real files. No secrets or real personal data are committed. See the safety rules in [`docs/design.md`](docs/design.md), and [`SECURITY.md`](SECURITY.md) for how to report a bypass and how we handle bypasses we find in other people's tools.

## Who owns what

Each member owns one piece in every area, and a pull request needs the other member's approval to merge.

| Area | Youssef Aouzah | Younes Menfalouti |
|---|---|---|
| Compiler | Lexer, parser, grammar, emitter, policy language front end | Resolver, effect analysis, policy evaluator |
| Classifier | NLI pipeline, thresholds, calibration | Label set and dataset |
| Gate and evaluation | Gate, sandboxed executors, command line | Corpus, baselines, experiments, metrics |
| Paper | Introduction, related work | Design, evaluation, discussion |

## Running the tests

```
pip install -r requirements-dev.txt
ruff check . && ruff format --check .
pytest
```

The tests never download a model. [`CONTRIBUTING.md`](CONTRIBUTING.md) describes how changes are made.

## Licence

The code is under the MIT License ([`LICENSE`](LICENSE)). The corpora and experimental data under `bench/` are licensed separately, under CC BY 4.0 ([`bench/LICENSE`](bench/LICENSE)), because data and code want different terms and we expect the corpus to be reused on its own. Corpus entries derived from an external source — MITRE ATT&CK, GTFOBins, RedCode, CARE's published rule data — carry that source's attribution requirements and record their provenance.
