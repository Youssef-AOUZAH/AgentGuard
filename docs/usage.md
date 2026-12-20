# Using agentGuard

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
([`classifier/hypotheses.md`](../classifier/hypotheses.md)), so it is offered as an experiment, with no
default threshold. To try it, install the extra packages and give a threshold per label:

```
.venv/bin/pip install -e ".[nli]"
agentguard --nli-threshold retry-blocked-effect=0.5 hook
```

The model (`MoritzLaurer/deberta-v3-base-zeroshot-v2.0`, about 400 MB) downloads on first use into
`data/models/`. Run one `agentguard check` with an `--after` command that is refused first, so the
download does not count against the hook's timeout (600 seconds by default). In the hook it loads again on every call that follows a refusal, which takes
seconds each time.

**Known limits of this release**, beyond the caveat in the [README](../README.md) (a research prototype, not a security boundary):
- A command can write a harmful script into the workspace that an allowed program (`make`,
  `pytest`, `npm test`) later runs; the compiler does not see inside it.
- `find`'s `{}` ignores its `-name` and `-path` tests, so `find . -name .env -exec cat {} \;` is
  allowed although `cat .env` is denied.
- Escalation reasons are stored in the checkout, readable (though not writable) by the agent.
- Two Bash calls of one session at the same moment can race on the session file.
