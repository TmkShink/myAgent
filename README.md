# CraftAgent

CraftAgent is a local coding agent built from first principles. It talks to an
OpenAI-compatible or TRAE model, exposes carefully validated local tools, maintains its
own conversation and task state, and loops until the requested programming task
is implemented and verified.

It intentionally uses **no agent framework or agent SDK**. Model interaction,
tool-call parsing, local execution, permissions, context compaction, session
replay, stopping conditions, and error recovery live in this repository.

## Highlights

- Explicit inspect → plan → execute → verify → repair → review state machine
- Native model tool calling with streaming text and bounded API retries
- Native TRAE raw-chat integration using your local TRAE CLI login and model catalog
- Local Web client with streaming chat, tool cards, approvals, plans, and session history
- File read/search/edit, subprocess, Git, plan, and completion tools
- Workspace confinement, sensitive-path protection, permission modes, timeouts
- Parallel execution only for read-only concurrency-safe tools
- Append-only JSONL event log plus resumable state snapshots
- Layered context with project instructions, task ledger, result pruning, compaction
- Repetition detection, turn/cost budgets, and a programmatic completion gate
- First-class agent Harness with policy hooks, wall-clock budgets, neutral traces,
  trajectory validation, and YAML/JSON evaluation suites
- Fake model and temporary-repository integration tests

## Install

CraftAgent requires Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
```

Set credentials in your shell. Never commit them:

```bash
export CRAFT_API_KEY='...'
export CRAFT_MODEL='your-model-name'
# Optional for an OpenAI-compatible gateway:
export CRAFT_BASE_URL='https://gateway.example.com/v1'
# Optional, needed for --max-cost and cost estimation:
export CRAFT_INPUT_COST_PER_MILLION='0.40'
export CRAFT_OUTPUT_COST_PER_MILLION='1.60'
```

`OPENAI_API_KEY` and `OPENAI_BASE_URL` are accepted as fallbacks.

### Use models from TRAE

This integration talks directly to TRAE's raw-chat API. It does not wrap TRAE
CLI as another agent and does not depend on an agent framework. CraftAgent owns
message conversion, tool definitions, SSE parsing, retries, session state, and
local execution.

First install and log in to the internal TRAE CLI once. CraftAgent then reloads
`~/.trae/cli/auth.json` before every request, so no model API key or repeated
`export` is required:

```bash
traecli login
craft models --provider trae
craft run "Inspect this project and fix its failing tests" \
  --provider trae --model DeepSeek-V4-Flash
```

You can make TRAE the default in your shell profile or an untracked `.env` file
used by your launcher:

```bash
export CRAFT_PROVIDER=trae
export CRAFT_MODEL=DeepSeek-V4-Flash
```

Useful optional controls:

```bash
craft run "..." --provider trae --model GPT-5.6-Sol \
  --reasoning-effort high --max-output-tokens 32768
```

Advanced overrides are `TRAE_AUTH_PATH`, `TRAE_MODELS_CACHE`, and
`TRAE_BASE_URL` (or the matching CLI flags). Never commit `auth.json`: it
contains a live access token. A resumed session remembers its provider and
model, but credentials remain outside the session snapshot.

## Usage

### Local Web client

Start the browser client for the current workspace:

```bash
craft web
```

The Web client defaults to TRAE with `DeepSeek-V4-Flash`. You can still override
either value from the right-side configuration panel or with launch flags such
as `--provider openai --model gpt-4.1-mini`.

CraftAgent opens `http://127.0.0.1:8765` and keeps all execution local. Select
the provider, model, execute/plan mode, permission profile, reasoning effort,
and turn budget in the right panel. The UI streams model text and tool activity,
shows token/plan progress, asks for dangerous-tool approval, supports cancellation,
and can reopen persisted sessions. The left file tree is read-only and excludes
credentials, `.git`, `.craft`, and the virtual environment.

Useful launch options:

```bash
craft web --workspace ./project --port 9000 --no-open
```

The server deliberately accepts localhost bindings only. Keep the terminal open
while using the page; press `Ctrl+C` to stop it.

### Command line

Interactive session in the current repository:

```bash
craft
```

Run one task:

```bash
craft run "Find the failing parser test, fix the bug, and run the relevant tests"
```

Read-only planning:

```bash
craft plan "Plan a migration from the current cache to SQLite"
```

Resume a previous session:

```bash
craft sessions
craft resume SESSION_ID
```

Useful controls:

```bash
craft run "..." --workspace ./project --permission-mode safe --max-turns 30 --trace
craft run "..." --max-seconds 600 --max-cost 0.25
```

Inspect a persisted trajectory without calling a model:

```bash
craft replay SESSION_ID
craft replay SESSION_ID --json
```

Run a repeatable Harness evaluation suite:

```bash
craft eval examples/eval.yaml --workspace . --report .craft/eval-report.json
```

Each eval case selects a workspace and task, then checks agent success, expected
files, and required file contents. See [`examples/eval.yaml`](examples/eval.yaml).

Permission modes:

- `safe`: reads are automatic; edits and commands normally require confirmation.
- `standard`: normal workspace edits and verification commands are automatic;
  network, installation, deletion, and Git writes require confirmation.
- `yolo`: permits most workspace actions, but still enforces workspace boundaries,
  secret protection, and catastrophic-command denial.

## How the agent works

```text
user task
   ↓
ContextManager builds a bounded prompt
   ↓
model returns text and/or structured tool calls
   ↓
ToolDispatcher validates → authorizes → executes locally
   ↓
tool results are appended to history and the event log
   ↓
repeat until CompletionGate accepts objective evidence
```

The model never executes anything itself. A tool call is only structured data;
CraftAgent validates the tool name and arguments, resolves paths, applies policy,
executes the local operation, and sends a structured result back to the model.

### Agent Harness

`AgentHarness` is the model-independent control plane around `AgentLoop`. It is
implemented locally and does not depend on an agent SDK. Its ordered Hook chain
receives task, turn, model, tool, transition, error, and completion events.
`BEFORE_MODEL` and `BEFORE_TOOL` hooks are policy points: a hook can return a
denial and the requested side effect will not run. Hook failures on these two
boundaries fail closed.

The Harness also owns:

- a unified turn, estimated-cost, and wall-clock budget controller;
- provider-neutral JSONL traces with sensitive-key redaction;
- metrics for model/tool activity and tool success/failure;
- deterministic replay validation that matches every tool request with a result;
- YAML/JSON eval suites that run the real loop and apply local outcome assertions.

This separation makes policies and experiments replaceable without weakening
the explicit state machine or moving execution to a hosted service.

### Context management

The API is stateless, so CraftAgent reconstructs every request from:

1. fixed system and safety instructions;
2. project instructions and repository facts;
3. the current task plan, modified files, and verification state;
4. recent conversation messages plus a rolling summary of older history.

The append-only event log remains complete even when the model-facing view is
compacted. Large tool results are truncated for the prompt without losing the
fact that the tool ran.

### Completion is not a model opinion

The model requests completion through the `finish` tool. CraftAgent rejects the
request when plan items remain, changed files have no verification evidence, or
failed verification is unresolved. The rejection becomes another tool result,
so the model can continue working.

### Security boundary

CraftAgent is a safety-conscious local process, **not a strong OS sandbox**.
It combines canonical-path confinement, symlink checks, sensitive-file blocking,
permission policy, command classification, timeouts, output limits, and explicit
confirmation. For hostile code, run it inside a separate container or VM.

## Project layout

```text
craft_agent/
  harness/    # hooks, budgets, trace/replay, evaluation runner
  core/       # state, events, loop, completion policy
  model/      # provider-neutral types plus OpenAI-compatible and TRAE adapters
  context/    # prompt construction, project instructions, compaction
  tools/      # schemas, registry, dispatcher, local tools
  safety/     # paths, secrets, commands, permissions
  session/    # JSONL event storage, snapshots, replay
  ui/         # terminal presentation
  web/        # localhost HTTP/SSE server and dependency-free browser UI
tests/
  unit/
  integration/
```

## Development

```bash
pytest
ruff check .
```

Tests use a scripted fake model, so most behavior can be verified without an API
key or network access.

## Design trade-offs

- A single explicit state machine is easier to reason about than multiple agents.
- Only read-only tools run concurrently; deterministic writes matter more than speed.
- JSONL is the source of truth, while `state.json` is only a fast resume snapshot.
- Command filtering reduces risk but does not pretend to provide perfect isolation.
- MCP, plugins, LSP, remote execution, and multi-agent teams are
  deliberately outside the core project so the locally implemented agent loop
  remains understandable and defensible.
