# CraftAgent Design

## Design goals

CraftAgent is intentionally implemented as a transparent local state machine,
not as a wrapper around an agent framework. The model proposes actions; local
code owns state, permissions, execution, recovery, and stopping.

The design optimizes for four properties:

1. **Explainability** — every state transition and side effect is explicit.
2. **Evidence** — completion depends on plan and verification state, not prose.
3. **Recoverability** — full events are append-only and state snapshots are atomic.
4. **Bounded autonomy** — workspace, permission, turn, retry, output, and time limits.

## Harness control plane

`AgentHarness` surrounds the state machine without replacing it. This distinction
is important: `AgentLoop` still owns the model/tool protocol, while the Harness
owns cross-cutting runtime policy and observability.

The ordered Hook pipeline observes task, turn, model, tool, transition, error,
and terminal events. Pre-model and pre-tool hooks may veto an action. These
boundaries fail closed when a hook raises, so a broken security policy cannot
silently allow the protected operation. Post-action hook failures are isolated
because the already-completed local action cannot safely be rolled back.

The Harness includes a unified budget controller, redacted provider-neutral
JSONL trace, metrics collector, deterministic trajectory validator, and a
YAML/JSON evaluation runner. Eval cases execute the production loop and assert
local outcomes; there is no separate simplified evaluation-only agent.

## Client surfaces

The CLI and local Web client are thin client surfaces over the same `AgentLoop`,
model factory, tool registry, session manager, and Harness. The Web server uses
Python's standard HTTP server and a dependency-free HTML/CSS/JavaScript client.
It does not proxy to another agent product or reproduce orchestration in the UI.

`WebRunManager` owns one background asyncio worker per active task. A thread-safe
event hub fans model deltas, tool lifecycle events, completion, and errors out to
browser clients over SSE. Permission requests cross the synchronous tool policy
boundary through an `ApprovalBroker`: execution blocks until the local browser
allows or denies the request, with a bounded timeout. Cancellation interrupts
the worker task and asks `AgentLoop` to persist a terminal cancellation state.

The HTTP service binds to loopback only, has no CORS support, requires a custom
header for mutations, sets a restrictive Content Security Policy, confines file
browsing to the selected workspace, and omits protected internal directories.

## Control flow

`AgentLoop` owns the lifecycle:

1. append the user task to history and the event store;
2. assemble fixed, project, task, summary, and recent-message context;
3. call the model with JSON-schema tool definitions;
4. assemble streaming text and tool argument fragments;
5. validate, authorize, and execute tool calls locally;
6. append one tool result for every provider tool-call ID;
7. update phase, plan, modified files, verification, usage, and repetition state;
8. persist a snapshot and continue;
9. accept `finish` only when `CompletionGate` finds objective evidence.

This is a single-agent state machine. Inspect, plan, execute, verify, repair,
review, done, and failed are phases, not separate model personalities.

## Model boundary

The provider-neutral `ModelClient` exposes streaming events and an aggregated
`complete` operation. `OpenAIModelClient` translates the Chat Completions wire
format into internal `ModelEvent`, `ModelResponse`, and `ToolCall` values.

`TraeModelClient` is an independent raw-chat protocol adapter. It resolves a
human-facing model slug from TRAE CLI's local model cache, reloads the current
credential for every request, translates the same provider-neutral history and
tool schemas to TRAE's wire format, and parses named SSE events for output,
tool-call fragments, token usage, completion, and errors. A fresh request ID is
created per call while the CraftAgent session ID remains the stable TRAE
conversation ID. Tokens are never persisted in agent state or traces.

Only pre-stream request creation is retried. Replaying a partially consumed
stream could duplicate output or execute a corrupt partial tool call, so stream
interruptions fail the turn instead. Invalid or incomplete tool-call JSON is
rejected before it reaches the dispatcher.

## Tool boundary

Each `Tool` contains its public schema plus local execution metadata:

- `read_only`
- `destructive`
- `concurrency_safe`

The dispatcher validates the supported JSON Schema subset, applies permission
policy, catches implementation failures, and returns a structured `ToolResult`.
Unknown tools and malformed arguments therefore become recoverable observations
for the model instead of process crashes.

Adjacent read-only, concurrency-safe calls may execute concurrently. Every write,
command, checkpoint restoration, and lifecycle mutation remains ordered.

## Safety model

`WorkspaceGuard` canonicalizes paths and blocks traversal, absolute-path escape,
symlink escape, repository metadata, session state, and common credential paths.

`PermissionEngine` classifies commands as read-only, write, network, install,
Git write, destructive, or prohibited. Profiles choose allow/ask/deny behavior,
but even yolo mode still asks for destructive operations and denies catastrophic
targets. Interpreter `-c`/`-e` execution is never silently treated as a benign
test command.

Subprocesses receive a sanitized environment without API keys, tokens, passwords,
cookies, or credential variables. Output is bounded and defensively redacted.
Timeouts kill the process group on POSIX so descendants do not survive.

This reduces risk but is not an OS sandbox. Untrusted repositories should run in
a container or VM.

## Context management

The provider API is stateless. Context is rebuilt from four layers:

- system and safety instructions;
- repository-local instruction files;
- current task phase, plan, modifications, and verification evidence;
- recent messages plus a rolling summary.

The complete history remains in `AgentState` and JSONL. The model-facing view is
bounded: large tool outputs are truncated and older messages are summarized.
`compacted_message_count` is persisted so already summarized turns are not
summarized repeatedly after another turn or resume.

## Sessions and replay

Every session lives under `.craft/sessions/<id>/`:

- `events.jsonl` is the append-only audit and replay source;
- `state.json` is an atomically replaced acceleration snapshot.
- `harness.jsonl` is an optional provider-neutral, redacted control-plane trace.

Events include user messages, model requests/responses, tool requests/results,
permission decisions, state transitions, compaction, checkpoints, errors, and
terminal results. Session state contains no API credential.

## Completion and recovery

The model requests completion with `finish`; it cannot directly stop the loop.
Successful completion is rejected when:

- plan steps remain incomplete;
- files changed without a recorded verification command;
- verification failures remain unresolved;
- an execution task never progressed past inspection or planning.

Identical tool batches are fingerprinted. The third repetition returns corrective
tool errors; the fifth terminates the session. Model failures and failed tool
batches also have independent bounded counters. Context overflow is mitigated by
proactive compaction, while provider 429/5xx failures use bounded backoff.

## Checkpoints

`create_checkpoint` copies ordinary project files into internal session storage
with per-file and total-size caps. `restore_checkpoint` always requires approval
and restores only paths recorded as modified by the current agent state. This is
deliberately narrower than `git reset`, preserving unrelated user changes.

## Verification strategy

- Unit tests cover both provider protocols, SSE chunk boundaries, credential and
  model-catalog validation, model-stream assembly, retry policy, schemas, path and command
  safety, permissions, file editing, checkpoints, compaction, session replay,
  state serialization, CLI parsing, and completion policy.
- Integration tests use `ScriptedModel` and a temporary Git repository to prove
  the complete plan → edit → pytest → diff → finish flow without network access.
- Ruff and `git diff --check` provide static and patch-level checks.
- Browser smoke tests verify startup, responsive layout, SSE tool cards, live
  metrics, session history, and a complete real TRAE read-only task.

## Deliberate non-goals

MCP, plugins, browser control, LSP, remote execution, hosted code tools, and
multi-agent orchestration are excluded. The local Harness focuses on policy,
budgets, observability, replay, and evaluation rather than hiding orchestration
inside an external framework.
