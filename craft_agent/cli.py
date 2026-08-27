from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from craft_agent.config import AgentConfig, ensure_workspace
from craft_agent.core.loop import AgentLoop, AgentRunResult
from craft_agent.core.state import AgentPhase, AgentState
from craft_agent.harness import EvalCase, EvalRunner, EvalSuite, SessionReplay
from craft_agent.model import OpenAIModelClient, TraeModelClient, load_trae_models
from craft_agent.session.manager import SessionManager
from craft_agent.tools import ToolRegistry, create_default_registry
from craft_agent.ui.console import AgentConsole


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="craft", description="A framework-free local coding agent."
    )
    subparsers = parser.add_subparsers(dest="command")

    run = subparsers.add_parser("run", help="Run one coding task and exit")
    run.add_argument("task")
    _add_common(run, suppress_defaults=True)

    plan = subparsers.add_parser("plan", help="Inspect and produce a read-only plan")
    plan.add_argument("task")
    _add_common(plan, suppress_defaults=True)

    resume = subparsers.add_parser("resume", help="Resume a saved session")
    resume.add_argument("session_id")
    resume.add_argument("task", nargs="?")
    _add_common(resume, suppress_defaults=True)

    sessions = subparsers.add_parser("sessions", help="List sessions in a workspace")
    sessions.add_argument("--workspace", default=argparse.SUPPRESS)

    replay = subparsers.add_parser("replay", help="Validate and display a session trajectory")
    replay.add_argument("session_id")
    replay.add_argument("--workspace", default=argparse.SUPPRESS)
    replay.add_argument("--json", action="store_true")

    evaluate = subparsers.add_parser("eval", help="Run a YAML/JSON coding-agent eval suite")
    evaluate.add_argument("spec")
    evaluate.add_argument("--report")
    _add_common(evaluate, suppress_defaults=True)

    models = subparsers.add_parser("models", help="List models exposed by a provider")
    models.add_argument("--provider", choices=("trae",), default="trae")
    models.add_argument("--trae-models-cache")
    models.add_argument("--json", action="store_true")

    _add_common(parser)
    return parser


def _add_common(parser: argparse.ArgumentParser, *, suppress_defaults: bool = False) -> None:
    default = argparse.SUPPRESS if suppress_defaults else "."
    optional_default = argparse.SUPPRESS if suppress_defaults else None
    parser.add_argument("--workspace", default=default)
    parser.add_argument("--model", default=optional_default)
    parser.add_argument(
        "--provider",
        choices=("openai", "trae"),
        default=argparse.SUPPRESS if suppress_defaults else None,
    )
    parser.add_argument(
        "--reasoning-effort",
        choices=("minimal", "low", "medium", "high", "xhigh", "max", "ultra"),
        default=optional_default,
    )
    parser.add_argument("--max-output-tokens", type=int, default=optional_default)
    parser.add_argument("--trae-auth-path", default=optional_default)
    parser.add_argument("--trae-models-cache", default=optional_default)
    parser.add_argument("--trae-base-url", default=optional_default)
    parser.add_argument(
        "--permission-mode",
        choices=("safe", "standard", "yolo"),
        default=argparse.SUPPRESS if suppress_defaults else None,
    )
    parser.add_argument(
        "--max-turns", type=int, default=argparse.SUPPRESS if suppress_defaults else 40
    )
    parser.add_argument("--max-cost", type=float, default=optional_default)
    parser.add_argument("--max-seconds", type=float, default=optional_default)
    parser.add_argument(
        "--trace", action="store_true", default=argparse.SUPPRESS if suppress_defaults else False
    )
    parser.add_argument(
        "--quiet", action="store_true", default=argparse.SUPPRESS if suppress_defaults else False
    )


def _session_manager(workspace: Path) -> SessionManager:
    return SessionManager(workspace / ".craft" / "sessions")


def _approval(console: AgentConsole):
    def ask(tool_name: str, reason: str) -> bool:
        if not sys.stdin.isatty():
            return False
        console.warning(f"Permission requested by {tool_name}: {reason}")
        answer = input("Allow this action? [y/N] ").strip().lower()
        return answer in {"y", "yes"}

    return ask


def _registry(run_mode: str) -> ToolRegistry:
    registry = create_default_registry()
    if run_mode != "plan":
        return registry
    allowed = {
        "list_files",
        "read_file",
        "search_text",
        "file_info",
        "git_status",
        "git_diff",
        "update_plan",
        "finish",
    }
    return ToolRegistry(tool for tool in registry if tool.name in allowed)


def _build_loop(
    *,
    state: AgentState,
    sessions: SessionManager,
    args: argparse.Namespace,
    console: AgentConsole,
    run_mode: str,
) -> AgentLoop:
    config = AgentConfig.from_env(
        model=args.model or state.model_name or None,
        provider=args.provider or state.provider or None,
        permission_mode=args.permission_mode or state.permission_mode,
        max_turns=args.max_turns,
        max_cost_usd=args.max_cost,
        max_seconds=args.max_seconds,
        trace=args.trace,
        reasoning_effort=args.reasoning_effort,
        max_output_tokens=args.max_output_tokens,
        trae_auth_path=args.trae_auth_path,
        trae_models_cache=args.trae_models_cache,
        trae_base_url=args.trae_base_url,
    )
    state.provider = config.provider
    state.model_name = config.model
    if config.provider == "trae":
        model = TraeModelClient(
            config.model,
            conversation_id=state.session_id,
            auth_path=config.trae_auth_path,
            models_cache_path=config.trae_models_cache,
            base_url=config.base_url or "https://copilot-cn.bytedance.net",
            reasoning_effort=config.reasoning_effort,
            max_tokens=config.max_output_tokens,
            max_retries=config.max_api_retries,
        )
    else:
        model = OpenAIModelClient(
            config.model,
            api_key=config.api_key,
            base_url=config.base_url,
            max_retries=config.max_api_retries,
        )
    return AgentLoop(
        state=state,
        config=config,
        model=model,
        registry=_registry(run_mode),
        sessions=sessions,
        approval_handler=_approval(console),
        on_model_text=console.model_text,
        on_tool_start=console.tool_start,
        on_tool_end=console.tool_end,
        run_mode=run_mode,
    )


async def _run_task(args: argparse.Namespace, *, run_mode: str) -> AgentRunResult:
    workspace = ensure_workspace(args.workspace)
    sessions = _session_manager(workspace)
    state = AgentState(
        workspace=str(workspace),
        run_mode=run_mode,
        permission_mode=args.permission_mode or "standard",
        provider=args.provider or "",
        model_name=args.model or "",
    )
    sessions.create(state)
    console = AgentConsole(quiet=args.quiet)
    console.heading(f"Session {state.session_id}\nWorkspace: {workspace}\nMode: {run_mode}")
    loop = _build_loop(
        state=state, sessions=sessions, args=args, console=console, run_mode=run_mode
    )
    result = await loop.run(args.task)
    console.final(_format_result(result, args.trace, sessions))
    return result


async def _resume(args: argparse.Namespace) -> int:
    workspace = ensure_workspace(args.workspace)
    sessions = _session_manager(workspace)
    state = sessions.resume(args.session_id)
    session_workspace = await asyncio.to_thread(Path(state.workspace).resolve)
    if session_workspace != workspace:
        raise ValueError(
            f"Session belongs to {state.workspace}, not the selected workspace {workspace}"
        )
    console = AgentConsole(quiet=args.quiet)
    loop = _build_loop(
        state=state,
        sessions=sessions,
        args=args,
        console=console,
        run_mode=state.run_mode,
    )
    if state.phase not in {AgentPhase.DONE, AgentPhase.FAILED}:
        result = await loop.continue_task(args.task)
        console.final(_format_result(result, args.trace, sessions))
        return 0 if result.success else 1
    if args.task:
        result = await loop.run(args.task)
        console.final(_format_result(result, args.trace, sessions))
        return 0 if result.success else 1
    return await _interactive(loop, console, sessions, trace=args.trace)


async def _interactive_new(args: argparse.Namespace) -> int:
    workspace = ensure_workspace(args.workspace)
    sessions = _session_manager(workspace)
    state = AgentState(
        workspace=str(workspace),
        run_mode="execute",
        permission_mode=args.permission_mode or "standard",
        provider=args.provider or "",
        model_name=args.model or "",
    )
    sessions.create(state)
    console = AgentConsole(quiet=args.quiet)
    loop = _build_loop(
        state=state, sessions=sessions, args=args, console=console, run_mode="execute"
    )
    console.heading(
        f"Interactive session {state.session_id}\nWorkspace: {workspace}\nType /exit to quit"
    )
    return await _interactive(loop, console, sessions, trace=args.trace)


async def _interactive(
    loop: AgentLoop,
    console: AgentConsole,
    sessions: SessionManager,
    *,
    trace: bool,
) -> int:
    while True:
        try:
            task = (await asyncio.to_thread(input, "\ncraft> ")).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not task:
            continue
        if task in {"/exit", "/quit"}:
            return 0
        result = await loop.run(task)
        console.final(_format_result(result, trace, sessions))


def _format_result(result: AgentRunResult, trace: bool, sessions: SessionManager) -> str:
    status = "SUCCESS" if result.success else "FAILED"
    details = (
        f"{status}: {result.summary}\nReason: {result.reason}\n"
        f"Turns: {result.state.turn_count}\n"
        f"Tokens: {result.state.input_tokens} in / {result.state.output_tokens} out\n"
        f"Estimated cost: ${result.state.estimated_cost_usd:.6f}"
    )
    if trace:
        event_path = sessions.event_store(result.state.session_id).path
        harness_path = event_path.with_name("harness.jsonl")
        details += f"\nEvent trace: {event_path}\nHarness trace: {harness_path}"
    return details


def _list_sessions(args: argparse.Namespace) -> int:
    workspace = ensure_workspace(args.workspace)
    sessions = _session_manager(workspace).list_sessions()
    if not sessions:
        print("No sessions found.")
        return 0
    for session in sessions:
        summary = session.summary.replace("\n", " ")[:80]
        print(
            f"{session.session_id}  {session.phase:8}  {session.updated_at}  "
            f"events={session.event_count}  {summary}"
        )
    return 0


def _list_models(args: argparse.Namespace) -> int:
    models = load_trae_models(args.trae_models_cache)
    payload = [
        {
            "model": item.slug,
            "variant": item.variant,
            "context_window": item.context_window,
            "reasoning_levels": list(item.reasoning_levels),
        }
        for item in models
    ]
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        for item in payload:
            levels = ",".join(item["reasoning_levels"]) or "-"
            print(
                f"{item['model']:30} context={item['context_window'] or '-':>8} reasoning={levels}"
            )
    return 0


def _replay_session(args: argparse.Namespace) -> int:
    workspace = ensure_workspace(args.workspace)
    sessions = _session_manager(workspace)
    events = sessions.replay(args.session_id)
    replay = SessionReplay()
    report = replay.build(args.session_id, events)
    if args.json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    else:
        for line in replay.timeline(events):
            print(line)
        print(
            f"\nReplay {'VALID' if report.valid else 'INVALID'}: "
            f"events={report.event_count}, turns={report.turns}, "
            f"tools={report.tool_results}/{report.tool_requests}, "
            f"terminal={report.terminal_reason or 'missing'}"
        )
        if report.unmatched_tool_calls:
            print(f"Unmatched tool calls: {', '.join(report.unmatched_tool_calls)}")
        if report.orphan_tool_results:
            print(f"Orphan tool results: {', '.join(report.orphan_tool_results)}")
        if report.duplicate_tool_calls:
            print(f"Duplicate tool calls: {', '.join(report.duplicate_tool_calls)}")
        if report.duplicate_tool_results:
            print(f"Duplicate tool results: {', '.join(report.duplicate_tool_results)}")
    return 0 if report.valid else 1


async def _run_eval(args: argparse.Namespace) -> int:
    base_workspace = ensure_workspace(args.workspace)
    suite = EvalSuite.load(args.spec)

    async def run_case(case: EvalCase, workspace: Path) -> AgentRunResult:
        case_args = argparse.Namespace(**vars(args))
        case_args.workspace = str(workspace)
        case_args.task = case.task
        case_args.trace = True
        return await _run_task(case_args, run_mode=case.mode)

    report = await EvalRunner(run_case).run(suite, base_workspace=base_workspace)
    payload = report.to_dict()
    rendered = json.dumps(payload, ensure_ascii=False, indent=2)
    print(rendered)
    if args.report:
        report_path = (base_workspace / args.report).resolve()
        if not report_path.is_relative_to(base_workspace):
            raise ValueError("evaluation report path must stay inside the base workspace")
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(rendered + "\n", encoding="utf-8")
    return 0 if report.passed == report.total else 1


def main(argv: list[str] | None = None) -> None:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "sessions":
            code = _list_sessions(args)
        elif args.command == "models":
            code = _list_models(args)
        elif args.command == "replay":
            code = _replay_session(args)
        elif args.command == "eval":
            code = asyncio.run(_run_eval(args))
        elif args.command == "run":
            result = asyncio.run(_run_task(args, run_mode="execute"))
            code = 0 if result.success else 1
        elif args.command == "plan":
            result = asyncio.run(_run_task(args, run_mode="plan"))
            code = 0 if result.success else 1
        elif args.command == "resume":
            code = asyncio.run(_resume(args))
        else:
            code = asyncio.run(_interactive_new(args))
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"craft: {exc}", file=sys.stderr)
        code = 2
    raise SystemExit(code)


if __name__ == "__main__":
    main()
