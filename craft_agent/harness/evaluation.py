from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from craft_agent.core.loop import AgentRunResult


@dataclass(slots=True, frozen=True)
class EvalCase:
    id: str
    task: str
    workspace: str = "."
    mode: str = "execute"
    expect: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True, frozen=True)
class EvalSuite:
    name: str
    cases: tuple[EvalCase, ...]

    @classmethod
    def load(cls, path: str | Path) -> EvalSuite:
        source = Path(path)
        raw = _load_document(source)
        if not isinstance(raw, Mapping):
            raise ValueError("evaluation spec must be an object")
        cases_raw = raw.get("cases")
        if not isinstance(cases_raw, list) or not cases_raw:
            raise ValueError("evaluation spec requires a non-empty cases list")
        cases: list[EvalCase] = []
        seen: set[str] = set()
        for index, item in enumerate(cases_raw):
            if not isinstance(item, Mapping):
                raise ValueError(f"cases[{index}] must be an object")
            case_id = str(item.get("id", f"case-{index + 1}"))
            task = item.get("task")
            if not isinstance(task, str) or not task.strip():
                raise ValueError(f"cases[{index}].task must be a non-empty string")
            if case_id in seen:
                raise ValueError(f"duplicate evaluation case id: {case_id}")
            seen.add(case_id)
            mode = str(item.get("mode", "execute"))
            if mode not in {"execute", "plan"}:
                raise ValueError(f"cases[{index}].mode must be execute or plan")
            expect = item.get("expect", {})
            if not isinstance(expect, Mapping):
                raise ValueError(f"cases[{index}].expect must be an object")
            cases.append(
                EvalCase(
                    id=case_id,
                    task=task,
                    workspace=str(item.get("workspace", ".")),
                    mode=mode,
                    expect=dict(expect),
                )
            )
        return cls(str(raw.get("name", source.stem)), tuple(cases))


@dataclass(slots=True)
class EvalCaseResult:
    id: str
    passed: bool
    agent_success: bool
    session_id: str
    turns: int
    cost_usd: float
    failures: list[str] = field(default_factory=list)


@dataclass(slots=True)
class EvalReport:
    name: str
    results: list[EvalCaseResult]

    @property
    def passed(self) -> int:
        return sum(result.passed for result in self.results)

    @property
    def total(self) -> int:
        return len(self.results)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "total": self.total,
            "success_rate": self.passed / self.total if self.total else 0.0,
            "results": [asdict(result) for result in self.results],
        }


CaseRunner = Callable[[EvalCase, Path], Awaitable["AgentRunResult"]]


class EvalRunner:
    def __init__(self, run_case: CaseRunner) -> None:
        self.run_case = run_case

    async def run(self, suite: EvalSuite, *, base_workspace: str | Path) -> EvalReport:
        base = await asyncio.to_thread(_resolve_base, base_workspace)
        results: list[EvalCaseResult] = []
        for case in suite.cases:
            workspace = await asyncio.to_thread(_resolve_case_workspace, base, case.workspace)
            agent_result = await self.run_case(case, workspace)
            failures = self._check(case, workspace, agent_result)
            results.append(
                EvalCaseResult(
                    id=case.id,
                    passed=not failures,
                    agent_success=agent_result.success,
                    session_id=agent_result.state.session_id,
                    turns=agent_result.state.turn_count,
                    cost_usd=agent_result.state.estimated_cost_usd,
                    failures=failures,
                )
            )
        return EvalReport(suite.name, results)

    @staticmethod
    def _check(case: EvalCase, workspace: Path, result: AgentRunResult) -> list[str]:
        failures: list[str] = []
        expected_success = case.expect.get("success", True)
        if not isinstance(expected_success, bool):
            raise ValueError(f"case {case.id}: expect.success must be a boolean")
        if result.success != expected_success:
            failures.append(f"agent success was {result.success}, expected {expected_success}")
        for raw_path in _string_list(case.expect.get("files_exist", []), "files_exist"):
            path = _assertion_path(workspace, raw_path, case.id)
            if not path.is_file():
                failures.append(f"expected file does not exist: {raw_path}")
        contains = case.expect.get("files_contain", {})
        if not isinstance(contains, Mapping):
            raise ValueError(f"case {case.id}: files_contain must be an object")
        for raw_path, expected in contains.items():
            path = _assertion_path(workspace, str(raw_path), case.id)
            if not path.is_file():
                failures.append(f"cannot inspect missing file: {raw_path}")
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            for needle in _string_list(expected, f"files_contain.{raw_path}"):
                if needle not in text:
                    failures.append(f"{raw_path} does not contain {needle!r}")
        return failures


def _string_list(value: Any, field_name: str) -> list[str]:
    if isinstance(value, str):
        return [value]
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{field_name} must be a string or list of strings")
    return value


def _load_document(path: Path) -> Any:
    if not path.is_file():
        raise ValueError(f"evaluation spec does not exist: {path}")
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return json.loads(text)
    if path.suffix.lower() not in {".yaml", ".yml"}:
        raise ValueError("evaluation spec must use .json, .yaml, or .yml")
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - package dependency guards deployment errors
        raise RuntimeError("YAML evaluation specs require PyYAML") from exc
    return yaml.safe_load(text)


def _resolve_base(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _resolve_case_workspace(base: Path, raw_workspace: str) -> Path:
    workspace = (base / raw_workspace).resolve()
    if not workspace.is_relative_to(base):
        raise ValueError(f"evaluation workspace escapes base directory: {raw_workspace}")
    if not workspace.is_dir():
        raise ValueError(f"evaluation workspace does not exist: {workspace}")
    return workspace


def _assertion_path(workspace: Path, raw_path: str, case_id: str) -> Path:
    path = (workspace / raw_path).resolve()
    if not path.is_relative_to(workspace):
        raise ValueError(f"case {case_id}: assertion path escapes workspace")
    return path
