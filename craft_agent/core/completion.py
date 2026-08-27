from __future__ import annotations

from dataclasses import dataclass, field

from .state import AgentPhase, AgentState


@dataclass(slots=True)
class CompletionDecision:
    accepted: bool
    reasons: list[str] = field(default_factory=list)

    @property
    def feedback(self) -> str:
        if self.accepted:
            return "Completion accepted."
        return "Completion gate rejected the request:\n- " + "\n- ".join(self.reasons)


class CompletionGate:
    """Programmatic evidence gate; the model cannot declare itself done unilaterally."""

    def evaluate(
        self,
        state: AgentState,
        *,
        requested_finish: bool,
        read_only_task: bool = False,
    ) -> CompletionDecision:
        reasons: list[str] = []
        if not requested_finish:
            reasons.append("Call the finish tool with a final outcome and evidence.")
        if state.plan_items and not state.all_plan_items_completed:
            reasons.append("One or more plan items are not completed.")
        current_successes = [
            run
            for run in state.verification_runs
            if run.get("exit_code") == 0 and not run.get("stale", False)
        ]
        if state.modified_files and not current_successes:
            reasons.append("Files changed but no current successful verification is recorded.")
        unreviewed = state.modified_files - state.reviewed_files
        if unreviewed:
            reasons.append(
                "Modified files have not been reviewed after the latest write: "
                + ", ".join(sorted(unreviewed))
            )
        if not read_only_task and state.phase in {AgentPhase.INSPECT, AgentPhase.PLAN}:
            reasons.append("The task never progressed beyond inspection/planning.")
        unexplained_failures = [
            run
            for run in state.verification_runs
            if run.get("exit_code", 0) != 0
            and not run.get("resolved")
            and not run.get("stale", False)
        ]
        if unexplained_failures:
            reasons.append("There are unresolved verification failures.")
        return CompletionDecision(accepted=not reasons, reasons=reasons)
