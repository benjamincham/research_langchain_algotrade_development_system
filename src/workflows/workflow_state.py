"""
LangGraph Workflow State.

This module defines the WorkflowState TypedDict and related schemas for the
main LangGraph workflow orchestration.
"""

from typing import TypedDict, List, Optional, Literal, Dict, Any, Callable
from datetime import datetime
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))


class WorkflowState(TypedDict):
    """State passed between workflow nodes."""

    # User input (immutable)
    ticker: str
    research_directive: str
    quality_criteria: Dict[str, float]
    timeframe: str
    max_strategy_iterations: int
    max_research_iterations: int
    max_total_iterations: int
    max_parallel_workers: int

    # Research phase
    research_findings: Optional[Dict]
    research_iteration: int
    research_history: List[Dict]

    # Strategy phase
    strategies: Optional[List[Dict]]
    strategy_iteration: int
    strategy_history: List[Dict]

    # Backtest phase
    backtest_results: Optional[List[Dict]]
    best_strategy: Optional[Dict]
    best_metrics: Optional[Dict[str, float]]

    # Quality gate phase
    next_action: Optional[Literal["success", "tune", "fix", "refine", "research", "abandon"]]
    failure_analysis: Optional[Dict]
    trajectory_analysis: Optional[Dict]
    experiment_history: List[Dict]

    # Final state
    final_status: Optional[Literal["success", "abandoned", "failed"]]
    total_iterations: int
    output: Dict


class WorkflowConfig:
    """Configuration for workflow execution."""

    def __init__(
        self,
        llm: Any,
        memory_manager: Any,
        tool_registry: Any,
        on_research_complete: Optional[Callable] = None,
        on_strategy_complete: Optional[Callable] = None,
        on_backtest_complete: Optional[Callable] = None,
        on_quality_gate_complete: Optional[Callable] = None,
        num_strategy_variants: int = 5,
        enable_walk_forward: bool = False,
        enable_paper_trading: bool = False
    ):
        self.llm = llm
        self.memory_manager = memory_manager
        self.tool_registry = tool_registry
        self.on_research_complete = on_research_complete
        self.on_strategy_complete = on_strategy_complete
        self.on_backtest_complete = on_backtest_complete
        self.on_quality_gate_complete = on_quality_gate_complete
        self.num_strategy_variants = num_strategy_variants
        self.enable_walk_forward = enable_walk_forward
        self.enable_paper_trading = enable_paper_trading


class ResearchPhase:
    """Helper class for research phase data."""

    def __init__(self, findings: Dict, iteration: int):
        self.findings = findings
        self.iteration = iteration

    def to_dict(self) -> Dict:
        return {
            "findings": self.findings,
            "iteration": self.iteration
        }


class StrategyPhase:
    """Helper class for strategy phase data."""

    def __init__(self, strategies: List[Dict], iteration: int):
        self.strategies = strategies
        self.iteration = iteration

    def to_dict(self) -> Dict:
        return {
            "strategies": self.strategies,
            "iteration": self.iteration
        }


class BacktestPhase:
    """Helper class for backtest phase data."""

    def __init__(self, results: List[Dict], best: Dict):
        self.results = results
        self.best = best

    def to_dict(self) -> Dict:
        return {
            "results": self.results,
            "best": self.best
        }


class QualityGatePhase:
    """Helper class for quality gate phase data."""

    def __init__(
        self,
        next_action: str,
        failure_analysis: Optional[Dict] = None,
        trajectory_analysis: Optional[Dict] = None
    ):
        self.next_action = next_action
        self.failure_analysis = failure_analysis
        self.trajectory_analysis = trajectory_analysis

    def to_dict(self) -> Dict:
        return {
            "next_action": self.next_action,
            "failure_analysis": self.failure_analysis,
            "trajectory_analysis": self.trajectory_analysis
        }


class WorkflowStateFactory:
    """Factory for creating workflow state."""

    @staticmethod
    def create_initial(
        ticker: str,
        research_directive: str,
        quality_criteria: Dict[str, float],
        timeframe: str = "1d",
        max_strategy_iterations: int = 5,
        max_research_iterations: int = 3,
        max_total_iterations: int = 15,
        max_parallel_workers: int = 5
    ) -> WorkflowState:
        """Create initial workflow state."""
        return WorkflowState(
            ticker=ticker,
            research_directive=research_directive,
            quality_criteria=quality_criteria,
            timeframe=timeframe,
            max_strategy_iterations=max_strategy_iterations,
            max_research_iterations=max_research_iterations,
            max_total_iterations=max_total_iterations,
            max_parallel_workers=max_parallel_workers,
            research_findings=None,
            research_iteration=0,
            research_history=[],
            strategies=None,
            strategy_iteration=0,
            strategy_history=[],
            backtest_results=None,
            best_strategy=None,
            best_metrics=None,
            next_action=None,
            failure_analysis=None,
            trajectory_analysis=None,
            experiment_history=[],
            final_status=None,
            total_iterations=0,
            output={}
        )

    @staticmethod
    def with_research(
        state: WorkflowState,
        findings: Dict
    ) -> WorkflowState:
        """Add research findings to state."""
        return {
            **state,
            "research_findings": findings,
            "research_iteration": state["research_iteration"] + 1,
            "research_history": state["research_history"] + [{
                "iteration": state["research_iteration"] + 1,
                "findings": findings
            }]
        }

    @staticmethod
    def with_strategies(
        state: WorkflowState,
        strategies: List[Dict]
    ) -> WorkflowState:
        """Add strategies to state."""
        return {
            **state,
            "strategies": strategies,
            "strategy_iteration": state["strategy_iteration"] + 1,
            "strategy_history": state["strategy_history"] + [{
                "iteration": state["strategy_iteration"] + 1,
                "strategies": strategies
            }]
        }

    @staticmethod
    def with_backtest(
        state: WorkflowState,
        results: List[Dict],
        best_strategy: Dict,
        best_metrics: Dict[str, float]
    ) -> WorkflowState:
        """Add backtest results to state."""
        return {
            **state,
            "backtest_results": results,
            "best_strategy": best_strategy,
            "best_metrics": best_metrics
        }

    @staticmethod
    def with_quality_gate(
        state: WorkflowState,
        next_action: str,
        failure_analysis: Optional[Dict] = None,
        trajectory_analysis: Optional[Dict] = None
    ) -> WorkflowState:
        """Add quality gate results to state."""
        return {
            **state,
            "next_action": next_action,
            "failure_analysis": failure_analysis,
            "trajectory_analysis": trajectory_analysis,
            "experiment_history": state["experiment_history"] + [{
                "iteration": state["total_iterations"] + 1,
                "action": next_action,
                "metrics": state.get("best_metrics"),
                "failure_analysis": failure_analysis,
                "trajectory_analysis": trajectory_analysis
            }],
            "total_iterations": state["total_iterations"] + 1
        }

    @staticmethod
    def final_success(state: WorkflowState) -> WorkflowState:
        """Mark workflow as successful."""
        return {
            **state,
            "final_status": "success",
            "output": {
                "best_strategy": state.get("best_strategy"),
                "best_metrics": state.get("best_metrics"),
                "total_iterations": state["total_iterations"],
                "research_iterations": state["research_iteration"],
                "strategy_iterations": state["strategy_iteration"]
            }
        }

    @staticmethod
    def final_abandoned(state: WorkflowState, reason: str) -> WorkflowState:
        """Mark workflow as abandoned."""
        return {
            **state,
            "final_status": "abandoned",
            "output": {
                "reason": reason,
                "total_iterations": state["total_iterations"],
                "experiment_history": state["experiment_history"],
                "best_metrics": state.get("best_metrics")
            }
        }


class WorkflowStateValidator:
    """Validates workflow state transitions."""

    VALID_ACTIONS = {"success", "tune", "fix", "refine", "research", "abandon"}
    STRATEGY_ACTIONS = {"tune", "fix", "refine"}
    RESEARCH_ACTIONS = {"research"}

    @staticmethod
    def validate_action(action: str) -> bool:
        """Validate quality gate action."""
        return action in WorkflowStateValidator.VALID_ACTIONS

    @staticmethod
    def is_strategy_refinement(action: str) -> bool:
        """Check if action is strategy refinement."""
        return action in WorkflowStateValidator.STRATEGY_ACTIONS

    @staticmethod
    def is_research_refinement(action: str) -> bool:
        """Check if action is research refinement."""
        return action in WorkflowStateValidator.RESEARCH_ACTIONS

    @staticmethod
    def can_continue(state: WorkflowState) -> bool:
        """Check if workflow can continue."""
        if state["final_status"] is not None:
            return False

        if state["total_iterations"] >= state["max_total_iterations"]:
            return False

        return True

    @staticmethod
    def check_iteration_limits(
        state: WorkflowState,
        action: str
    ) -> tuple[bool, str]:
        """Check if action is allowed within iteration limits."""
        # Check total iterations
        if state["total_iterations"] >= state["max_total_iterations"]:
            return False, "Max total iterations reached"

        # Check strategy iterations
        if action in WorkflowStateValidator.STRATEGY_ACTIONS:
            if state["strategy_iteration"] >= state["max_strategy_iterations"]:
                return False, "Max strategy iterations reached"

        # Check research iterations
        if action in WorkflowStateValidator.RESEARCH_ACTIONS:
            if state["research_iteration"] >= state["max_research_iterations"]:
                return False, "Max research iterations reached"

        return True, "OK"


class WorkflowStateMerger:
    """Merges partial state updates."""

    @staticmethod
    def merge(current: WorkflowState, update: Dict) -> WorkflowState:
        """Merge update into current state."""
        return {**current, **update}

    @staticmethod
    def merge_research(current: WorkflowState, findings: Dict) -> WorkflowState:
        """Merge research findings."""
        return WorkflowStateMerger.merge(current, {
            "research_findings": findings,
            "research_iteration": current["research_iteration"] + 1
        })

    @staticmethod
    def merge_strategies(current: WorkflowState, strategies: List[Dict]) -> WorkflowState:
        """Merge strategies."""
        return WorkflowStateMerger.merge(current, {
            "strategies": strategies,
            "strategy_iteration": current["strategy_iteration"] + 1
        })

    @staticmethod
    def merge_backtest(
        current: WorkflowState,
        results: List[Dict],
        best: Dict,
        metrics: Dict
    ) -> WorkflowState:
        """Merge backtest results."""
        return WorkflowStateMerger.merge(current, {
            "backtest_results": results,
            "best_strategy": best,
            "best_metrics": metrics
        })
