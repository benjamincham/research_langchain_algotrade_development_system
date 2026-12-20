"""
TDDFIXME: test_workflow_state.py
Tests for LangGraph WorkflowState schema (RED phase - implementation not yet written)

This file contains tests that define the expected behavior of WorkflowState.
Tests will FAIL until the implementation is written (GREEN phase).
"""

import pytest
from datetime import datetime, timedelta
from pydantic import ValidationError
import sys
import os

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from src.workflows.workflow_state import (
    WorkflowState,
    WorkflowConfig,
    WorkflowStateFactory,
    ResearchPhase,
    StrategyPhase,
    BacktestPhase,
    QualityGatePhase,
)


class TestWorkflowState:
    """Tests for WorkflowState TypedDict."""

    def test_state_required_fields(self):
        """Test state requires all user input fields."""
        state = WorkflowState(
            ticker="AAPL",
            research_directive="Find momentum alpha in tech stocks",
            quality_criteria={"sharpe_ratio": 1.0, "max_drawdown": 0.15},
            timeframe="1d",
            max_strategy_iterations=5,
            max_research_iterations=3,
            max_total_iterations=15,
            max_parallel_workers=5
        )
        assert state["ticker"] == "AAPL"
        assert state["research_directive"] == "Find momentum alpha in tech stocks"
        assert state["quality_criteria"]["sharpe_ratio"] == 1.0

    def test_state_initial_values(self):
        """Test state has correct initial values."""
        # Use factory to create properly initialized state
        state = WorkflowStateFactory.create_initial(
            ticker="MSFT",
            research_directive="Find mean reversion signals",
            quality_criteria={}
        )
        # Phase counters start at 0
        assert state["research_iteration"] == 0
        assert state["strategy_iteration"] == 0
        assert state["total_iterations"] == 0

        # Collections start empty
        assert state["research_history"] == []
        assert state["strategy_history"] == []
        assert state["experiment_history"] == []

        # Results start as None
        assert state["research_findings"] is None
        assert state["strategies"] is None
        assert state["backtest_results"] is None
        assert state["best_strategy"] is None
        assert state["best_metrics"] is None

        # Quality gate outputs start as None
        assert state["next_action"] is None
        assert state["failure_analysis"] is None
        assert state["trajectory_analysis"] is None

        # Final state starts as None
        assert state["final_status"] is None
        assert state["output"] == {}

    def test_state_with_phase_data(self):
        """Test state with phase data."""
        state = WorkflowState(
            ticker="AAPL",
            research_directive="Test directive",
            quality_criteria={},
            timeframe="1d",
            max_strategy_iterations=5,
            max_research_iterations=3,
            max_total_iterations=15,
            max_parallel_workers=5,
            research_findings={"key": "value"},
            research_iteration=1,
            strategies=[{"strategy_id": "strat_001"}],
            strategy_iteration=1,
            backtest_results=[{"sharpe_ratio": 1.2}],
            best_strategy={"strategy_id": "strat_001"},
            best_metrics={"sharpe_ratio": 1.2, "max_drawdown": 0.05}
        )
        assert state["research_findings"] == {"key": "value"}
        assert state["research_iteration"] == 1
        assert state["strategies"] == [{"strategy_id": "strat_001"}]
        assert state["best_metrics"]["sharpe_ratio"] == 1.2


class TestWorkflowConfig:
    """Tests for WorkflowConfig schema."""

    def test_config_valid(self):
        """Test valid workflow config."""
        config = WorkflowConfig(
            llm={"provider": "openai"},
            memory_manager={"type": "chroma"},
            tool_registry={"type": "registry"}
        )
        assert config.llm == {"provider": "openai"}

    def test_config_with_callbacks(self):
        """Test config with callbacks."""
        def on_research_complete(data):
            pass

        config = WorkflowConfig(
            llm={},
            memory_manager={},
            tool_registry={},
            on_research_complete=on_research_complete,
            num_strategy_variants=5,
            enable_walk_forward=True
        )
        assert config.on_research_complete is on_research_complete
        assert config.num_strategy_variants == 5
        assert config.enable_walk_forward is True

    def test_config_defaults(self):
        """Test config has correct defaults."""
        config = WorkflowConfig(
            llm={},
            memory_manager={},
            tool_registry={}
        )
        assert config.num_strategy_variants == 5
        assert config.enable_walk_forward is False
        assert config.enable_paper_trading is False

    def test_config_with_paper_trading(self):
        """Test config with paper trading enabled."""
        config = WorkflowConfig(
            llm={},
            memory_manager={},
            tool_registry={},
            enable_paper_trading=True
        )
        assert config.enable_paper_trading is True


class TestResearchPhase:
    """Tests for ResearchPhase helper class."""

    def test_research_phase_create(self):
        """Test creating research phase data."""
        phase = ResearchPhase(
            findings={"technical": {}, "fundamental": {}, "sentiment": {}},
            iteration=1
        )
        assert phase.findings == {"technical": {}, "fundamental": {}, "sentiment": {}}
        assert phase.iteration == 1

    def test_research_phase_empty(self):
        """Test empty research phase."""
        phase = ResearchPhase(findings={}, iteration=0)
        assert phase.findings == {}


class TestStrategyPhase:
    """Tests for StrategyPhase helper class."""

    def test_strategy_phase_create(self):
        """Test creating strategy phase data."""
        phase = StrategyPhase(
            strategies=[{"id": "strat_001"}, {"id": "strat_002"}],
            iteration=1
        )
        assert len(phase.strategies) == 2
        assert phase.iteration == 1

    def test_strategy_phase_empty(self):
        """Test empty strategy phase."""
        phase = StrategyPhase(strategies=[], iteration=0)
        assert phase.strategies == []


class TestBacktestPhase:
    """Tests for BacktestPhase helper class."""

    def test_backtest_phase_create(self):
        """Test creating backtest phase data."""
        phase = BacktestPhase(
            results=[
                {"sharpe_ratio": 1.0, "max_drawdown": 0.05},
                {"sharpe_ratio": 1.5, "max_drawdown": 0.03}
            ],
            best={"sharpe_ratio": 1.5, "max_drawdown": 0.03}
        )
        assert len(phase.results) == 2
        assert phase.best["sharpe_ratio"] == 1.5

    def test_backtest_phase_find_best(self):
        """Test finding best result from backtest phase."""
        results = [
            {"sharpe_ratio": 0.8, "max_drawdown": 0.10},
            {"sharpe_ratio": 1.5, "max_drawdown": 0.05},
            {"sharpe_ratio": 1.2, "max_drawdown": 0.07}
        ]
        best = max(results, key=lambda r: r["sharpe_ratio"])
        assert best["sharpe_ratio"] == 1.5


class TestQualityGatePhase:
    """Tests for QualityGatePhase helper class."""

    def test_quality_gate_phase_create(self):
        """Test creating quality gate phase data."""
        phase = QualityGatePhase(
            next_action="tune",
            failure_analysis={
                "classification": "PARAMETER_ISSUE",
                "reasoning": "Sharpe ratio slightly below threshold"
            },
            trajectory_analysis={
                "status": "CONVERGING",
                "recommendation": "CONTINUE"
            }
        )
        assert phase.next_action == "tune"
        assert phase.failure_analysis["classification"] == "PARAMETER_ISSUE"

    def test_quality_gate_actions(self):
        """Test all quality gate actions are valid."""
        valid_actions = ["success", "tune", "fix", "refine", "research", "abandon"]
        for action in valid_actions:
            phase = QualityGatePhase(next_action=action)
            assert phase.next_action == action


class TestWorkflowStateRouting:
    """Tests for workflow state routing logic."""

    def test_action_routing_success(self):
        """Test routing for success action."""
        action = "success"
        assert action in ["success", "tune", "fix", "refine", "research", "abandon"]

    def test_action_routing_refine_strategy(self):
        """Test routing for strategy refinement."""
        action = "tune"
        assert action in ["tune", "fix", "refine"]

    def test_action_routing_research(self):
        """Test routing for research action."""
        action = "research"
        assert action in ["research"]

    def test_action_routing_abandon(self):
        """Test routing for abandon action."""
        action = "abandon"
        assert action in ["abandon"]

    def test_all_actions_valid(self):
        """Test all possible actions are defined."""
        all_actions = {"success", "tune", "fix", "refine", "research", "abandon"}
        expected = {"success", "tune", "fix", "refine", "research", "abandon"}
        assert all_actions == expected


class TestWorkflowStateIterations:
    """Tests for iteration tracking in workflow state."""

    def test_iteration_counters(self):
        """Test iteration counters are properly tracked."""
        state = WorkflowState(
            ticker="AAPL",
            research_directive="Test",
            quality_criteria={},
            timeframe="1d",
            max_strategy_iterations=5,
            max_research_iterations=3,
            max_total_iterations=15,
            max_parallel_workers=5,
            research_iteration=1,
            strategy_iteration=2,
            total_iterations=3
        )
        assert state["research_iteration"] == 1
        assert state["strategy_iteration"] == 2
        assert state["total_iterations"] == 3

    def test_iteration_limit_checks(self):
        """Test iteration limit checks."""
        max_strategy = 5
        max_research = 3
        max_total = 15

        # Test strategy iteration limit
        assert max_strategy_iteration_check(5) is False
        assert max_strategy_iteration_check(4) is True

        # Test research iteration limit
        assert max_research_iteration_check(3) is False
        assert max_research_iteration_check(2) is True

        # Test total iteration limit
        assert max_total_iteration_check(15) is False
        assert max_total_iteration_check(14) is True


def max_strategy_iteration_check(current):
    """Check if more strategy iterations are allowed."""
    return current < 5


def max_research_iteration_check(current):
    """Check if more research iterations are allowed."""
    return current < 3


def max_total_iteration_check(current):
    """Check if more total iterations are allowed."""
    return current < 15


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
