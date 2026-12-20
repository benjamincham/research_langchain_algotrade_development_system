"""
End-to-end tests for the Research LangChain AlgoTrade Development System.

These tests verify the complete workflow from research to execution.
"""

import pytest
from datetime import datetime
import asyncio
import sys
import os

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))


class TestStrategyAgentE2E:
    """End-to-end tests for StrategyAgent."""

    def test_strategy_generation_workflow(self):
        """Test complete strategy generation workflow."""
        from src.agents.strategy_agent import (
            StrategyAgent,
            StrategyGenerationRequest,
            RiskParameters,
            EntryRule,
            ExitRule,
        )

        # Create agent
        agent = StrategyAgent()

        # Create request
        request = StrategyGenerationRequest(
            research_findings_id="rf_test123",
            quality_criteria={
                "sharpe_ratio": 1.0,
                "max_drawdown": 0.15
            },
            num_variants=3,
            iteration=1
        )

        # Run generation (synchronous mock)
        result = asyncio.run(agent.run(request))

        # Verify results
        assert result is not None
        assert len(result.strategies) >= 1
        assert len(result.variants) >= 3
        assert "iteration" in result.generation_metadata

    def test_strategy_with_momentum_research(self):
        """Test strategy generation with momentum research findings."""
        from src.agents.strategy_agent import (
            StrategyAgent,
            StrategyGenerationRequest,
        )

        agent = StrategyAgent()

        # Simulate research findings for uptrend
        request = StrategyGenerationRequest(
            research_findings_id="rf_momentum",
            quality_criteria={"sharpe_ratio": 1.5},
            num_variants=5,
            iteration=1
        )

        result = asyncio.run(agent.run(request))

        # Verify momentum strategy was generated
        assert len(result.strategies) > 0
        strategy = result.strategies[0]

        # Check strategy has required components
        assert strategy.name is not None
        assert len(strategy.entry_rules) >= 1
        assert strategy.risk_parameters is not None


class TestBacktestAgentE2E:
    """End-to-end tests for BacktestAgent."""

    def test_backtest_execution_workflow(self):
        """Test complete backtest execution workflow."""
        from src.agents.backtest_agent import (
            BacktestAgent,
            BacktestConfig,
            BacktestRequest,
        )
        from datetime import timedelta

        # Create agent
        agent = BacktestAgent()

        # Create config
        config = BacktestConfig(
            strategy_id="strat_test",
            ticker="AAPL",
            start_date=datetime.utcnow() - timedelta(days=365),
            end_date=datetime.utcnow(),
            initial_capital=100000,
            position_size=0.1
        )

        # Create request
        request = BacktestRequest(
            strategy_id="strat_test",
            config=config
        )

        # Run backtest
        result = asyncio.run(agent.run(request))

        # Verify results
        assert result is not None
        assert result.backtest_id is not None
        assert result.result is not None
        assert result.result.sharpe_ratio is not None

    def test_backtest_with_multiple_strategies(self):
        """Test backtesting multiple strategies."""
        from src.agents.backtest_agent import (
            BacktestAgent,
            BacktestConfig,
            BacktestRequest,
        )
        from datetime import timedelta

        agent = BacktestAgent()

        # Create configs for multiple strategies
        tickers = ["AAPL", "GOOGL", "MSFT"]
        results = []

        for ticker in tickers:
            config = BacktestConfig(
                strategy_id=f"strat_{ticker}",
                ticker=ticker,
                start_date=datetime.utcnow() - timedelta(days=180),
                end_date=datetime.utcnow()
            )

            result = asyncio.run(agent.run(
                BacktestRequest(strategy_id=f"strat_{ticker}", config=config)
            ))

            results.append(result)

        # Verify all results
        assert len(results) == 3
        for result in results:
            assert result.result.sharpe_ratio is not None
            assert result.result.max_drawdown is not None


class TestExecutionAgentE2E:
    """End-to-end tests for ExecutionAgent."""

    def test_order_generation_workflow(self):
        """Test complete order generation workflow."""
        from src.agents.execution_agent import (
            ExecutionAgent,
            ExecutionConfig,
            ExecutionSignal,
            ExecutionRequest,
            OrderType,
        )

        # Create agent
        agent = ExecutionAgent()

        # Create signal
        signal = ExecutionSignal(
            signal_id="sig_test",
            strategy_id="strat_test",
            ticker="AAPL",
            signal_type="entry",
            action="buy",
            quantity=100,
            order_type=OrderType.MARKET
        )

        # Create config
        config = ExecutionConfig(
            strategy_id="strat_test",
            broker="paper"
        )

        # Create request
        request = ExecutionRequest(
            strategy_id="strat_test",
            signal=signal,
            config=config
        )

        # Execute order
        result = asyncio.run(agent.run(request))

        # Verify results
        assert result is not None
        assert result.order_id is not None
        assert result.order is not None
        assert result.order.ticker == "AAPL"

    def test_order_validation(self):
        """Test order validation."""
        from src.agents.execution_agent import (
            ExecutionAgent,
            ExecutionConfig,
            ExecutionSignal,
            ExecutionRequest,
            OrderType,
        )

        agent = ExecutionAgent()

        # Create invalid signal (zero quantity)
        signal = ExecutionSignal(
            signal_id="sig_invalid",
            strategy_id="strat_test",
            ticker="AAPL",
            signal_type="entry",
            action="buy",
            quantity=0,  # Invalid
            order_type=OrderType.MARKET
        )

        config = ExecutionConfig(strategy_id="strat_test", broker="paper")
        request = ExecutionRequest(
            strategy_id="strat_test",
            signal=signal,
            config=config
        )

        result = asyncio.run(agent.run(request))

        # Verify order was rejected
        assert result.order.status.value == "rejected"


class TestQualityGateE2E:
    """End-to-end tests for QualityGateAgent."""

    def test_quality_gate_evaluation(self):
        """Test quality gate evaluation workflow."""
        from src.agents.quality_gate import QualityGateAgent

        agent = QualityGateAgent()

        # Create mock backtest results
        backtest_results = [
            {
                "sharpe_ratio": 1.5,
                "max_drawdown": 0.08,
                "win_rate": 0.60,
                "profit_factor": 2.0,
                "total_trades": 50
            }
        ]

        quality_criteria = {
            "sharpe_ratio": 1.0,
            "max_drawdown": 0.15
        }

        experiment_history = []

        # Run evaluation
        result = asyncio.run(agent.run(
            backtest_results=backtest_results,
            quality_criteria=quality_criteria,
            experiment_history=experiment_history
        ))

        # Verify results
        assert result is not None
        assert result.passed is True
        assert result.overall_score >= 0.7
        assert result.next_action == "success"

    def test_quality_gate_failure_analysis(self):
        """Test quality gate failure analysis."""
        from src.agents.quality_gate import QualityGateAgent

        agent = QualityGateAgent()

        # Create failing backtest result
        backtest_results = [
            {
                "sharpe_ratio": 0.5,  # Below threshold
                "max_drawdown": 0.25,  # Above threshold
                "win_rate": 0.30,
                "profit_factor": 0.8,
                "total_trades": 20
            }
        ]

        quality_criteria = {
            "sharpe_ratio": 1.0,
            "max_drawdown": 0.15
        }

        experiment_history = [
            {"metrics": {"sharpe_ratio": 0.4}},
            {"metrics": {"sharpe_ratio": 0.45}}
        ]

        result = asyncio.run(agent.run(
            backtest_results=backtest_results,
            quality_criteria=quality_criteria,
            experiment_history=experiment_history
        ))

        # Verify failure analysis
        assert result.passed is False
        assert result.failure_analysis is not None
        assert result.next_action in ["tune", "fix", "refine", "research"]


class TestWorkflowStateE2E:
    """End-to-end tests for WorkflowState."""

    def test_state_factory_workflow(self):
        """Test workflow state factory through complete workflow."""
        from src.workflows.workflow_state import (
            WorkflowStateFactory,
            WorkflowStateValidator,
        )

        # Create initial state
        state = WorkflowStateFactory.create_initial(
            ticker="AAPL",
            research_directive="Find momentum alpha",
            quality_criteria={"sharpe_ratio": 1.0}
        )

        # Verify initial state
        assert state["ticker"] == "AAPL"
        assert state["research_iteration"] == 0
        assert state["strategy_iteration"] == 0

        # Add research findings
        research_findings = {
            "findings_id": "rf_123",
            "technical": {"trend": "uptrend"},
            "fundamental": {"pe_ratio": 25},
            "sentiment": {"news_sentiment": "positive"},
            "alpha_hypothesis": "Momentum continues",
            "confidence": 0.85
        }
        state = WorkflowStateFactory.with_research(state, research_findings)
        assert state["research_iteration"] == 1
        assert state["research_findings"] is not None

        # Add strategies
        strategies = [{"strategy_id": "strat_1", "name": "Momentum Strategy"}]
        state = WorkflowStateFactory.with_strategies(state, strategies)
        assert state["strategy_iteration"] == 1

        # Add backtest results
        backtest_results = [{"sharpe_ratio": 1.2, "max_drawdown": 0.05}]
        best_strategy = {"strategy_id": "strat_1"}
        best_metrics = {"sharpe_ratio": 1.2}
        state = WorkflowStateFactory.with_backtest(
            state, backtest_results, best_strategy, best_metrics
        )
        assert state["backtest_results"] is not None

        # Add quality gate result
        state = WorkflowStateFactory.with_quality_gate(
            state, "success", None, None
        )
        assert state["next_action"] == "success"
        assert state["total_iterations"] == 1

        # Finalize
        final_state = WorkflowStateFactory.final_success(state)
        assert final_state["final_status"] == "success"

    def test_state_iteration_limits(self):
        """Test workflow state iteration limits."""
        from src.workflows.workflow_state import WorkflowStateFactory, WorkflowStateValidator

        state = WorkflowStateFactory.create_initial(
            ticker="AAPL",
            research_directive="Test",
            quality_criteria={},
            max_strategy_iterations=2,
            max_research_iterations=1,
            max_total_iterations=3
        )

        # Verify limits
        assert state["max_strategy_iterations"] == 2
        assert state["max_research_iterations"] == 1
        assert state["max_total_iterations"] == 3

        # Check iteration validation
        assert WorkflowStateValidator.check_iteration_limits(state, "tune")[0] is True
        assert WorkflowStateValidator.check_iteration_limits(state, "research")[0] is True


class TestIntegrationE2E:
    """Integration tests combining multiple components."""

    def test_research_to_strategy_pipeline(self):
        """Test complete pipeline from research to strategy."""
        from src.agents.strategy_agent import StrategyAgent, StrategyGenerationRequest

        agent = StrategyAgent()

        # Generate strategy from research
        request = StrategyGenerationRequest(
            research_findings_id="rf_pipeline_test",
            quality_criteria={"sharpe_ratio": 1.0},
            num_variants=5
        )

        result = asyncio.run(agent.run(request))

        # Verify pipeline output
        assert len(result.strategies) >= 1
        assert len(result.variants) == 5 * len(result.strategies)

    def test_strategy_to_backtest_pipeline(self):
        """Test complete pipeline from strategy to backtest."""
        from datetime import timedelta
        from src.agents.backtest_agent import BacktestAgent, BacktestConfig, BacktestRequest

        agent = BacktestAgent()

        # Backtest a strategy
        config = BacktestConfig(
            strategy_id="strat_pipeline",
            ticker="AAPL",
            start_date=datetime.utcnow() - timedelta(days=365),
            end_date=datetime.utcnow()
        )

        result = asyncio.run(agent.run(
            BacktestRequest(strategy_id="strat_pipeline", config=config)
        ))

        # Verify backtest output
        assert result.result.sharpe_ratio is not None
        assert result.result.max_drawdown is not None
        assert result.result.total_trades >= 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
