"""
LangGraph Workflow - Main orchestration workflow.

This module implements the main LangGraph workflow that orchestrates
all agents (ResearchAgent, StrategyAgent, BacktestAgent, QualityGateAgent)
into a cohesive system.
"""

import asyncio
from datetime import datetime
from typing import Dict, Any, Optional

from src.workflows.workflow_state import (
    WorkflowState,
    WorkflowConfig,
    WorkflowStateFactory,
    WorkflowStateValidator,
)
from src.agents.research_agent import ResearchAgent
from src.agents.strategy_agent import StrategyAgent, StrategyGenerationRequest
from src.agents.backtest_agent import BacktestAgent, BacktestConfig
from src.agents.quality_gate import QualityGateAgent


class LangGraphWorkflow:
    """Main LangGraph workflow orchestrator."""

    def __init__(self, config: WorkflowConfig):
        self.config = config

        # Initialize agents
        self.research_agent = ResearchAgent(
            llm=config.llm,
            memory_manager=config.memory_manager,
            tool_registry=config.tool_registry
        )
        self.strategy_agent = StrategyAgent(
            llm=config.llm,
            memory_manager=config.memory_manager,
            tool_registry=config.tool_registry,
            num_variants=config.num_strategy_variants
        )
        self.backtest_agent = BacktestAgent(
            llm=config.llm,
            memory_manager=config.memory_manager,
            tool_registry=config.tool_registry
        )
        self.quality_gate_agent = QualityGateAgent(
            llm=config.llm,
            memory_manager=config.memory_manager,
            tool_registry=config.tool_registry
        )

    async def run(self, user_input: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute the complete workflow.

        Args:
            user_input: Dictionary with ticker, research_directive, quality_criteria, etc.

        Returns:
            Final workflow result
        """
        # Create initial state
        state = WorkflowStateFactory.create_initial(
            ticker=user_input["ticker"],
            research_directive=user_input["research_directive"],
            quality_criteria=user_input.get("quality_criteria", {}),
            timeframe=user_input.get("timeframe", "1d"),
            max_strategy_iterations=user_input.get("max_strategy_iterations", 5),
            max_research_iterations=user_input.get("max_research_iterations", 3),
            max_total_iterations=user_input.get("max_total_iterations", 15),
            max_parallel_workers=user_input.get("max_parallel_workers", 5)
        )

        # Execute workflow loop
        while WorkflowStateValidator.can_continue(state):
            # Phase 1: Research
            state = await self._run_research_phase(state)

            # Phase 2: Strategy Development
            state = await self._run_strategy_phase(state)

            # Phase 3: Backtesting
            state = await self._run_backtest_phase(state)

            # Phase 4: Quality Gate
            state = await self._run_quality_gate_phase(state)

            # Check for completion
            if state["next_action"] == "success":
                return WorkflowStateFactory.final_success(state)

            if state["next_action"] == "abandon":
                return WorkflowStateFactory.final_abandoned(
                    state,
                    state.get("failure_analysis", {}).get("reason", "Unknown reason")
                )

        # Max iterations reached
        return WorkflowStateFactory.final_abandoned(
            state,
            "Max iterations reached"
        )

    async def _run_research_phase(self, state: WorkflowState) -> WorkflowState:
        """Execute research phase."""
        # Call research agent
        research_result = await self.research_agent.run(
            ticker=state["ticker"],
            directive=state["research_directive"]
        )

        # Update state
        state = WorkflowStateFactory.with_research(
            state,
            research_result.findings.dict()
        )

        # Call callback if configured
        if self.config.on_research_complete:
            self.config.on_research_complete(state)

        return state

    async def _run_strategy_phase(self, state: WorkflowState) -> WorkflowState:
        """Execute strategy development phase."""
        # Check for feedback from previous iteration
        feedback = None
        if state.get("failure_analysis"):
            feedback = state["failure_analysis"]

        # Generate strategy request
        request = StrategyGenerationRequest(
            research_findings_id=state["research_findings"].get("findings_id", "unknown"),
            quality_criteria=state["quality_criteria"],
            num_variants=self.config.num_strategy_variants,
            iteration=state["strategy_iteration"] + 1,
            feedback_from_previous=feedback
        )

        # Generate strategies
        strategy_result = await self.strategy_agent.run(request)

        # Update state
        strategy_dicts = [s.dict() for s in strategy_result.strategies]
        state = WorkflowStateFactory.with_strategies(state, strategy_dicts)

        # Call callback if configured
        if self.config.on_strategy_complete:
            self.config.on_strategy_complete(state)

        return state

    async def _run_backtest_phase(self, state: WorkflowState) -> WorkflowState:
        """Execute backtest phase."""
        from datetime import timedelta

        results = []
        best_metrics = None
        best_strategy = None

        # Backtest each strategy
        for strategy_dict in state["strategies"]:
            # Create backtest config
            config = BacktestConfig(
                strategy_id=strategy_dict["strategy_id"],
                ticker=state["ticker"],
                start_date=datetime.utcnow() - timedelta(days=365),
                end_date=datetime.utcnow(),
                initial_capital=100000,
                position_size=0.1
            )

            # Run backtest
            backtest_result = await self.backtest_agent.run(
                request=BacktestRequest(
                    strategy_id=strategy_dict["strategy_id"],
                    config=config
                )
            )

            results.append(backtest_result.result.dict())

            # Track best strategy
            if best_metrics is None or backtest_result.result.sharpe_ratio > best_metrics.get("sharpe_ratio", 0):
                best_metrics = {
                    "sharpe_ratio": backtest_result.result.sharpe_ratio,
                    "max_drawdown": backtest_result.result.max_drawdown,
                    "total_return": backtest_result.result.total_return,
                    "win_rate": backtest_result.result.win_rate
                }
                best_strategy = strategy_dict

        # Update state
        state = WorkflowStateFactory.with_backtest(
            state,
            results,
            best_strategy,
            best_metrics
        )

        # Call callback if configured
        if self.config.on_backtest_complete:
            self.config.on_backtest_complete(state)

        return state

    async def _run_quality_gate_phase(self, state: WorkflowState) -> WorkflowState:
        """Execute quality gate phase."""
        # Run quality gate evaluation
        quality_result = await self.quality_gate_agent.run(
            backtest_results=state["backtest_results"],
            quality_criteria=state["quality_criteria"],
            experiment_history=state["experiment_history"]
        )

        # Update state
        state = WorkflowStateFactory.with_quality_gate(
            state,
            quality_result.next_action,
            quality_result.failure_analysis.dict() if quality_result.failure_analysis else None,
            quality_result.trajectory_analysis.dict() if quality_result.trajectory_analysis else None
        )

        # Call callback if configured
        if self.config.on_quality_gate_complete:
            self.config.on_quality_gate_complete(state)

        return state


async def create_workflow(
    llm=None,
    memory_manager=None,
    tool_registry=None,
    **config_kwargs
) -> LangGraphWorkflow:
    """
    Create and configure a LangGraph workflow.

    Args:
        llm: LLM instance
        memory_manager: Memory manager instance
        tool_registry: Tool registry instance
        **config_kwargs: Additional configuration options

    Returns:
        Configured LangGraphWorkflow instance
    """
    config = WorkflowConfig(
        llm=llm,
        memory_manager=memory_manager,
        tool_registry=tool_registry,
        num_strategy_variants=config_kwargs.get("num_strategy_variants", 5),
        enable_walk_forward=config_kwargs.get("enable_walk_forward", False),
        enable_paper_trading=config_kwargs.get("enable_paper_trading", False)
    )

    return LangGraphWorkflow(config)


async def execute_workflow(user_input: Dict[str, Any]) -> Dict[str, Any]:
    """
    Execute a complete workflow with default configuration.

    Args:
        user_input: Dictionary with ticker, research_directive, quality_criteria, etc.

    Returns:
        Final workflow result
    """
    workflow = await create_workflow()
    return await workflow.run(user_input)


# Standalone execution
if __name__ == "__main__":
    import json

    async def main():
        # Example user input
        user_input = {
            "ticker": "AAPL",
            "research_directive": "Find momentum alpha in tech stocks",
            "quality_criteria": {
                "sharpe_ratio": 1.0,
                "max_drawdown": 0.15,
                "win_rate": 0.50
            },
            "timeframe": "1d",
            "max_strategy_iterations": 5,
            "max_research_iterations": 3,
            "max_total_iterations": 15
        }

        # Execute workflow
        result = await execute_workflow(user_input)

        # Print result
        print(json.dumps(result, indent=2, default=str))

    asyncio.run(main())
