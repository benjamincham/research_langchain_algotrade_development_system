# ADR-007: LangGraph Workflow Architecture

**Date:** 2026-01-20
**Status:** PROPOSED
**Author:** Chief Architect (Queen Coordinator)

## Context

Following ADRs 004-006 (StrategyAgent, BacktestAgent, ExecutionAgent), we need to implement the **LangGraph Workflow** - the main orchestration workflow that ties all agents together.

## Decision

Implement LangGraph Workflow with the following architecture:

### Workflow Structure

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    LANGGRAPH WORKFLOW STATE                              │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  TypedDict State:                                                       │
│  ├── ticker: str                                                        │
│  ├── research_directive: str                                            │
│  ├── quality_criteria: dict                                             │
│  ├── timeframe: str                                                     │
│  ├── max_strategy_iterations: int                                       │
│  ├── max_research_iterations: int                                       │
│  ├── max_total_iterations: int                                          │
│                                                                         │
│  // Research Phase                                                      │
│  ├── research_findings: ResearchFindings                                │
│  ├── research_iteration: int                                            │
│  ├── research_history: List[dict]                                       │
│                                                                         │
│  // Strategy Phase                                                      │
│  ├── strategies: List[TradingStrategy]                                  │
│  ├── strategy_iteration: int                                            │
│  ├── strategy_history: List[dict]                                       │
│                                                                         │
│  // Backtest Phase                                                      │
│  ├── backtest_results: List[BacktestResult]                             │
│  ├── best_strategy: Optional[TradingStrategy]                           │
│  ├── best_metrics: Optional[dict]                                       │
│                                                                         │
│  // Quality Gate Phase                                                  │
│  ├── next_action: Literal["success", "tune", "fix", "refine",           │
│  │                   "research", "abandon"]                             │
│  ├── failure_analysis: Optional[FailureAnalysis]                        │
│  ├── trajectory_analysis: Optional[TrajectoryAnalysis]                  │
│  ├── experiment_history: List[dict]                                     │
│                                                                         │
│  // Final State                                                         │
│  ├── final_status: Literal["success", "abandoned", "failed"]            │
│  ├── total_iterations: int                                              │
│  └── output: dict                                                       │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

### Workflow Graph

```
START
  │
  ▼
┌─────────────────────┐
│   research_swarm    │  ← Node: ResearchAgent with 15 subagents
└─────────────────────┘
  │
  ▼
┌─────────────────────┐
│   strategy_dev      │  ← Node: StrategyAgent
└─────────────────────┘
  │
  ▼
┌─────────────────────┐
│  parallel_backtest  │  ← Node: Async function with queue-and-worker
└─────────────────────┘
  │
  ▼
┌─────────────────────┐
│    quality_gate     │  ← Node: QualityGateAgent
└─────────────────────┘
  │
  ▼
┌─────────────────────────────────────┐
│      Conditional Routing            │
│   route_after_quality_gate()         │
├─────────────────────────────────────┤
│  "success" → END                     │
│  "tune" → strategy_dev               │
│  "fix" → strategy_dev                │
│  "refine" → strategy_dev             │
│  "research" → research_swarm         │
│  "abandon" → END                     │
└─────────────────────────────────────┘
```

### Core Schemas

```python
from typing import TypedDict, List, Optional, Literal, Dict, Any
from datetime import datetime
from pydantic import BaseModel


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
    research_findings: Optional["ResearchFindings"]
    research_iteration: int
    research_history: List[Dict]

    # Strategy phase
    strategies: Optional[List["TradingStrategy"]]
    strategy_iteration: int
    strategy_history: List[Dict]

    # Backtest phase
    backtest_results: Optional[List["BacktestResult"]]
    best_strategy: Optional["TradingStrategy"]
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


class WorkflowConfig(BaseModel):
    """Configuration for workflow execution."""
    llm: Any
    memory_manager: Any
    tool_registry: Any

    # Optional callbacks
    on_research_complete: Optional[callable] = None
    on_strategy_complete: Optional[callable] = None
    on_backtest_complete: Optional[callable] = None
    on_quality_gate_complete: Optional[callable] = None

    # Configuration
    num_strategy_variants: int = 5
    enable_walk_forward: bool = False
    enable_paper_trading: bool = False
```

### Node Implementations

```python
from langgraph.graph import StateGraph, END
from langchain_core.messages import BaseMessage


async def research_swarm_node(state: WorkflowState) -> WorkflowState:
    """Research phase node."""
    from src.agents.research_agent import ResearchAgent

    agent = ResearchAgent(
        llm=config.llm,
        memory_manager=config.memory_manager,
        tool_registry=config.tool_registry
    )

    result = await agent.run(
        ticker=state["ticker"],
        directive=state["research_directive"]
    )

    return {
        "research_findings": result.findings,
        "research_iteration": state["research_iteration"] + 1,
        "research_history": state["research_history"] + [{
            "iteration": state["research_iteration"] + 1,
            "findings": result.findings.dict()
        }]
    }


async def strategy_dev_node(state: WorkflowState) -> WorkflowState:
    """Strategy development node."""
    from src.agents.strategy_agent import StrategyAgent

    agent = StrategyAgent(
        llm=config.llm,
        memory_manager=config.memory_manager,
        tool_registry=config.tool_registry
    )

    result = await agent.run(
        request=StrategyGenerationRequest(
            research_findings_id=state["research_findings"].findings_id,
            quality_criteria=state["quality_criteria"],
            num_variants=config.num_strategy_variants,
            iteration=state["strategy_iteration"] + 1,
            feedback_from_previous=state.get("failure_analysis")
        )
    )

    return {
        "strategies": result.strategies,
        "strategy_iteration": state["strategy_iteration"] + 1,
        "strategy_history": state["strategy_history"] + [{
            "iteration": state["strategy_iteration"] + 1,
            "strategies": [s.dict() for s in result.strategies]
        }]
    }


async def parallel_backtest_node(state: WorkflowState) -> WorkflowState:
    """Parallel backtest node using queue-and-worker pattern."""
    from src.workflows.task_queue import TaskQueue
    from src.workflows.worker_pool import WorkerPool
    from src.agents.backtest_agent import BacktestAgent
    import asyncio

    agent = BacktestAgent(
        llm=config.llm,
        memory_manager=config.memory_manager,
        tool_registry=config.tool_registry
    )

    # Create task queue
    task_queue = TaskQueue()

    # Enqueue all backtest tasks
    for strategy in state["strategies"]:
        task = BacktestTask(
            strategy_id=strategy.strategy_id,
            ticker=state["ticker"],
            start_date=datetime.utcnow() - timedelta(days=365),
            end_date=datetime.utcnow()
        )
        task_queue.enqueue(task)

    # Create worker pool
    worker_pool = WorkerPool(
        max_workers=state["max_parallel_workers"],
        task_queue=task_queue,
        agent=agent
    )

    # Execute all tasks
    results = await worker_pool.execute_all()

    # Find best strategy
    best_result = max(results, key=lambda r: r.sharpe_ratio)

    return {
        "backtest_results": results,
        "best_strategy": best_result.strategy,
        "best_metrics": {
            "sharpe_ratio": best_result.sharpe_ratio,
            "max_drawdown": best_result.max_drawdown,
            "total_return": best_result.total_return,
            "win_rate": best_result.win_rate
        }
    }


async def quality_gate_node(state: WorkflowState) -> WorkflowState:
    """Quality gate evaluation node."""
    from src.agents.quality_gate import QualityGateAgent

    agent = QualityGateAgent(
        llm=config.llm,
        memory_manager=config.memory_manager,
        tool_registry=config.tool_registry
    )

    result = await agent.run(
        backtest_results=state["backtest_results"],
        quality_criteria=state["quality_criteria"],
        experiment_history=state["experiment_history"]
    )

    return {
        "next_action": result.next_action,
        "failure_analysis": result.failure_analysis.dict() if result.failure_analysis else None,
        "trajectory_analysis": result.trajectory_analysis.dict() if result.trajectory_analysis else None,
        "experiment_history": state["experiment_history"] + [{
            "iteration": state["total_iterations"] + 1,
            "action": result.next_action,
            "metrics": state.get("best_metrics"),
            "feedback": result.feedback.dict() if result.feedback else None
        }],
        "total_iterations": state["total_iterations"] + 1
    }


def route_after_quality_gate(state: WorkflowState) -> str:
    """Route to next node based on quality gate result."""
    action = state["next_action"]

    # Check iteration limits
    if state["total_iterations"] >= state["max_total_iterations"]:
        return "abandon"

    if action == "success":
        return "success"

    if action in ["tune", "fix", "refine"]:
        if state["strategy_iteration"] < state["max_strategy_iterations"]:
            return "refine_strategy"
        else:
            return "abandon"

    if action == "research":
        if state["research_iteration"] < state["max_research_iterations"]:
            return "refine_research"
        else:
            return "abandon"

    return "abandon"
```

### Workflow Factory

```python
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver


def create_workflow(config: WorkflowConfig) -> StateGraph:
    """Create the LangGraph workflow."""

    # Create graph
    workflow = StateGraph(WorkflowState)

    # Add nodes
    workflow.add_node("research_swarm", research_swarm_node)
    workflow.add_node("strategy_dev", strategy_dev_node)
    workflow.add_node("parallel_backtest", parallel_backtest_node)
    workflow.add_node("quality_gate", quality_gate_node)

    # Add edges
    workflow.set_entry_point("research_swarm")
    workflow.add_edge("research_swarm", "strategy_dev")
    workflow.add_edge("strategy_dev", "parallel_backtest")
    workflow.add_edge("parallel_backtest", "quality_gate")

    # Add conditional routing
    workflow.add_conditional_edges(
        "quality_gate",
        route_after_quality_gate,
        {
            "refine_strategy": "strategy_dev",
            "refine_research": "research_swarm",
            "success": END,
            "abandon": END
        }
    )

    return workflow


async def execute_workflow(
    config: WorkflowConfig,
    user_input: dict
) -> dict:
    """Execute the workflow with user input."""

    # Initialize state
    initial_state = WorkflowState(
        ticker=user_input["ticker"],
        research_directive=user_input["research_directive"],
        quality_criteria=user_input.get("quality_criteria", {}),
        timeframe=user_input.get("timeframe", "1d"),
        max_strategy_iterations=user_input.get("max_strategy_iterations", 5),
        max_research_iterations=user_input.get("max_research_iterations", 3),
        max_total_iterations=user_input.get("max_total_iterations", 15),
        max_parallel_workers=user_input.get("max_parallel_workers", 5),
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

    # Create workflow
    workflow = create_workflow(config)

    # Compile with checkpointer
    memory = MemorySaver()
    app = workflow.compile(checkpointer=memory)

    # Execute
    result = await app.ainvoke(initial_state)

    return result
```

## Consequences

### Positive
- Centralized orchestration using LangGraph's built-in features
- Clear state management with TypedDict
- Three-tier feedback loops for intelligent routing
- Parallel execution for backtests

### Negative
- Complex state management
- Requires careful error handling

## Implementation Plan

| Step | Task | TDD Test File |
|------|------|---------------|
| 1 | Define WorkflowState schema | test_workflow_state.py |
| 2 | Implement task queue | test_task_queue.py |
| 3 | Implement worker pool | test_worker_pool.py |
| 4 | Implement all nodes | test_workflow_nodes.py |
| 5 | Create workflow factory | test_workflow_factory.py |
| 6 | Integration tests | test_workflow_integration.py |

## References

- ADR-004: StrategyAgent Architecture
- ADR-005: BacktestAgent Architecture
- ADR-006: ExecutionAgent Architecture
- LangGraph Workflow Guide: docs/design/LANGGRAPH_WORKFLOW_GUIDE.md
