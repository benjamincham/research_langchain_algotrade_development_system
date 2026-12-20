# ADR-005: BacktestAgent Architecture

**Date:** 2026-01-20
**Status:** PROPOSED
**Author:** Chief Architect (Queen Coordinator)

## Context

Following ADR-004 (StrategyAgent Architecture), we need to implement the **BacktestAgent** - a Tier 1 Leader agent responsible for backtesting trading strategies against historical data.

## Decision

Implement BacktestAgent with the following architecture:

### Agent Structure

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         BACKTESTAGENT                                     │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  Inputs:                                                                │
│  ├── TradingStrategy (from StrategyAgent)                               │
│  ├── BacktestConfig (timeframe, data range, initial capital)            │
│  └── MarketData (historical price data)                                 │
│                                                                         │
│  Outputs:                                                               │
│  ├── BacktestResult (performance metrics, equity curve)                 │
│  ├── TradeLog (all executed trades with details)                        │
│  └── EquityCurve (time series of portfolio value)                       │
│                                                                         │
│  Sub-components:                                                         │
│  ├── BacktestEngine (executes backtests)                                │
│  ├── MetricCalculator (calculates performance metrics)                  │
│  ├── TradeAnalyzer (analyzes trade patterns)                            │
│  └── WalkForwardValidator (validates out-of-sample)                     │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

### Core Schemas

```python
from pydantic import BaseModel, Field
from typing import List, Optional, Literal
from datetime import datetime
from decimal import Decimal


class BacktestConfig(BaseModel):
    """Configuration for backtest execution."""
    strategy_id: str
    ticker: str
    timeframe: str = "1d"

    # Data range
    start_date: datetime
    end_date: datetime

    # Initial conditions
    initial_capital: float = Field(default=100000.0, gt=0)
    position_size: float = Field(default=0.1, gt=0, le=1)

    # Execution settings
    slippage: float = Field(default=0.001, ge=0, le=0.1)
    commission: float = Field(default=0.001, ge=0, le=0.1)
    spread: float = Field(default=0.0, ge=0)

    # Validation settings
    walk_forward_enabled: bool = False
    walk_forward_window: Optional[int] = None
    walk_forward_step: Optional[int] = None

    # Metadata
    metadata: Optional[dict] = None


class TradeType(str, Enum):
    LONG = "long"
    SHORT = "short"


class TradeStatus(str, Enum):
    OPEN = "open"
    CLOSED = "closed"


class Trade(BaseModel):
    """Individual trade record."""
    trade_id: str
    ticker: str
    trade_type: TradeType
    status: TradeStatus

    # Entry
    entry_date: datetime
    entry_price: float
    entry_signal: str

    # Exit
    exit_date: Optional[datetime] = None
    exit_price: Optional[float] = None
    exit_reason: Optional[str] = None

    # Quantity and value
    quantity: float
    entry_value: float
    exit_value: Optional[float] = None

    # P&L
    realized_pnl: Optional[float] = None
    realized_pnl_pct: Optional[float] = None

    # Duration
    hold_days: Optional[int] = None

    # Metadata
    metadata: Optional[dict] = None


class EquityDataPoint(BaseModel):
    """Equity curve data point."""
    timestamp: datetime
    equity: float
    cash: float
    positions_value: float


class BacktestResult(BaseModel):
    """Complete backtest result."""
    backtest_id: str
    strategy_id: str
    ticker: str
    timeframe: str

    # Configuration
    config: BacktestConfig

    # Dates
    start_date: datetime
    end_date: datetime
    total_trading_days: int

    # Performance metrics
    total_return: float
    annual_return: float
    annual_volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    max_drawdown_duration: int  # days

    # Trade statistics
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate: float
    avg_win: float
    avg_loss: float
    profit_factor: float
    expectancy: float

    # Trade log
    trades: List[Trade]

    # Equity curve
    equity_curve: List[EquityDataPoint]

    # Walk-forward results (if enabled)
    walk_forward_results: Optional[List["WalkForwardResult"]] = None

    # Metadata
    executed_at: datetime = Field(default_factory=datetime.utcnow)
    execution_time_seconds: float
    metadata: Optional[dict] = None


class WalkForwardResult(BaseModel):
    """Result from walk-forward validation."""
    window_start: datetime
    window_end: datetime
    in_sample_result: BacktestResult
    out_of_sample_result: BacktestResult
    performance_degradation: float
    is_robust: bool


class BacktestRequest(BaseModel):
    """Request for backtest execution."""
    strategy_id: str
    config: BacktestConfig
    include_walk_forward: bool = False


class BacktestResponse(BaseModel):
    """Response from backtest execution."""
    backtest_id: str
    result: BacktestResult
    walk_forward_results: Optional[List[WalkForwardResult]] = None
```

### Agent Class Structure

```python
from src.core.base_agent import BaseAgent
from src.tools.tool_registry import ToolRegistry


class BacktestAgent(BaseAgent):
    """Agent responsible for backtesting trading strategies."""

    def __init__(
        self,
        llm,
        memory_manager,
        tool_registry: ToolRegistry,
        backtrader_engine=None  # Optional custom engine
    ):
        super().__init__(llm=llm, tool_registry=tool_registry)
        self.memory_manager = memory_manager

        # Sub-components
        self.backtest_engine = backtest_engine or BacktestEngine()
        self.metric_calculator = MetricCalculator()
        self.trade_analyzer = TradeAnalyzer()
        self.walk_forward_validator = WalkForwardValidator()

    async def run(
        self,
        request: BacktestRequest
    ) -> BacktestResponse:
        """
        Execute backtest for a trading strategy.

        Args:
            request: Backtest request with strategy ID and config

        Returns:
            BacktestResponse with results and metrics
        """
        import time
        start_time = time.time()

        # Step 1: Retrieve strategy
        strategy = await self.memory_manager.retrieve_strategy(
            request.strategy_id
        )

        # Step 2: Get market data
        market_data = await self._get_market_data(
            ticker=request.config.ticker,
            start_date=request.config.start_date,
            end_date=request.config.end_date
        )

        # Step 3: Execute backtest
        backtest_result = await self.backtest_engine.execute(
            strategy=strategy,
            config=request.config,
            market_data=market_data
        )

        # Step 4: Calculate additional metrics
        backtest_result = self.metric_calculator.calculate_all(
            result=backtest_result
        )

        # Step 5: Analyze trade patterns
        trade_analysis = self.trade_analyzer.analyze(
            trades=backtest_result.trades
        )

        # Step 6: Walk-forward validation (if enabled)
        walk_forward_results = None
        if request.include_walk_forward and request.config.walk_forward_enabled:
            walk_forward_results = await self.walk_forward_validator.validate(
                strategy=strategy,
                config=request.config,
                market_data=market_data
            )

        # Step 7: Calculate execution time
        execution_time = time.time() - start_time
        backtest_result.execution_time_seconds = execution_time

        # Step 8: Store results
        await self.memory_manager.store_backtest_result(backtest_result)

        return BacktestResponse(
            backtest_id=backtest_result.backtest_id,
            result=backtest_result,
            walk_forward_results=walk_forward_results
        )

    async def _get_market_data(
        self,
        ticker: str,
        start_date: datetime,
        end_date: datetime
    ) -> MarketData:
        """Retrieve market data for backtesting."""
        # Use FinancialDataTool from tool registry
        return await self.tool_registry.get_tool("financial_data").get_historical(
            ticker=ticker,
            start_date=start_date,
            end_date=end_date
        )
```

### Integration Points

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         INTEGRATION POINTS                               │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  Upstream (Inputs):                                                     │
│  ├── StrategyAgent.strategy_id → BacktestAgent                          │
│  └── FinancialDataTool → Market data                                    │
│                                                                         │
│  Downstream (Outputs):                                                  │
│  ├── BacktestAgent.backtest_id → QualityGateAgent                       │
│  └── BacktestAgent.results → Memory (storage)                           │
│                                                                         │
│  Side Effects:                                                          │
│  └── Stores backtest results in memory for later retrieval              │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

## Consequences

### Positive
- Clear separation of concerns (engine, metrics, validation)
- Supports walk-forward validation for robustness
- Compatible with existing tool registry (FinancialDataTool)
- Stores all results for audit trail

### Negative
- Complex walk-forward validation logic
- Requires careful handling of large datasets

## Implementation Plan

| Step | Task | TDD Test File |
|------|------|---------------|
| 1 | Create schemas | test_backtest_schemas.py |
| 2 | Implement BacktestEngine | test_backtest_engine.py |
| 3 | Implement MetricCalculator | test_metric_calculator.py |
| 4 | Implement WalkForwardValidator | test_walk_forward.py |
| 5 | Implement BacktestAgent class | test_backtest_agent.py |
| 6 | Integration tests | test_backtest_agent_integration.py |

## References

- ADR-004: StrategyAgent Architecture
- Quality Gate Design: docs/design/QUALITY_GATES.md
- LangGraph Workflow: docs/design/LANGGRAPH_WORKFLOW_GUIDE.md
