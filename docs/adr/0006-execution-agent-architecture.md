# ADR-006: ExecutionAgent Architecture

**Date:** 2026-01-20
**Status:** PROPOSED
**Author:** Chief Architect (Queen Coordinator)

## Context

Following ADR-004 (StrategyAgent) and ADR-005 (BacktestAgent), we need to implement the **ExecutionAgent** - a Tier 1 Leader agent responsible for monitoring market conditions and executing validated strategies.

## Decision

Implement ExecutionAgent with the following architecture:

### Agent Structure

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         EXECUTIONAGENT                                    │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  Inputs:                                                                │
│  ├── TradingStrategy (validated, ready for deployment)                  │
│  ├── ExecutionConfig (broker, order types, limits)                      │
│  └── MarketData (real-time price feeds)                                 │
│                                                                         │
│  Outputs:                                                               │
│  ├── Order (submitted to broker)                                        │
│  ├── Trade (filled order)                                               │
│  └── ExecutionReport (status, fills, performance)                       │
│                                                                         │
│  Sub-components:                                                         │
│  ├── OrderGenerator (creates orders from signals)                       │
│  ├── BrokerInterface (communicates with broker)                         │
│  ├── PositionManager (tracks open positions)                            │
│  └── RiskMonitor (monitors real-time risk)                              │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

### Core Schemas

```python
from pydantic import BaseModel, Field
from typing import List, Optional, Literal
from datetime import datetime
from enum import Enum


class OrderType(str, Enum):
    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"
    STOP_LIMIT = "stop_limit"


class OrderSide(str, Enum):
    BUY = "buy"
    SELL = "sell"


class OrderStatus(str, Enum):
    PENDING = "pending"
    SUBMITTED = "submitted"
    PARTIAL = "partial"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"


class TimeInForce(str, Enum):
    DAY = "day"
    GTC = "gtc"
    IOC = "ioc"
    FOK = "fok"


class Order(BaseModel):
    """Order specification."""
    order_id: str
    strategy_id: str
    ticker: str
    order_type: OrderType
    side: OrderSide

    # Quantity and price
    quantity: float
    limit_price: Optional[float] = None
    stop_price: Optional[float] = None

    # Time in force
    time_in_force: TimeInForce = TimeInForce.DAY

    # Status
    status: OrderStatus = OrderStatus.PENDING

    # Execution
    filled_quantity: float = 0.0
    average_fill_price: Optional[float] = None

    # Timestamps
    created_at: datetime = Field(default_factory=datetime.utcnow)
    submitted_at: Optional[datetime] = None
    filled_at: Optional[datetime] = None
    cancelled_at: Optional[datetime] = None

    # Metadata
    reason: Optional[str] = None
    metadata: Optional[dict] = None


class Fill(BaseModel):
    """Individual trade fill."""
    fill_id: str
    order_id: str
    ticker: str
    side: OrderSide
    quantity: float
    price: float
    commission: float = 0.0
    timestamp: datetime


class Position(BaseModel):
    """Current position tracking."""
    ticker: str
    strategy_id: str
    position_type: Literal["long", "short"]
    quantity: float
    average_entry_price: float
    current_price: float

    # P&L
    unrealized_pnl: float
    unrealized_pnl_pct: float

    # Risk metrics
    market_value: float
    weight: float  # Percentage of portfolio

    # Timestamps
    opened_at: datetime
    last_updated: datetime = Field(default_factory=datetime.utcnow)


class ExecutionReport(BaseModel):
    """Execution performance report."""
    report_id: str
    strategy_id: str

    # Summary
    total_orders: int
    filled_orders: int
    cancelled_orders: int
    rejection_rate: float

    # Fill statistics
    total_fills: int
    avg_fill_latency_ms: float
    avg_slippage_bps: float
    avg_commission_bps: float

    # Position summary
    open_positions: List[Position]
    closed_positions: List[Position]

    # P&L summary
    realized_pnl: float
    unrealized_pnl: float
    total_pnl: float

    # Risk metrics
    current_exposure: float
    max_exposure_reached: float
    risk_limit_breaches: int

    # Time range
    start_time: datetime
    end_time: datetime
    trading_hours: float

    # Metadata
    executed_at: datetime = Field(default_factory=datetime.utcnow)
    metadata: Optional[dict] = None


class ExecutionConfig(BaseModel):
    """Configuration for execution."""
    strategy_id: str
    broker: str

    # Order defaults
    default_order_type: OrderType = OrderType.MARKET
    default_time_in_force: TimeInForce = TimeInForce.DAY

    # Position limits
    max_position_size: float = Field(default=0.2, ge=0, le=1)
    max_daily_orders: int = 100
    max_order_quantity: Optional[float] = None

    # Risk limits
    max_drawdown_limit: float = Field(default=0.1, ge=0, le=1)
    max_exposure_limit: float = Field(default=0.5, ge=0, le=1)
    max_leverage: float = Field(default=1.0, ge=0)

    # Execution settings
    enable_smart_order_routing: bool = True
    min_fill_rate: float = Field(default=0.95, ge=0, le=1)

    # Paper trading
    paper_trading: bool = False

    # Metadata
    metadata: Optional[dict] = None


class ExecutionSignal(BaseModel):
    """Signal to execute from strategy."""
    signal_id: str
    strategy_id: str
    ticker: str
    signal_type: Literal["entry", "exit", "adjust"]

    # Action
    action: Literal["buy", "sell", "close", "adjust"]
    quantity: float
    order_type: OrderType = OrderType.MARKET

    # Price constraints
    limit_price: Optional[float] = None
    stop_price: Optional[float] = None

    # Risk parameters
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None

    # Metadata
    confidence: float = Field(default=1.0, ge=0, le=1)
    metadata: Optional[dict] = None


class ExecutionRequest(BaseModel):
    """Request for order execution."""
    strategy_id: str
    signal: ExecutionSignal
    config: ExecutionConfig


class ExecutionResponse(BaseModel):
    """Response from execution."""
    order_id: str
    order: Order
    execution_status: str
    estimated_fill_price: Optional[float] = None
    estimated_fill_time: Optional[datetime] = None
```

### Agent Class Structure

```python
from src.core.base_agent import BaseAgent
from src.tools.tool_registry import ToolRegistry


class ExecutionAgent(BaseAgent):
    """Agent responsible for executing trading strategies."""

    def __init__(
        self,
        llm,
        memory_manager,
        tool_registry: ToolRegistry,
        broker_interface=None
    ):
        super().__init__(llm=llm, tool_registry=tool_registry)
        self.memory_manager = memory_manager
        self.broker_interface = broker_interface or MockBrokerInterface()

        # Sub-components
        self.order_generator = OrderGenerator()
        self.position_manager = PositionManager()
        self.risk_monitor = RiskMonitor()

        # State
        self.open_orders: dict[str, Order] = {}
        self.positions: dict[str, Position] = {}
        self.execution_history: List[ExecutionReport] = []

    async def run(
        self,
        request: ExecutionRequest
    ) -> ExecutionResponse:
        """
        Execute a trading signal.

        Args:
            request: Execution request with signal and config

        Returns:
            ExecutionResponse with order details
        """
        # Step 1: Validate signal
        validation = self._validate_signal(request.signal)
        if not validation.is_valid:
            raise ValueError(f"Signal validation failed: {validation.errors}")

        # Step 2: Check risk limits
        risk_check = await self.risk_monitor.check_limits(
            signal=request.signal,
            positions=self.positions,
            config=request.config
        )

        if not risk_check.passed:
            return ExecutionResponse(
                order_id="",
                order=Order(
                    order_id="",
                    strategy_id=request.strategy_id,
                    ticker=request.signal.ticker,
                    order_type=request.signal.order_type,
                    side=self._get_order_side(request.signal.action),
                    quantity=request.signal.quantity,
                    status=OrderStatus.REJECTED,
                    reason=f"Risk limit breach: {risk_check.reason}"
                ),
                execution_status="rejected",
                estimated_fill_price=None
            )

        # Step 3: Generate order
        order = self.order_generator.generate(
            signal=request.signal,
            config=request.config,
            current_positions=self.positions
        )

        # Step 4: Submit order to broker
        submit_result = await self.broker_interface.submit_order(order)

        if submit_result.success:
            order.status = OrderStatus.SUBMITTED
            order.submitted_at = datetime.utcnow()
            self.open_orders[order.order_id] = order

        else:
            order.status = OrderStatus.REJECTED
            order.rejected_at = datetime.utcnow()
            order.reason = submit_result.reason

        # Step 5: Update positions
        if order.status == OrderStatus.SUBMITTED:
            self.position_manager.update_from_order(
                positions=self.positions,
                order=order
            )

        # Step 6: Store order in memory
        await self.memory_manager.store_order(order)

        return ExecutionResponse(
            order_id=order.order_id,
            order=order,
            execution_status=order.status.value,
            estimated_fill_price=submit_result.estimated_price,
            estimated_fill_time=submit_result.estimated_time
        )

    async def process_fill(self, fill: Fill) -> None:
        """Process a fill from the broker."""
        # Update order
        if fill.order_id in self.open_orders:
            order = self.open_orders[fill.order_id]
            order.filled_quantity += fill.quantity
            order.fills.append(fill)

            if order.filled_quantity >= order.quantity:
                order.status = OrderStatus.FILLED
                order.filled_at = fill.timestamp

            # Remove from open orders if filled
            if order.status == OrderStatus.FILLED:
                del self.open_orders[fill.order_id]

        # Update position
        self.position_manager.update_from_fill(
            positions=self.positions,
            fill=fill
        )

        # Store fill in memory
        await self.memory_manager.store_fill(fill)

    async def generate_report(
        self,
        strategy_id: str,
        start_time: datetime,
        end_time: datetime
    ) -> ExecutionReport:
        """Generate execution performance report."""
        # Collect all orders and fills for the period
        orders = await self.memory_manager.get_orders(
            strategy_id=strategy_id,
            start_time=start_time,
            end_time=end_time
        )

        fills = await self.memory_manager.get_fills(
            strategy_id=strategy_id,
            start_time=start_time,
            end_time=end_time
        )

        # Calculate metrics
        report = ExecutionReport(
            report_id=f"rpt_{uuid.uuid4().hex[:12]}",
            strategy_id=strategy_id,
            total_orders=len(orders),
            filled_orders=len([o for o in orders if o.status == OrderStatus.FILLED]),
            # ... more fields
        )

        return report
```

### Integration Points

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         INTEGRATION POINTS                               │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  Upstream (Inputs):                                                     │
│  ├── StrategyAgent.strategy_id → ExecutionAgent                         │
│  └── QualityGateAgent.passed → ExecutionAgent                           │
│                                                                         │
│  Downstream (Outputs):                                                  │
│  ├── ExecutionAgent.order → Broker API                                  │
│  └── ExecutionAgent.report → Memory (storage)                           │
│                                                                         │
│  Side Effects:                                                          │
│  ├── Submits orders to broker for execution                             │
│  └── Stores all orders/fills in memory for audit trail                  │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

## Consequences

### Positive
- Clear separation of concerns (order generation, broker interface, risk)
- Supports paper trading for testing
- Comprehensive audit trail through memory storage
- Real-time risk monitoring

### Negative
- Complex broker integration
- Requires careful handling of real-time data

## Implementation Plan

| Step | Task | TDD Test File |
|------|------|---------------|
| 1 | Create schemas | test_execution_schemas.py |
| 2 | Implement OrderGenerator | test_order_generator.py |
| 3 | Implement PositionManager | test_position_manager.py |
| 4 | Implement RiskMonitor | test_risk_monitor.py |
| 5 | Implement ExecutionAgent class | test_execution_agent.py |
| 6 | Integration tests | test_execution_agent_integration.py |

## References

- ADR-004: StrategyAgent Architecture
- ADR-005: BacktestAgent Architecture
- Quality Gate Design: docs/design/QUALITY_GATES.md
