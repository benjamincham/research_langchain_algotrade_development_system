"""
ExecutionAgent - Trade execution monitoring.

This module implements the ExecutionAgent class responsible for monitoring
market conditions and executing validated strategies.
"""

from pydantic import BaseModel, Field
from typing import List, Optional, Literal
from datetime import datetime, timedelta
from enum import Enum
import uuid


class OrderType(str, Enum):
    """Order type enumeration."""
    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"
    STOP_LIMIT = "stop_limit"


class OrderSide(str, Enum):
    """Order side enumeration."""
    BUY = "buy"
    SELL = "sell"


class OrderStatus(str, Enum):
    """Order status enumeration."""
    PENDING = "pending"
    SUBMITTED = "submitted"
    PARTIAL = "partial"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"


class TimeInForce(str, Enum):
    """Time in force enumeration."""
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


class ValidationResult(BaseModel):
    """Result of validation."""
    is_valid: bool
    errors: List[str] = []


class ExecutionAgent:
    """Agent responsible for executing trading strategies."""

    def __init__(
        self,
        llm=None,
        memory_manager=None,
        tool_registry=None,
        broker_interface=None
    ):
        self.llm = llm
        self.memory_manager = memory_manager
        self.broker_interface = broker_interface or MockBrokerInterface()

        # Sub-components
        self.order_generator = OrderGenerator()
        self.position_manager = PositionManager()
        self.risk_monitor = RiskMonitor()

        # State
        self.open_orders: dict[str, Order] = {}
        self.positions: dict[str, Position] = {}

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
                    reason=f"Signal validation failed: {validation.errors}"
                ),
                execution_status="rejected",
                estimated_fill_price=None
            )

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
            order.reason = submit_result.reason

        # Step 5: Update positions (if submitted)
        if order.status == OrderStatus.SUBMITTED:
            self.position_manager.update_from_order(
                positions=self.positions,
                order=order
            )

        # Step 6: Store order in memory (if manager available)
        if self.memory_manager:
            await self.memory_manager.store_order(order)

        return ExecutionResponse(
            order_id=order.order_id,
            order=order,
            execution_status=order.status.value,
            estimated_fill_price=submit_result.estimated_price,
            estimated_fill_time=submit_result.estimated_time
        )

    def _validate_signal(self, signal: ExecutionSignal) -> ValidationResult:
        """Validate execution signal."""
        errors = []

        if signal.quantity <= 0:
            errors.append("Quantity must be positive")

        if signal.order_type == OrderType.LIMIT and signal.limit_price is None:
            errors.append("Limit order requires limit_price")

        if signal.order_type == OrderType.STOP and signal.stop_price is None:
            errors.append("Stop order requires stop_price")

        return ValidationResult(is_valid=len(errors) == 0, errors=errors)

    def _get_order_side(self, action: str) -> OrderSide:
        """Convert action to order side."""
        if action in ["buy", "close"]:  # close long position = sell
            return OrderSide.BUY if action == "buy" else OrderSide.SELL
        else:
            return OrderSide.SELL if action == "sell" else OrderSide.BUY


class OrderGenerator:
    """Generates orders from signals."""

    def generate(
        self,
        signal: ExecutionSignal,
        config: ExecutionConfig,
        current_positions: dict[str, Position]
    ) -> Order:
        """Generate order from signal."""
        return Order(
            order_id=f"ord_{uuid.uuid4().hex[:12]}",
            strategy_id=signal.strategy_id,
            ticker=signal.ticker,
            order_type=signal.order_type,
            side=self._action_to_side(signal.action),
            quantity=signal.quantity,
            limit_price=signal.limit_price,
            stop_price=signal.stop_price,
            time_in_force=config.default_time_in_force
        )

    def _action_to_side(self, action: str) -> OrderSide:
        """Convert action to order side."""
        if action == "buy":
            return OrderSide.BUY
        elif action == "sell":
            return OrderSide.SELL
        else:
            return OrderSide.BUY  # Default


class PositionManager:
    """Manages open positions."""

    def update_from_order(
        self,
        positions: dict[str, Position],
        order: Order
    ) -> None:
        """Update positions based on order."""
        key = f"{order.strategy_id}_{order.ticker}"

        if order.side == OrderSide.BUY:
            if key in positions:
                pos = positions[key]
                # Calculate new average entry price
                total_quantity = pos.quantity + order.quantity
                total_cost = (pos.quantity * pos.average_entry_price) + (order.quantity * order.average_fill_price)
                pos.average_entry_price = total_cost / total_quantity
                pos.quantity = total_quantity
            else:
                # Use average_fill_price if available, otherwise use quantity * 100 as placeholder
                fill_price = order.average_fill_price if order.average_fill_price else order.quantity * 100
                positions[key] = Position(
                    ticker=order.ticker,
                    strategy_id=order.strategy_id,
                    position_type="long",
                    quantity=order.quantity,
                    average_entry_price=fill_price,
                    current_price=fill_price,
                    unrealized_pnl=0,
                    unrealized_pnl_pct=0,
                    market_value=order.quantity * fill_price,
                    weight=0,
                    opened_at=datetime.utcnow()
                )

        elif order.side == OrderSide.SELL:
            if key in positions:
                pos = positions[key]
                pos.quantity -= order.quantity
                if pos.quantity <= 0:
                    del positions[key]

    def update_from_fill(
        self,
        positions: dict[str, Position],
        fill: Fill
    ) -> None:
        """Update positions based on fill."""
        key = f"{fill.order_id}_{fill.ticker}"
        # Simplified: would update position P&L based on fill price
        for pos in positions.values():
            if pos.ticker == fill.ticker:
                pos.current_price = fill.price
                pos.unrealized_pnl = (fill.price - pos.average_entry_price) * pos.quantity
                pos.unrealized_pnl_pct = (fill.price - pos.average_entry_price) / pos.average_entry_price
                pos.market_value = pos.quantity * fill.price
                pos.last_updated = datetime.utcnow()


class RiskCheckResult(BaseModel):
    """Result of risk check."""
    passed: bool
    reason: Optional[str] = None


class RiskMonitor:
    """Monitors real-time risk."""

    async def check_limits(
        self,
        signal: ExecutionSignal,
        positions: dict[str, Position],
        config: ExecutionConfig
    ) -> RiskCheckResult:
        """
        Check if signal violates risk limits.

        Returns:
            RiskCheckResult with passed status and reason
        """
        # Check position size limit
        if signal.quantity > 0:
            position_size = signal.quantity  # Simplified
            if position_size > config.max_position_size * 1000000:  # Assume $1M portfolio
                return RiskCheckResult(
                    passed=False,
                    reason=f"Position size {position_size} exceeds max {config.max_position_size}"
                )

        # Check daily order limit (simplified)
        # In production, would track daily order count

        # Check max exposure
        total_exposure = sum(
            pos.market_value for pos in positions.values()
        )
        if total_exposure > config.max_exposure_limit * 1000000:
            return RiskCheckResult(
                passed=False,
                reason=f"Exposure {total_exposure} exceeds max {config.max_exposure_limit}"
            )

        return RiskCheckResult(passed=True)


class BrokerResult(BaseModel):
    """Result from broker submission."""
    success: bool
    estimated_price: Optional[float] = None
    estimated_time: Optional[datetime] = None
    reason: Optional[str] = None


class MockBrokerInterface:
    """Mock broker interface for testing."""

    async def submit_order(self, order: Order) -> BrokerResult:
        """Submit order to broker (mock)."""
        # Simulate order submission
        return BrokerResult(
            success=True,
            estimated_price=order.limit_price or 150.0,
            estimated_time=datetime.utcnow() + timedelta(seconds=1)
        )

    async def get_fill(self, order_id: str) -> Optional[Fill]:
        """Get fill for order (mock)."""
        return None


class ExecutionAgentIntegration:
    """Integration utilities for ExecutionAgent."""

    @staticmethod
    async def generate_report(
        strategy_id: str,
        orders: List[Order],
        positions: List[Position],
        start_time: datetime,
        end_time: datetime
    ) -> ExecutionReport:
        """Generate execution performance report."""
        filled_orders = [o for o in orders if o.status == OrderStatus.FILLED]
        cancelled_orders = [o for o in orders if o.status == OrderStatus.CANCELLED]
        rejected_orders = [o for o in orders if o.status == OrderStatus.REJECTED]

        total_orders = len(orders)
        rejection_rate = len(rejected_orders) / total_orders if total_orders > 0 else 0

        # Calculate P&L
        realized_pnl = sum(
            (o.average_fill_price - 150.0) * o.filled_quantity  # Simplified
            for o in filled_orders
            if o.average_fill_price
        ) if filled_orders else 0

        unrealized_pnl = sum(
            pos.unrealized_pnl for pos in positions
        )

        return ExecutionReport(
            report_id=f"rpt_{uuid.uuid4().hex[:12]}",
            strategy_id=strategy_id,
            total_orders=total_orders,
            filled_orders=len(filled_orders),
            cancelled_orders=len(cancelled_orders),
            rejection_rate=rejection_rate,
            total_fills=sum(o.filled_quantity for o in filled_orders),
            avg_fill_latency_ms=100.0,  # Mock
            avg_slippage_bps=5.0,  # Mock
            avg_commission_bps=10.0,  # Mock
            open_positions=positions,
            closed_positions=[],
            realized_pnl=realized_pnl,
            unrealized_pnl=unrealized_pnl,
            total_pnl=realized_pnl + unrealized_pnl,
            current_exposure=sum(p.market_value for p in positions),
            max_exposure_reached=sum(p.market_value for p in positions),
            risk_limit_breaches=0,
            start_time=start_time,
            end_time=end_time,
            trading_hours=(end_time - start_time).total_seconds() / 3600
        )
