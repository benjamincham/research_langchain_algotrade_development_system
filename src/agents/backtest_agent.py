"""
BacktestAgent - Backtesting framework integration.

This module implements the BacktestAgent class responsible for backtesting
trading strategies against historical data.
"""

from pydantic import BaseModel, Field
from typing import List, Optional, Literal
from datetime import datetime, timedelta
from enum import Enum
import uuid
import math


class TradeType(str, Enum):
    """Trade type enumeration."""
    LONG = "long"
    SHORT = "short"


class TradeStatus(str, Enum):
    """Trade status enumeration."""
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


class BacktestAgent:
    """Agent responsible for backtesting trading strategies."""

    def __init__(
        self,
        llm=None,
        memory_manager=None,
        tool_registry=None,
        backtest_engine=None
    ):
        self.llm = llm
        self.memory_manager = memory_manager
        self.tool_registry = tool_registry
        # Defer BacktestEngine import to avoid forward reference issues
        from src.agents.backtest_agent import BacktestEngine
        self.backtest_engine = backtest_engine or BacktestEngine()

        # Sub-components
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

        # Step 1: Retrieve strategy (mock for now)
        strategy = await self._get_strategy(request.strategy_id)

        # Step 2: Get market data (mock for now)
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
            backtest_result.walk_forward_results = walk_forward_results

        # Step 7: Calculate execution time
        execution_time = time.time() - start_time
        backtest_result.execution_time_seconds = execution_time

        # Step 8: Store results (if manager available)
        if self.memory_manager:
            await self.memory_manager.store_backtest_result(backtest_result)

        return BacktestResponse(
            backtest_id=backtest_result.backtest_id,
            result=backtest_result,
            walk_forward_results=walk_forward_results
        )

    async def _get_strategy(self, strategy_id: str) -> dict:
        """Retrieve strategy (mock implementation)."""
        return {
            "strategy_id": strategy_id,
            "name": "Momentum Trend Following",
            "entry_rules": [{"indicator": "RSI", "condition": ">", "value": 50}],
            "exit_rules": {"stop_loss": 0.05, "take_profit": 0.15}
        }

    async def _get_market_data(
        self,
        ticker: str,
        start_date: datetime,
        end_date: datetime
    ) -> dict:
        """Retrieve market data for backtesting (mock implementation)."""
        # Generate mock price data
        data_points = []
        current_date = start_date
        price = 150.0

        while current_date <= end_date:
            # Add some random variation
            change = (hash(str(current_date)) % 100 - 50) / 1000
            price = price * (1 + change)
            price = max(price, 10.0)  # Ensure price doesn't go negative

            data_points.append({
                "date": current_date,
                "open": price,
                "high": price * 1.02,
                "low": price * 0.98,
                "close": price,
                "volume": 1000000
            })
            current_date += timedelta(days=1)

        return {
            "ticker": ticker,
            "data": data_points
        }


class BacktestEngine:
    """Executes backtests for trading strategies."""

    async def execute(
        self,
        strategy: dict,
        config: BacktestConfig,
        market_data: dict
    ) -> BacktestResult:
        """
        Execute a backtest.

        Args:
            strategy: Trading strategy to test
            config: Backtest configuration
            market_data: Historical price data

        Returns:
            BacktestResult with performance metrics
        """
        # Simulate backtest execution
        trades = []
        equity_curve = []
        capital = config.initial_capital
        position = None

        # Parse entry/exit rules
        entry_rules = strategy.get("entry_rules", [])
        exit_rules = strategy.get("exit_rules", {})
        stop_loss = exit_rules.get("stop_loss", 0.05)
        take_profit = exit_rules.get("take_profit", 0.15)

        for data_point in market_data["data"]:
            date = data_point["date"]
            close = data_point["close"]

            # Update equity curve
            positions_value = position["quantity"] * close if position else 0
            equity = capital + positions_value
            equity_curve.append(EquityDataPoint(
                timestamp=date,
                equity=equity,
                cash=capital,
                positions_value=positions_value
            ))

            # Check entry conditions (simplified)
            if position is None:
                # Simple RSI-like entry signal
                if len(equity_curve) > 10:
                    # Simulate entry signal
                    if self._check_entry_conditions(entry_rules, market_data["data"], len(equity_curve) - 1):
                        position_size = capital * config.position_size
                        quantity = position_size / close

                        position = {
                            "type": "long",
                            "quantity": quantity,
                            "entry_price": close,
                            "entry_date": date
                        }

            # Check exit conditions
            if position:
                # Check stop loss
                if close <= position["entry_price"] * (1 - stop_loss):
                    # Stop loss hit
                    self._close_position(
                        position, close, date, "Stop loss",
                        config, capital, trades
                    )
                    capital = capital + (position["quantity"] * close)
                    position = None

                # Check take profit
                elif close >= position["entry_price"] * (1 + take_profit):
                    # Take profit hit
                    self._close_position(
                        position, close, date, "Take profit",
                        config, capital, trades
                    )
                    capital = capital + (position["quantity"] * close)
                    position = None

        # Close any remaining position at end
        if position:
            final_price = market_data["data"][-1]["close"]
            self._close_position(
                position, final_price, market_data["data"][-1]["date"],
                "End of backtest", config, capital, trades
            )
            capital = capital + (position["quantity"] * final_price)

        # Create result
        result = BacktestResult(
            backtest_id=f"bt_{uuid.uuid4().hex[:12]}",
            strategy_id=config.strategy_id,
            ticker=config.ticker,
            timeframe=config.timeframe,
            config=config,
            start_date=config.start_date,
            end_date=config.end_date,
            total_trading_days=len(market_data["data"]),
            total_return=0.0,  # Will be calculated
            annual_return=0.0,
            annual_volatility=0.0,
            sharpe_ratio=0.0,
            sortino_ratio=0.0,
            max_drawdown=0.0,
            max_drawdown_duration=0,
            total_trades=len(trades),
            winning_trades=0,
            losing_trades=0,
            win_rate=0.0,
            avg_win=0.0,
            avg_loss=0.0,
            profit_factor=0.0,
            expectancy=0.0,
            trades=trades,
            equity_curve=equity_curve,
            execution_time_seconds=0.0  # Will be set by agent
        )

        return result

    def _check_entry_conditions(
        self,
        rules: List[dict],
        data: List[dict],
        index: int
    ) -> bool:
        """Check if entry conditions are met."""
        # Simplified: always return True for demo
        return True

    def _close_position(
        self,
        position: dict,
        exit_price: float,
        exit_date: datetime,
        exit_reason: str,
        config: BacktestConfig,
        capital: float,
        trades: List[Trade]
    ) -> None:
        """Record a closed position as a trade."""
        trade = Trade(
            trade_id=f"trade_{uuid.uuid4().hex[:8]}",
            ticker=config.ticker,
            trade_type=TradeType.LONG,
            status=TradeStatus.CLOSED,
            entry_date=position["entry_date"],
            entry_price=position["entry_price"],
            entry_signal="RSI signal",
            exit_date=exit_date,
            exit_price=exit_price,
            exit_reason=exit_reason,
            quantity=position["quantity"],
            entry_value=position["quantity"] * position["entry_price"],
            exit_value=position["quantity"] * exit_price,
            hold_days=(exit_date - position["entry_date"]).days
        )

        # Calculate P&L
        pnl = (exit_price - position["entry_price"]) * position["quantity"]
        pnl_pct = (exit_price - position["entry_price"]) / position["entry_price"]

        trade.realized_pnl = pnl
        trade.realized_pnl_pct = pnl_pct
        trades.append(trade)


class MetricCalculator:
    """Calculates performance metrics for backtest results."""

    def calculate_all(self, result: BacktestResult) -> BacktestResult:
        """Calculate all performance metrics."""
        # Calculate total return
        if len(result.equity_curve) >= 2:
            initial_equity = result.equity_curve[0].equity
            final_equity = result.equity_curve[-1].equity
            result.total_return = (final_equity - initial_equity) / initial_equity

        # Calculate annual return (assuming 252 trading days)
        years = result.total_trading_days / 252
        if years > 0:
            result.annual_return = (1 + result.total_return) ** (1 / years) - 1

        # Calculate daily returns for volatility
        daily_returns = []
        for i in range(1, len(result.equity_curve)):
            prev = result.equity_curve[i - 1].equity
            curr = result.equity_curve[i].equity
            if prev > 0:
                daily_returns.append((curr - prev) / prev)

        # Calculate volatility
        if daily_returns:
            result.annual_volatility = self._std_dev(daily_returns) * math.sqrt(252)

            # Calculate Sharpe ratio
            if result.annual_volatility > 0:
                risk_free_rate = 0.02  # Assume 2% risk-free rate
                result.sharpe_ratio = (result.annual_return - risk_free_rate) / result.annual_volatility

            # Calculate Sortino ratio (downside deviation)
            downside_returns = [r for r in daily_returns if r < 0]
            if downside_returns:
                downside_deviation = self._std_dev(downside_returns) * math.sqrt(252)
                if downside_deviation > 0:
                    result.sortino_ratio = (result.annual_return - risk_free_rate) / downside_deviation

        # Calculate max drawdown
        result.max_drawdown, result.max_drawdown_duration = self._calculate_max_drawdown(
            result.equity_curve
        )

        # Calculate trade statistics
        if result.trades:
            winning_trades = [t for t in result.trades if t.realized_pnl and t.realized_pnl > 0]
            losing_trades = [t for t in result.trades if t.realized_pnl and t.realized_pnl <= 0]

            result.winning_trades = len(winning_trades)
            result.losing_trades = len(losing_trades)
            result.total_trades = len(result.trades)

            if result.total_trades > 0:
                result.win_rate = result.winning_trades / result.total_trades

            if winning_trades:
                result.avg_win = sum(t.realized_pnl for t in winning_trades) / len(winning_trades)

            if losing_trades:
                result.avg_loss = sum(t.realized_pnl for t in losing_trades) / len(losing_trades)

            # Calculate profit factor
            gross_profit = sum(t.realized_pnl for t in winning_trades) if winning_trades else 0
            gross_loss = abs(sum(t.realized_pnl for t in losing_trades)) if losing_trades else 0

            if gross_loss > 0:
                result.profit_factor = gross_profit / gross_loss

            # Calculate expectancy
            if result.avg_win > 0 and result.avg_loss < 0:
                result.expectancy = (result.win_rate * result.avg_win) + ((1 - result.win_rate) * result.avg_loss)

        return result

    def _std_dev(self, values: List[float]) -> float:
        """Calculate standard deviation."""
        if len(values) < 2:
            return 0.0
        mean = sum(values) / len(values)
        variance = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
        return math.sqrt(variance)

    def _calculate_max_drawdown(
        self,
        equity_curve: List[EquityDataPoint]
    ) -> tuple[float, int]:
        """Calculate maximum drawdown and duration."""
        max_drawdown = 0.0
        max_duration = 0
        current_duration = 0

        peak = equity_curve[0].equity if equity_curve else 0

        for data_point in equity_curve:
            if data_point.equity > peak:
                peak = data_point.equity
                current_duration = 0

            drawdown = (peak - data_point.equity) / peak if peak > 0 else 0
            if drawdown > max_drawdown:
                max_drawdown = drawdown

            if data_point.equity < peak:
                current_duration += 1
                if current_duration > max_duration:
                    max_duration = current_duration

        return max_drawdown, max_duration


class TradeAnalyzer:
    """Analyzes trade patterns and statistics."""

    def analyze(self, trades: List[Trade]) -> dict:
        """
        Analyze trade patterns.

        Returns:
            Dictionary with analysis results
        """
        analysis = {
            "total_trades": len(trades),
            "winning_trades": 0,
            "losing_trades": 0,
            "avg_hold_days": 0,
            "win_by_month": {},
            "loss_by_month": {}
        }

        if not trades:
            return analysis

        winning = [t for t in trades if t.realized_pnl and t.realized_pnl > 0]
        losing = [t for t in trades if t.realized_pnl and t.realized_pnl <= 0]

        analysis["winning_trades"] = len(winning)
        analysis["losing_trades"] = len(losing)

        # Average hold time
        hold_days = [t.hold_days for t in trades if t.hold_days]
        if hold_days:
            analysis["avg_hold_days"] = sum(hold_days) / len(hold_days)

        # Group by month
        for trade in trades:
            if trade.exit_date:
                month_key = trade.exit_date.strftime("%Y-%m")
                if trade.realized_pnl and trade.realized_pnl > 0:
                    analysis["win_by_month"][month_key] = analysis["win_by_month"].get(month_key, 0) + 1
                else:
                    analysis["loss_by_month"][month_key] = analysis["loss_by_month"].get(month_key, 0) + 1

        return analysis


class WalkForwardValidator:
    """Validates strategies using walk-forward analysis."""

    async def validate(
        self,
        strategy: dict,
        config: BacktestConfig,
        market_data: dict
    ) -> List[WalkForwardResult]:
        """
        Perform walk-forward validation.

        Args:
            strategy: Trading strategy
            config: Backtest configuration
            market_data: Full market data

        Returns:
            List of walk-forward results
        """
        # Simplified walk-forward implementation
        results = []

        window = config.walk_forward_window or 90
        step = config.walk_forward_step or 30

        data = market_data["data"]
        num_windows = (len(data) - window) // step

        for i in range(num_windows):
            window_start_idx = i * step
            window_end_idx = window_start_idx + window

            in_sample_data = {
                "ticker": market_data["ticker"],
                "data": data[window_start_idx:window_end_idx]
            }

            oos_end_idx = min(window_end_idx + step, len(data))
            out_of_sample_data = {
                "ticker": market_data["ticker"],
                "data": data[window_end_idx:oos_end_idx]
            }

            # Create configs for in-sample and out-of-sample
            is_config = BacktestConfig(
                strategy_id=config.strategy_id,
                ticker=config.ticker,
                start_date=data[window_start_idx]["date"],
                end_date=data[window_end_idx - 1]["date"],
                initial_capital=config.initial_capital,
                position_size=config.position_size
            )

            oos_config = BacktestConfig(
                strategy_id=config.strategy_id,
                ticker=config.ticker,
                start_date=data[window_end_idx]["date"],
                end_date=data[oos_end_idx - 1]["date"],
                initial_capital=config.initial_capital,
                position_size=config.position_size
            )

            # Run backtests
            engine = BacktestEngine()
            is_result = await engine.execute(strategy, is_config, in_sample_data)
            oos_result = await engine.execute(strategy, oos_config, out_of_sample_data)

            # Calculate performance degradation
            if is_result.sharpe_ratio > 0:
                degradation = (is_result.sharpe_ratio - oos_result.sharpe_ratio) / is_result.sharpe_ratio
            else:
                degradation = 0

            wf_result = WalkForwardResult(
                window_start=data[window_start_idx]["date"],
                window_end=data[window_end_idx - 1]["date"],
                in_sample_result=is_result,
                out_of_sample_result=oos_result,
                performance_degradation=degradation,
                is_robust=degradation < 0.2  # Less than 20% degradation
            )
            results.append(wf_result)

        return results
