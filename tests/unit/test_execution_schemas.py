"""
TDDFIXME: test_execution_schemas.py
Tests for ExecutionAgent schemas (RED phase - implementation not yet written)

This file contains tests that define the expected behavior of ExecutionAgent schemas.
Tests will FAIL until the implementation is written (GREEN phase).
"""

import pytest
from datetime import datetime, timedelta
from pydantic import ValidationError
import sys
import os

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from src.agents.execution_agent import (
    OrderType,
    OrderSide,
    OrderStatus,
    TimeInForce,
    Order,
    Fill,
    Position,
    ExecutionReport,
    ExecutionConfig,
    ExecutionSignal,
    ExecutionRequest,
    ExecutionResponse,
)


class TestOrderType:
    """Tests for OrderType enum."""

    def test_order_type_market(self):
        """Test market order type."""
        assert OrderType.MARKET == "market"

    def test_order_type_limit(self):
        """Test limit order type."""
        assert OrderType.LIMIT == "limit"

    def test_order_type_stop(self):
        """Test stop order type."""
        assert OrderType.STOP == "stop"

    def test_order_type_stop_limit(self):
        """Test stop limit order type."""
        assert OrderType.STOP_LIMIT == "stop_limit"


class TestOrderSide:
    """Tests for OrderSide enum."""

    def test_order_side_buy(self):
        """Test buy order side."""
        assert OrderSide.BUY == "buy"

    def test_order_side_sell(self):
        """Test sell order side."""
        assert OrderSide.SELL == "sell"


class TestOrderStatus:
    """Tests for OrderStatus enum."""

    def test_order_status_pending(self):
        """Test pending order status."""
        assert OrderStatus.PENDING == "pending"

    def test_order_status_submitted(self):
        """Test submitted order status."""
        assert OrderStatus.SUBMITTED == "submitted"

    def test_order_status_filled(self):
        """Test filled order status."""
        assert OrderStatus.FILLED == "filled"

    def test_order_status_cancelled(self):
        """Test cancelled order status."""
        assert OrderStatus.CANCELLED == "cancelled"

    def test_order_status_rejected(self):
        """Test rejected order status."""
        assert OrderStatus.REJECTED == "rejected"


class TestTimeInForce:
    """Tests for TimeInForce enum."""

    def test_time_in_force_day(self):
        """Test day order TIF."""
        assert TimeInForce.DAY == "day"

    def test_time_in_force_gtc(self):
        """Test good-till-cancelled TIF."""
        assert TimeInForce.GTC == "gtc"

    def test_time_in_force_ioc(self):
        """Test immediate-or-cancel TIF."""
        assert TimeInForce.IOC == "ioc"

    def test_time_in_force_fok(self):
        """Test fill-or-kill TIF."""
        assert TimeInForce.FOK == "fok"


class TestOrder:
    """Tests for Order schema."""

    def test_order_valid(self):
        """Test valid order."""
        order = Order(
            order_id="ord_001",
            strategy_id="strat_abc",
            ticker="AAPL",
            order_type=OrderType.MARKET,
            side=OrderSide.BUY,
            quantity=100
        )
        assert order.order_id == "ord_001"
        assert order.order_type == OrderType.MARKET
        assert order.quantity == 100

    def test_order_default_status(self):
        """Test order has pending status by default."""
        order = Order(
            order_id="ord_002",
            strategy_id="strat_xyz",
            ticker="GOOGL",
            order_type=OrderType.LIMIT,
            side=OrderSide.BUY,
            quantity=50,
            limit_price=150.00
        )
        assert order.status == OrderStatus.PENDING

    def test_order_with_stop_price(self):
        """Test order with stop price."""
        order = Order(
            order_id="ord_003",
            strategy_id="strat_abc",
            ticker="TSLA",
            order_type=OrderType.STOP,
            side=OrderSide.SELL,
            quantity=100,
            stop_price=250.00
        )
        assert order.stop_price == 250.00

    def test_order_limit_with_stop(self):
        """Test stop-limit order."""
        order = Order(
            order_id="ord_004",
            strategy_id="strat_xyz",
            ticker="MSFT",
            order_type=OrderType.STOP_LIMIT,
            side=OrderSide.BUY,
            quantity=75,
            stop_price=380.00,
            limit_price=378.00
        )
        assert order.stop_price == 380.00
        assert order.limit_price == 378.00

    def test_order_with_time_in_force(self):
        """Test order with time in force."""
        order = Order(
            order_id="ord_005",
            strategy_id="strat_abc",
            ticker="AAPL",
            order_type=OrderType.MARKET,
            side=OrderSide.BUY,
            quantity=100,
            time_in_force=TimeInForce.GTC
        )
        assert order.time_in_force == TimeInForce.GTC

    def test_order_filled(self):
        """Test filled order."""
        order = Order(
            order_id="ord_006",
            strategy_id="strat_test",
            ticker="AAPL",
            order_type=OrderType.MARKET,
            side=OrderSide.BUY,
            quantity=100,
            status=OrderStatus.FILLED,
            filled_quantity=100,
            average_fill_price=155.50,
            submitted_at=datetime.utcnow() - timedelta(seconds=1),
            filled_at=datetime.utcnow()
        )
        assert order.status == OrderStatus.FILLED
        assert order.filled_quantity == 100
        assert order.average_fill_price == 155.50


class TestFill:
    """Tests for Fill schema."""

    def test_fill_valid(self):
        """Test valid fill."""
        fill = Fill(
            fill_id="fill_001",
            order_id="ord_001",
            ticker="AAPL",
            side=OrderSide.BUY,
            quantity=100,
            price=155.50,
            commission=0.50,
            timestamp=datetime.utcnow()
        )
        assert fill.fill_id == "fill_001"
        assert fill.price == 155.50
        assert fill.commission == 0.50

    def test_fill_default_commission(self):
        """Test fill has zero commission by default."""
        fill = Fill(
            fill_id="fill_002",
            order_id="ord_002",
            ticker="AAPL",
            side=OrderSide.BUY,
            quantity=50,
            price=150.00,
            timestamp=datetime.utcnow()
        )
        assert fill.commission == 0.0


class TestPosition:
    """Tests for Position schema."""

    def test_position_valid(self):
        """Test valid position."""
        position = Position(
            ticker="AAPL",
            strategy_id="strat_abc",
            position_type="long",
            quantity=100,
            average_entry_price=150.00,
            current_price=160.00,
            unrealized_pnl=1000.00,
            unrealized_pnl_pct=6.67,
            market_value=16000.00,
            weight=0.16,
            opened_at=datetime.utcnow() - timedelta(days=10)
        )
        assert position.position_type == "long"
        assert position.unrealized_pnl == 1000.00

    def test_position_short(self):
        """Test short position."""
        position = Position(
            ticker="TSLA",
            strategy_id="strat_xyz",
            position_type="short",
            quantity=50,
            average_entry_price=250.00,
            current_price=230.00,
            unrealized_pnl=1000.00,
            unrealized_pnl_pct=8.0,
            market_value=11500.00,
            weight=0.115,
            opened_at=datetime.utcnow() - timedelta(days=5)
        )
        assert position.position_type == "short"
        assert position.unrealized_pnl == 1000.00


class TestExecutionConfig:
    """Tests for ExecutionConfig schema."""

    def test_config_valid(self):
        """Test valid execution config."""
        config = ExecutionConfig(
            strategy_id="strat_abc",
            broker="ibkr"
        )
        assert config.strategy_id == "strat_abc"
        assert config.broker == "ibkr"

    def test_config_defaults(self):
        """Test config has correct defaults."""
        config = ExecutionConfig(
            strategy_id="strat_xyz",
            broker="alpaca"
        )
        assert config.default_order_type == OrderType.MARKET
        assert config.default_time_in_force == TimeInForce.DAY
        assert config.max_position_size == 0.2
        assert config.max_daily_orders == 100
        assert config.max_drawdown_limit == 0.1
        assert config.max_exposure_limit == 0.5
        assert config.max_leverage == 1.0
        assert config.enable_smart_order_routing is True
        assert config.min_fill_rate == 0.95
        assert config.paper_trading is False

    def test_config_paper_trading(self):
        """Test config with paper trading enabled."""
        config = ExecutionConfig(
            strategy_id="strat_paper",
            broker="paper",
            paper_trading=True
        )
        assert config.paper_trading is True

    def test_config_max_position_bounds(self):
        """Test max_position_size must be between 0 and 1."""
        with pytest.raises(ValidationError):
            ExecutionConfig(
                strategy_id="strat_abc",
                broker="ibkr",
                max_position_size=1.5  # Invalid: > 1
            )


class TestExecutionSignal:
    """Tests for ExecutionSignal schema."""

    def test_signal_valid(self):
        """Test valid execution signal."""
        signal = ExecutionSignal(
            signal_id="sig_001",
            strategy_id="strat_abc",
            ticker="AAPL",
            signal_type="entry",
            action="buy",
            quantity=100,
            order_type=OrderType.MARKET
        )
        assert signal.signal_id == "sig_001"
        assert signal.action == "buy"

    def test_signal_with_stop_loss(self):
        """Test signal with stop loss."""
        signal = ExecutionSignal(
            signal_id="sig_002",
            strategy_id="strat_xyz",
            ticker="AAPL",
            signal_type="entry",
            action="buy",
            quantity=100,
            order_type=OrderType.LIMIT,
            limit_price=155.00,
            stop_loss=0.05,
            take_profit=0.10
        )
        assert signal.stop_loss == 0.05
        assert signal.take_profit == 0.10

    def test_signal_confidence_bounds(self):
        """Test confidence must be between 0 and 1."""
        with pytest.raises(ValidationError):
            ExecutionSignal(
                signal_id="sig_003",
                strategy_id="strat_abc",
                ticker="AAPL",
                signal_type="entry",
                action="buy",
                quantity=100,
                confidence=1.5  # Invalid: > 1
            )


class TestExecutionRequest:
    """Tests for ExecutionRequest schema."""

    def test_request_valid(self):
        """Test valid request."""
        request = ExecutionRequest(
            strategy_id="strat_abc",
            signal=ExecutionSignal(
                signal_id="sig_001",
                strategy_id="strat_abc",
                ticker="AAPL",
                signal_type="entry",
                action="buy",
                quantity=100
            ),
            config=ExecutionConfig(
                strategy_id="strat_abc",
                broker="ibkr"
            )
        )
        assert request.strategy_id == "strat_abc"

    def test_request_with_risk_params(self):
        """Test request with risk parameters."""
        request = ExecutionRequest(
            strategy_id="strat_xyz",
            signal=ExecutionSignal(
                signal_id="sig_002",
                strategy_id="strat_xyz",
                ticker="TSLA",
                signal_type="entry",
                action="sell",
                quantity=50,
                order_type=OrderType.STOP,
                stop_price=250.00
            ),
            config=ExecutionConfig(
                strategy_id="strat_xyz",
                broker="alpaca",
                max_position_size=0.15
            )
        )
        assert request.config.max_position_size == 0.15


class TestExecutionResponse:
    """Tests for ExecutionResponse schema."""

    def test_response_valid(self):
        """Test valid response."""
        order = Order(
            order_id="ord_001",
            strategy_id="strat_abc",
            ticker="AAPL",
            order_type=OrderType.MARKET,
            side=OrderSide.BUY,
            quantity=100
        )
        response = ExecutionResponse(
            order_id="ord_001",
            order=order,
            execution_status="pending",
            estimated_fill_price=155.50
        )
        assert response.order_id == "ord_001"
        assert response.execution_status == "pending"

    def test_response_rejected(self):
        """Test response for rejected order."""
        order = Order(
            order_id="ord_002",
            strategy_id="strat_abc",
            ticker="AAPL",
            order_type=OrderType.MARKET,
            side=OrderSide.BUY,
            quantity=1000000,  # Too large
            status=OrderStatus.REJECTED,
            reason="Quantity exceeds max order size"
        )
        response = ExecutionResponse(
            order_id="ord_002",
            order=order,
            execution_status="rejected",
            estimated_fill_price=None
        )
        assert response.execution_status == "rejected"
        assert response.order.status == OrderStatus.REJECTED


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
