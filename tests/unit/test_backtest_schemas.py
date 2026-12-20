"""
TDDFIXME: test_backtest_schemas.py
Tests for BacktestAgent schemas (RED phase - implementation not yet written)

This file contains tests that define the expected behavior of BacktestAgent schemas.
Tests will FAIL until the implementation is written (GREEN phase).
"""

import pytest
from datetime import datetime, timedelta
from pydantic import ValidationError
import sys
import os

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from src.agents.backtest_agent import (
    BacktestConfig,
    TradeType,
    TradeStatus,
    Trade,
    EquityDataPoint,
    BacktestResult,
    WalkForwardResult,
    BacktestRequest,
    BacktestResponse,
)


class TestTradeType:
    """Tests for TradeType enum."""

    def test_trade_type_long(self):
        """Test long trade type."""
        assert TradeType.LONG == "long"

    def test_trade_type_short(self):
        """Test short trade type."""
        assert TradeType.SHORT == "short"


class TestTradeStatus:
    """Tests for TradeStatus enum."""

    def test_trade_status_open(self):
        """Test open trade status."""
        assert TradeStatus.OPEN == "open"

    def test_trade_status_closed(self):
        """Test closed trade status."""
        assert TradeStatus.CLOSED == "closed"


class TestBacktestConfig:
    """Tests for BacktestConfig schema."""

    def test_config_valid(self):
        """Test valid backtest config."""
        config = BacktestConfig(
            strategy_id="strat_abc123",
            ticker="AAPL",
            start_date=datetime.utcnow() - timedelta(days=365),
            end_date=datetime.utcnow()
        )
        assert config.strategy_id == "strat_abc123"
        assert config.ticker == "AAPL"

    def test_config_defaults(self):
        """Test config has correct defaults."""
        config = BacktestConfig(
            strategy_id="strat_xyz",
            ticker="MSFT",
            start_date=datetime.utcnow() - timedelta(days=180),
            end_date=datetime.utcnow()
        )
        assert config.timeframe == "1d"
        assert config.initial_capital == 100000.0
        assert config.position_size == 0.1
        assert config.slippage == 0.001
        assert config.commission == 0.001
        assert config.walk_forward_enabled is False

    def test_config_slippage_bounds(self):
        """Test slippage must be between 0 and 0.1."""
        with pytest.raises(ValidationError):
            BacktestConfig(
                strategy_id="strat_abc",
                ticker="AAPL",
                start_date=datetime.utcnow() - timedelta(days=30),
                end_date=datetime.utcnow(),
                slippage=0.2  # Invalid: > 0.1
            )

    def test_config_commission_bounds(self):
        """Test commission must be between 0 and 0.1."""
        with pytest.raises(ValidationError):
            BacktestConfig(
                strategy_id="strat_abc",
                ticker="AAPL",
                start_date=datetime.utcnow() - timedelta(days=30),
                end_date=datetime.utcnow(),
                commission=-0.01  # Invalid: < 0
            )


class TestTrade:
    """Tests for Trade schema."""

    def test_trade_valid(self):
        """Test valid trade."""
        trade = Trade(
            trade_id="trade_001",
            ticker="AAPL",
            trade_type=TradeType.LONG,
            status=TradeStatus.CLOSED,
            entry_date=datetime.utcnow() - timedelta(days=10),
            entry_price=150.00,
            entry_signal="RSI < 30",
            quantity=100,
            entry_value=15000.00,
            exit_date=datetime.utcnow(),
            exit_price=160.00,
            exit_reason="Take profit",
            realized_pnl=1000.00,
            realized_pnl_pct=6.67,
            hold_days=10
        )
        assert trade.ticker == "AAPL"
        assert trade.trade_type == TradeType.LONG
        assert trade.realized_pnl == 1000.00

    def test_trade_open_position(self):
        """Test trade with open position."""
        trade = Trade(
            trade_id="trade_002",
            ticker="GOOGL",
            trade_type=TradeType.LONG,
            status=TradeStatus.OPEN,
            entry_date=datetime.utcnow() - timedelta(days=5),
            entry_price=140.00,
            entry_signal="SMA cross",
            quantity=50,
            entry_value=7000.00
        )
        assert trade.status == TradeStatus.OPEN
        assert trade.exit_date is None
        assert trade.exit_price is None

    def test_trade_short_position(self):
        """Test short trade."""
        trade = Trade(
            trade_id="trade_003",
            ticker="TSLA",
            trade_type=TradeType.SHORT,
            status=TradeStatus.CLOSED,
            entry_date=datetime.utcnow() - timedelta(days=7),
            entry_price=250.00,
            entry_signal="Bearish divergence",
            quantity=40,
            entry_value=10000.00,
            exit_date=datetime.utcnow(),
            exit_price=230.00,
            exit_reason="Stop loss",
            realized_pnl=800.00,
            realized_pnl_pct=8.0,
            hold_days=7
        )
        assert trade.trade_type == TradeType.SHORT
        assert trade.realized_pnl == 800.00


class TestEquityDataPoint:
    """Tests for EquityDataPoint schema."""

    def test_equity_data_point_valid(self):
        """Test valid equity data point."""
        point = EquityDataPoint(
            timestamp=datetime.utcnow(),
            equity=105000.00,
            cash=5000.00,
            positions_value=100000.00
        )
        assert point.equity == 105000.00
        assert point.cash == 5000.00


class TestBacktestResult:
    """Tests for BacktestResult schema."""

    def test_result_valid(self):
        """Test valid backtest result."""
        result = BacktestResult(
            backtest_id="bt_001",
            strategy_id="strat_abc",
            ticker="AAPL",
            timeframe="1d",
            config=BacktestConfig(
                strategy_id="strat_abc",
                ticker="AAPL",
                start_date=datetime.utcnow() - timedelta(days=365),
                end_date=datetime.utcnow()
            ),
            start_date=datetime.utcnow() - timedelta(days=365),
            end_date=datetime.utcnow(),
            total_trading_days=252,
            total_return=0.15,
            annual_return=0.15,
            annual_volatility=0.20,
            sharpe_ratio=0.75,
            sortino_ratio=1.0,
            max_drawdown=0.08,
            max_drawdown_duration=30,
            total_trades=50,
            winning_trades=28,
            losing_trades=22,
            win_rate=0.56,
            avg_win=500.0,
            avg_loss=-300.0,
            profit_factor=1.67,
            expectancy=120.0,
            trades=[],
            equity_curve=[],
            execution_time_seconds=5.5
        )
        assert result.backtest_id == "bt_001"
        assert result.sharpe_ratio == 0.75
        assert result.win_rate == 0.56

    def test_result_with_trades(self):
        """Test backtest result with trades."""
        trade = Trade(
            trade_id="trade_001",
            ticker="AAPL",
            trade_type=TradeType.LONG,
            status=TradeStatus.CLOSED,
            entry_date=datetime.utcnow() - timedelta(days=10),
            entry_price=150.00,
            entry_signal="RSI < 30",
            quantity=100,
            entry_value=15000.00,
            exit_date=datetime.utcnow(),
            exit_price=160.00,
            exit_reason="Take profit",
            realized_pnl=1000.00,
            realized_pnl_pct=6.67,
            hold_days=10
        )
        result = BacktestResult(
            backtest_id="bt_002",
            strategy_id="strat_xyz",
            ticker="AAPL",
            timeframe="1d",
            config=BacktestConfig(
                strategy_id="strat_xyz",
                ticker="AAPL",
                start_date=datetime.utcnow() - timedelta(days=30),
                end_date=datetime.utcnow()
            ),
            start_date=datetime.utcnow() - timedelta(days=30),
            end_date=datetime.utcnow(),
            total_trading_days=21,
            total_return=0.05,
            annual_return=0.65,
            annual_volatility=0.15,
            sharpe_ratio=1.2,
            sortino_ratio=1.5,
            max_drawdown=0.03,
            max_drawdown_duration=5,
            total_trades=10,
            winning_trades=6,
            losing_trades=4,
            win_rate=0.60,
            avg_win=300.0,
            avg_loss=-200.0,
            profit_factor=2.25,
            expectancy=100.0,
            trades=[trade],
            equity_curve=[],
            execution_time_seconds=2.0
        )
        assert len(result.trades) == 1
        assert result.trades[0].trade_id == "trade_001"

    def test_result_profit_factor_calculation(self):
        """Test profit factor is calculated correctly."""
        result = BacktestResult(
            backtest_id="bt_003",
            strategy_id="strat_test",
            ticker="AAPL",
            timeframe="1d",
            config=BacktestConfig(
                strategy_id="strat_test",
                ticker="AAPL",
                start_date=datetime.utcnow() - timedelta(days=30),
                end_date=datetime.utcnow()
            ),
            start_date=datetime.utcnow() - timedelta(days=30),
            end_date=datetime.utcnow(),
            total_trading_days=21,
            total_return=0.10,
            annual_return=1.2,
            annual_volatility=0.18,
            sharpe_ratio=1.5,
            sortino_ratio=2.0,
            max_drawdown=0.05,
            max_drawdown_duration=10,
            total_trades=20,
            winning_trades=12,
            losing_trades=8,
            win_rate=0.60,
            avg_win=400.0,
            avg_loss=-250.0,
            profit_factor=2.4,
            expectancy=155.0,
            trades=[],
            equity_curve=[],
            execution_time_seconds=3.0
        )
        # Profit factor = (avg_win * win_rate) / (avg_loss * (1 - win_rate))
        expected_profit_factor = (400 * 0.60) / (250 * 0.40)
        assert abs(result.profit_factor - expected_profit_factor) < 0.01


class TestWalkForwardResult:
    """Tests for WalkForwardResult schema."""

    def test_walk_forward_result_valid(self):
        """Test valid walk-forward result."""
        in_sample_result = BacktestResult(
            backtest_id="bt_is",
            strategy_id="strat_test",
            ticker="AAPL",
            timeframe="1d",
            config=BacktestConfig(
                strategy_id="strat_test",
                ticker="AAPL",
                start_date=datetime.utcnow() - timedelta(days=180),
                end_date=datetime.utcnow() - timedelta(days=90)
            ),
            start_date=datetime.utcnow() - timedelta(days=180),
            end_date=datetime.utcnow() - timedelta(days=90),
            total_trading_days=90,
            total_return=0.12,
            annual_return=0.25,
            annual_volatility=0.15,
            sharpe_ratio=1.67,
            sortino_ratio=2.1,
            max_drawdown=0.05,
            max_drawdown_duration=10,
            total_trades=30,
            winning_trades=18,
            losing_trades=12,
            win_rate=0.60,
            avg_win=350.0,
            avg_loss=-200.0,
            profit_factor=2.63,
            expectancy=130.0,
            trades=[],
            equity_curve=[],
            execution_time_seconds=1.5
        )
        oos_result = BacktestResult(
            backtest_id="bt_oos",
            strategy_id="strat_test",
            ticker="AAPL",
            timeframe="1d",
            config=BacktestConfig(
                strategy_id="strat_test",
                ticker="AAPL",
                start_date=datetime.utcnow() - timedelta(days=90),
                end_date=datetime.utcnow()
            ),
            start_date=datetime.utcnow() - timedelta(days=90),
            end_date=datetime.utcnow(),
            total_trading_days=90,
            total_return=0.08,
            annual_return=0.17,
            annual_volatility=0.16,
            sharpe_ratio=1.06,
            sortino_ratio=1.3,
            max_drawdown=0.06,
            max_drawdown_duration=15,
            total_trades=25,
            winning_trades=14,
            losing_trades=11,
            win_rate=0.56,
            avg_win=280.0,
            avg_loss=-180.0,
            profit_factor=1.97,
            expectancy=80.0,
            trades=[],
            equity_curve=[],
            execution_time_seconds=1.2
        )
        wf_result = WalkForwardResult(
            window_start=datetime.utcnow() - timedelta(days=180),
            window_end=datetime.utcnow() - timedelta(days=90),
            in_sample_result=in_sample_result,
            out_of_sample_result=oos_result,
            performance_degradation=0.36,  # (1.67 - 1.06) / 1.67
            is_robust=True
        )
        assert wf_result.performance_degradation == 0.36
        assert wf_result.is_robust is True


class TestBacktestRequest:
    """Tests for BacktestRequest schema."""

    def test_request_valid(self):
        """Test valid request."""
        request = BacktestRequest(
            strategy_id="strat_abc",
            config=BacktestConfig(
                strategy_id="strat_abc",
                ticker="AAPL",
                start_date=datetime.utcnow() - timedelta(days=365),
                end_date=datetime.utcnow()
            ),
            include_walk_forward=False
        )
        assert request.strategy_id == "strat_abc"
        assert request.include_walk_forward is False

    def test_request_walk_forward(self):
        """Test request with walk-forward enabled."""
        request = BacktestRequest(
            strategy_id="strat_xyz",
            config=BacktestConfig(
                strategy_id="strat_xyz",
                ticker="MSFT",
                start_date=datetime.utcnow() - timedelta(days=365),
                end_date=datetime.utcnow(),
                walk_forward_enabled=True,
                walk_forward_window=90,
                walk_forward_step=30
            ),
            include_walk_forward=True
        )
        assert request.config.walk_forward_enabled is True


class TestBacktestResponse:
    """Tests for BacktestResponse schema."""

    def test_response_valid(self):
        """Test valid response."""
        result = BacktestResult(
            backtest_id="bt_001",
            strategy_id="strat_abc",
            ticker="AAPL",
            timeframe="1d",
            config=BacktestConfig(
                strategy_id="strat_abc",
                ticker="AAPL",
                start_date=datetime.utcnow() - timedelta(days=30),
                end_date=datetime.utcnow()
            ),
            start_date=datetime.utcnow() - timedelta(days=30),
            end_date=datetime.utcnow(),
            total_trading_days=21,
            total_return=0.05,
            annual_return=0.65,
            annual_volatility=0.15,
            sharpe_ratio=1.2,
            sortino_ratio=1.5,
            max_drawdown=0.03,
            max_drawdown_duration=5,
            total_trades=10,
            winning_trades=6,
            losing_trades=4,
            win_rate=0.60,
            avg_win=300.0,
            avg_loss=-200.0,
            profit_factor=2.25,
            expectancy=100.0,
            trades=[],
            equity_curve=[],
            execution_time_seconds=2.0
        )
        response = BacktestResponse(
            backtest_id="bt_001",
            result=result,
            walk_forward_results=None
        )
        assert response.backtest_id == "bt_001"
        assert response.result.sharpe_ratio == 1.2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
