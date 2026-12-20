"""
TDDFIXME: test_strategy_agent_schemas.py
Tests for StrategyAgent schemas (RED phase - implementation not yet written)

This file contains tests that define the expected behavior of StrategyAgent schemas.
Tests will FAIL until the implementation is written (GREEN phase).
"""

import pytest
from datetime import datetime
from pydantic import ValidationError
import sys
import os

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from src.agents.strategy_agent import (
    PositionType,
    SignalType,
    EntryRule,
    ExitRule,
    RiskParameters,
    StrategySignal,
    TradingStrategy,
    StrategyVariant,
    StrategyGenerationRequest,
    StrategyGenerationResponse,
)


class TestPositionType:
    """Tests for PositionType enum."""

    def test_position_type_long(self):
        """Test long position type."""
        assert PositionType.LONG == "long"

    def test_position_type_short(self):
        """Test short position type."""
        assert PositionType.SHORT == "short"

    def test_position_type_neutral(self):
        """Test neutral position type."""
        assert PositionType.NEUTRAL == "neutral"


class TestSignalType:
    """Tests for SignalType enum."""

    def test_signal_type_entry(self):
        """Test entry signal type."""
        assert SignalType.ENTRY == "entry"

    def test_signal_type_exit(self):
        """Test exit signal type."""
        assert SignalType.EXIT == "exit"

    def test_signal_type_adjust(self):
        """Test adjust signal type."""
        assert SignalType.ADJUST == "adjust"


class TestEntryRule:
    """Tests for EntryRule schema."""

    def test_entry_rule_valid(self):
        """Test valid entry rule."""
        rule = EntryRule(
            indicator="RSI",
            condition="<",
            value=30,
            timeframe="1d"
        )
        assert rule.indicator == "RSI"
        assert rule.condition == "<"
        assert rule.value == 30

    def test_entry_rule_with_lookback(self):
        """Test entry rule with lookback period."""
        rule = EntryRule(
            indicator="SMA",
            condition=">",
            value=100,
            timeframe="1d",
            lookback=20
        )
        assert rule.lookback == 20

    def test_entry_rule_crosses_above(self):
        """Test entry rule with crosses_above condition."""
        rule = EntryRule(
            indicator="Price",
            condition="crosses_above",
            value=50,
            timeframe="1d"
        )
        assert rule.condition == "crosses_above"

    def test_entry_rule_default_timeframe(self):
        """Test entry rule has default timeframe of 1d."""
        rule = EntryRule(
            indicator="RSI",
            condition=">",
            value=70
        )
        assert rule.timeframe == "1d"

    def test_entry_rule_required_fields(self):
        """Test entry rule requires all fields."""
        with pytest.raises(ValidationError):
            EntryRule(
                indicator="RSI"
                # Missing condition and value
            )


class TestExitRule:
    """Tests for ExitRule schema."""

    def test_exit_rule_valid(self):
        """Test valid exit rule."""
        rule = ExitRule(
            stop_loss=0.05,
            take_profit=0.10
        )
        assert rule.stop_loss == 0.05
        assert rule.take_profit == 0.10

    def test_exit_rule_with_trailing_stop(self):
        """Test exit rule with trailing stop."""
        rule = ExitRule(
            stop_loss=0.05,
            take_profit=0.15,
            trailing_stop=0.03
        )
        assert rule.trailing_stop == 0.03

    def test_exit_rule_with_time_exit(self):
        """Test exit rule with time exit."""
        rule = ExitRule(
            stop_loss=0.05,
            take_profit=0.10,
            time_exit=10
        )
        assert rule.time_exit == 10

    def test_exit_rule_stop_loss_bounds(self):
        """Test exit rule stop_loss must be between 0 and 1."""
        with pytest.raises(ValidationError):
            ExitRule(
                stop_loss=1.5,  # Invalid: > 1
                take_profit=0.10
            )

    def test_exit_rule_negative_take_profit(self):
        """Test exit rule take_profit cannot be negative."""
        with pytest.raises(ValidationError):
            ExitRule(
                stop_loss=0.05,
                take_profit=-0.10  # Invalid: negative
            )


class TestRiskParameters:
    """Tests for RiskParameters schema."""

    def test_risk_parameters_valid(self):
        """Test valid risk parameters."""
        params = RiskParameters(
            position_size=0.10,
            max_position_size=0.20,
            max_drawdown_limit=0.15,
            max_correlation=0.7,
            max_sector_exposure=0.30,
            var_limit=0.05
        )
        assert params.position_size == 0.10

    def test_risk_parameters_defaults(self):
        """Test risk parameters have correct defaults."""
        params = RiskParameters(position_size=0.10)
        assert params.max_position_size == 0.2
        assert params.max_drawdown_limit == 0.15
        assert params.max_correlation == 0.7
        assert params.max_sector_exposure == 0.3
        assert params.var_limit == 0.05

    def test_risk_parameters_position_size_bounds(self):
        """Test position_size must be > 0 and <= 1."""
        with pytest.raises(ValidationError):
            RiskParameters(position_size=0)  # Invalid: <= 0

        with pytest.raises(ValidationError):
            RiskParameters(position_size=1.5)  # Invalid: > 1

    def test_risk_parameters_max_drawdown_bounds(self):
        """Test max_drawdown_limit must be between 0 and 1."""
        with pytest.raises(ValidationError):
            RiskParameters(position_size=0.1, max_drawdown_limit=1.5)


class TestStrategySignal:
    """Tests for StrategySignal schema."""

    def test_strategy_signal_valid(self):
        """Test valid strategy signal."""
        signal = StrategySignal(
            symbol="AAPL",
            position_type=PositionType.LONG,
            signal_type=SignalType.ENTRY,
            confidence=0.85,
            entry_rules=[
                EntryRule(indicator="RSI", condition="<", value=30)
            ],
            exit_rules=ExitRule(stop_loss=0.05, take_profit=0.10),
            risk_parameters=RiskParameters(position_size=0.10)
        )
        assert signal.symbol == "AAPL"
        assert signal.confidence == 0.85

    def test_strategy_signal_multiple_entry_rules(self):
        """Test strategy signal with multiple entry rules."""
        signal = StrategySignal(
            symbol="MSFT",
            position_type=PositionType.SHORT,
            signal_type=SignalType.ENTRY,
            confidence=0.75,
            entry_rules=[
                EntryRule(indicator="RSI", condition=">", value=70),
                EntryRule(indicator="MACD", condition="crosses_below", value=0)
            ],
            exit_rules=ExitRule(stop_loss=0.05, take_profit=0.15),
            risk_parameters=RiskParameters(position_size=0.10)
        )
        assert len(signal.entry_rules) == 2

    def test_strategy_signal_confidence_bounds(self):
        """Test confidence must be between 0 and 1."""
        with pytest.raises(ValidationError):
            StrategySignal(
                symbol="AAPL",
                position_type=PositionType.LONG,
                signal_type=SignalType.ENTRY,
                confidence=1.5,  # Invalid: > 1
                entry_rules=[],
                exit_rules=ExitRule(stop_loss=0.05, take_profit=0.10),
                risk_parameters=RiskParameters(position_size=0.10)
            )


class TestTradingStrategy:
    """Tests for TradingStrategy schema."""

    def test_trading_strategy_valid(self):
        """Test valid trading strategy."""
        strategy = TradingStrategy(
            strategy_id="strat_abc123",
            name="RSI Mean Reversion",
            description="Strategy based on RSI mean reversion signals",
            signals=[
                StrategySignal(
                    symbol="AAPL",
                    position_type=PositionType.LONG,
                    signal_type=SignalType.ENTRY,
                    confidence=0.85,
                    entry_rules=[
                        EntryRule(indicator="RSI", condition="<", value=30)
                    ],
                    exit_rules=ExitRule(stop_loss=0.05, take_profit=0.10),
                    risk_parameters=RiskParameters(position_size=0.10)
                )
            ],
            entry_rules=[
                EntryRule(indicator="RSI", condition="<", value=30)
            ],
            exit_rules=ExitRule(stop_loss=0.05, take_profit=0.10),
            risk_parameters=RiskParameters(position_size=0.10),
            hypothesis="RSI mean reversion produces profitable trades",
            assumptions=["Prices revert to mean", "RSI is a good mean indicator"],
            risks=["Market regime change", "False signals"]
        )
        assert strategy.name == "RSI Mean Reversion"
        assert strategy.version == "1.0.0"

    def test_trading_strategy_default_values(self):
        """Test trading strategy has correct defaults."""
        strategy = TradingStrategy(
            strategy_id="strat_xyz789",
            name="Test Strategy",
            description="A test strategy",
            signals=[],
            entry_rules=[],
            exit_rules=ExitRule(stop_loss=0.05, take_profit=0.10),
            risk_parameters=RiskParameters(position_size=0.10),
            hypothesis="Test hypothesis",
            assumptions=[],
            risks=[]
        )
        assert strategy.version == "1.0.0"
        assert strategy.timeframes == ["1d"]
        assert strategy.asset_classes == ["equity"]
        assert strategy.created_by == "StrategyAgent"
        assert strategy.created_at is not None

    def test_trading_strategy_with_code(self):
        """Test trading strategy with generated code."""
        strategy = TradingStrategy(
            strategy_id="strat_code123",
            name="Code Strategy",
            description="Strategy with generated code",
            signals=[],
            entry_rules=[],
            exit_rules=ExitRule(stop_loss=0.05, take_profit=0.10),
            risk_parameters=RiskParameters(position_size=0.10),
            hypothesis="Test hypothesis",
            assumptions=[],
            risks=[],
            code="def strategy_logic(data):\n    return {'action': 'buy'}"
        )
        assert strategy.code is not None
        assert "def strategy_logic" in strategy.code

    def test_trading_strategy_required_fields(self):
        """Test trading strategy requires all fields."""
        with pytest.raises(ValidationError):
            TradingStrategy(
                strategy_id="strat_abc"
                # Missing name, signals, etc.
            )


class TestStrategyVariant:
    """Tests for StrategyVariant schema."""

    def test_strategy_variant_valid(self):
        """Test valid strategy variant."""
        strategy = TradingStrategy(
            strategy_id="strat_base",
            name="Base Strategy",
            description="Base strategy for variants",
            signals=[],
            entry_rules=[],
            exit_rules=ExitRule(stop_loss=0.05, take_profit=0.10),
            risk_parameters=RiskParameters(position_size=0.10),
            hypothesis="Test",
            assumptions=[],
            risks=[]
        )
        variant = StrategyVariant(
            variant_id="var_001",
            strategy=strategy,
            parameter_variations={
                "stop_loss": 0.03,
                "take_profit": 0.12
            },
            expected_behavior="Lower risk, higher win rate"
        )
        assert variant.variant_id == "var_001"
        assert variant.parameter_variations["stop_loss"] == 0.03


class TestStrategyGenerationRequest:
    """Tests for StrategyGenerationRequest schema."""

    def test_request_valid(self):
        """Test valid request."""
        request = StrategyGenerationRequest(
            research_findings_id="rf_abc123",
            quality_criteria={
                "sharpe_ratio": 1.0,
                "max_drawdown": 0.15
            },
            num_variants=5,
            iteration=1
        )
        assert request.num_variants == 5
        assert request.iteration == 1

    def test_request_defaults(self):
        """Test request has correct defaults."""
        request = StrategyGenerationRequest(
            research_findings_id="rf_xyz",
            quality_criteria={}
        )
        assert request.num_variants == 5
        assert request.iteration == 1

    def test_request_num_variants_bounds(self):
        """Test num_variants must be between 1 and 10."""
        with pytest.raises(ValidationError):
            StrategyGenerationRequest(
                research_findings_id="rf_abc",
                quality_criteria={},
                num_variants=0  # Invalid: < 1
            )

        with pytest.raises(ValidationError):
            StrategyGenerationRequest(
                research_findings_id="rf_abc",
                quality_criteria={},
                num_variants=15  # Invalid: > 10
            )


class TestStrategyGenerationResponse:
    """Tests for StrategyGenerationResponse schema."""

    def test_response_valid(self):
        """Test valid response."""
        strategy = TradingStrategy(
            strategy_id="strat_001",
            name="Test Strategy",
            description="Test",
            signals=[],
            entry_rules=[],
            exit_rules=ExitRule(stop_loss=0.05, take_profit=0.10),
            risk_parameters=RiskParameters(position_size=0.10),
            hypothesis="Test",
            assumptions=[],
            risks=[]
        )
        response = StrategyGenerationResponse(
            strategies=[strategy],
            variants=[],
            generation_metadata={
                "iteration": 1,
                "num_strategies": 1,
                "num_variants": 0
            }
        )
        assert len(response.strategies) == 1
        assert response.generation_metadata["iteration"] == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
