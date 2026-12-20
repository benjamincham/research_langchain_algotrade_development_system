"""
StrategyAgent - Generates trading strategies from research findings.

This module implements the StrategyAgent class responsible for generating
trading strategies based on research findings from the ResearchAgent.
"""

from pydantic import BaseModel, Field
from typing import List, Optional, Literal
from datetime import datetime
from enum import Enum
import uuid


class PositionType(str, Enum):
    """Position type enumeration."""
    LONG = "long"
    SHORT = "short"
    NEUTRAL = "neutral"


class SignalType(str, Enum):
    """Signal type enumeration."""
    ENTRY = "entry"
    EXIT = "exit"
    ADJUST = "adjust"


class EntryRule(BaseModel):
    """Entry condition specification."""
    indicator: str = Field(..., description="Technical indicator name")
    condition: Literal[">", "<", "==", ">=", "<=", "crosses_above", "crosses_below"]
    value: float = Field(..., description="Threshold value")
    timeframe: str = Field(default="1d", description="Timeframe for calculation")
    lookback: Optional[int] = Field(default=None, description="Lookback period")


class ExitRule(BaseModel):
    """Exit condition specification."""
    stop_loss: float = Field(..., ge=0, le=1, description="Stop loss as fraction")
    take_profit: float = Field(..., ge=0, description="Take profit as fraction")
    trailing_stop: Optional[float] = Field(default=None, ge=0, le=1)
    time_exit: Optional[int] = Field(default=None, description="Max hold days")


class RiskParameters(BaseModel):
    """Risk management configuration."""
    position_size: float = Field(..., gt=0, le=1, description="Position size as fraction")
    max_position_size: float = Field(default=0.2, ge=0, le=1)
    max_drawdown_limit: float = Field(default=0.15, ge=0, le=1)
    max_correlation: float = Field(default=0.7, ge=0, le=1)
    max_sector_exposure: float = Field(default=0.3, ge=0, le=1)
    var_limit: float = Field(default=0.05, ge=0, le=1)


class StrategySignal(BaseModel):
    """Trading signal from strategy."""
    symbol: str
    position_type: PositionType
    signal_type: SignalType
    confidence: float = Field(..., ge=0, le=1)
    entry_rules: List[EntryRule]
    exit_rules: ExitRule
    risk_parameters: RiskParameters
    metadata: Optional[dict] = None


class TradingStrategy(BaseModel):
    """Complete trading strategy specification."""
    strategy_id: str
    name: str
    description: str
    version: str = "1.0.0"

    # Strategy components
    signals: List[StrategySignal]
    entry_rules: List[EntryRule]
    exit_rules: ExitRule
    risk_parameters: RiskParameters

    # Strategy metadata
    market_regime: Optional[str] = None
    timeframes: List[str] = ["1d"]
    asset_classes: List[str] = ["equity"]

    # Research lineage
    research_findings_id: Optional[str] = None
    hypothesis: str
    assumptions: List[str]
    risks: List[str]

    # Generated code (for backtesting)
    code: Optional[str] = None

    # Metadata
    created_at: datetime = Field(default_factory=datetime.utcnow)
    created_by: str = "StrategyAgent"


class StrategyVariant(BaseModel):
    """A variant of a strategy for backtesting."""
    variant_id: str
    strategy: TradingStrategy
    parameter_variations: dict
    expected_behavior: str


class StrategyGenerationRequest(BaseModel):
    """Request for strategy generation."""
    research_findings_id: str
    quality_criteria: dict
    num_variants: int = Field(default=5, ge=1, le=10)
    iteration: int = Field(default=1, ge=1)
    feedback_from_previous: Optional[dict] = None


class StrategyGenerationResponse(BaseModel):
    """Response from strategy generation."""
    strategies: List[TradingStrategy]
    variants: List[StrategyVariant]
    generation_metadata: dict


class StrategyAgent:
    """Agent responsible for generating trading strategies from research findings."""

    def __init__(
        self,
        llm=None,
        memory_manager=None,
        tool_registry=None,
        num_variants: int = 5
    ):
        self.llm = llm
        self.memory_manager = memory_manager
        self.tool_registry = tool_registry
        self.num_variants = num_variants

        # Sub-components
        self.strategy_generator = StrategyGenerator(llm)
        self.risk_calculator = RiskParameterCalculator()
        self.strategy_validator = StrategyValidator()
        self.variant_generator = VariantGenerator(num_variants)

    async def run(
        self,
        request: StrategyGenerationRequest
    ) -> StrategyGenerationResponse:
        """
        Generate trading strategies from research findings.

        Args:
            request: Strategy generation request with research findings ID

        Returns:
            StrategyGenerationResponse with strategies and variants
        """
        # Step 1: Retrieve research findings (mock for now)
        research_findings = await self._get_research_findings(
            request.research_findings_id
        )

        # Step 2: Generate strategy components using LLM (or mock)
        strategy_components = await self.strategy_generator.generate(
            research_findings=research_findings,
            quality_criteria=request.quality_criteria
        )

        # Step 3: Calculate risk parameters
        risk_params = self.risk_calculator.calculate(
            strategy_components=strategy_components,
            quality_criteria=request.quality_criteria
        )

        # Step 4: Validate strategy structure
        validation_result = self.strategy_validator.validate(
            strategy_components=strategy_components,
            risk_parameters=risk_params
        )

        if not validation_result.is_valid:
            raise ValueError(f"Strategy validation failed: {validation_result.errors}")

        # Step 5: Create complete strategy
        strategies = []
        for component in strategy_components:
            strategy = TradingStrategy(
                strategy_id=self._generate_strategy_id(),
                name=component.name,
                description=component.description,
                signals=component.signals,
                entry_rules=component.entry_rules,
                exit_rules=component.exit_rules,
                risk_parameters=risk_params,
                hypothesis=component.hypothesis,
                assumptions=component.assumptions,
                risks=component.risks,
                research_findings_id=request.research_findings_id
            )
            strategies.append(strategy)

        # Step 6: Generate variants
        variants = self.variant_generator.generate_variants(
            strategies=strategies,
            num_variants=request.num_variants
        )

        # Step 7: Store in memory (if manager available)
        if self.memory_manager:
            for strategy in strategies:
                await self.memory_manager.store_strategy(strategy)

        return StrategyGenerationResponse(
            strategies=strategies,
            variants=variants,
            generation_metadata={
                "iteration": request.iteration,
                "num_strategies": len(strategies),
                "num_variants": len(variants)
            }
        )

    async def _get_research_findings(self, findings_id: str) -> dict:
        """Retrieve research findings (mock implementation)."""
        # In production, this would query memory_manager
        return {
            "findings_id": findings_id,
            "technical": {
                "trend": "uptrend",
                "momentum": "positive",
                "volatility": "normal"
            },
            "fundamental": {
                "pe_ratio": 25.5,
                "earnings_growth": 0.15,
                "dividend_yield": 0.02
            },
            "sentiment": {
                "news_sentiment": "positive",
                "social_sentiment": "neutral"
            }
        }

    def _generate_strategy_id(self) -> str:
        """Generate unique strategy ID."""
        return f"strat_{uuid.uuid4().hex[:12]}"


class StrategyComponent(BaseModel):
    """Component for building a strategy."""
    name: str
    description: str
    signals: List[StrategySignal]
    entry_rules: List[EntryRule]
    exit_rules: ExitRule
    hypothesis: str
    assumptions: List[str]
    risks: List[str]


class StrategyGenerator:
    """Generates strategy components from research findings."""

    def __init__(self, llm=None):
        self.llm = llm

    async def generate(
        self,
        research_findings: dict,
        quality_criteria: dict
    ) -> List[StrategyComponent]:
        """
        Generate strategy components from research findings.

        In production, this would use the LLM to generate strategies.
        For now, we return a mock strategy.
        """
        # Mock strategy generation
        components = []

        # Determine strategy type from research
        tech_trend = research_findings.get("technical", {}).get("trend", "unknown")
        sentiment = research_findings.get("sentiment", {}).get("news_sentiment", "neutral")

        if tech_trend == "uptrend" and sentiment == "positive":
            # Generate momentum strategy
            component = StrategyComponent(
                name="Momentum Trend Following",
                description="Strategy that follows upward momentum trends",
                signals=[
                    StrategySignal(
                        symbol="AAPL",
                        position_type=PositionType.LONG,
                        signal_type=SignalType.ENTRY,
                        confidence=0.85,
                        entry_rules=[
                            EntryRule(indicator="RSI", condition=">", value=50),
                            EntryRule(indicator="Price", condition="crosses_above", value=0)
                        ],
                        exit_rules=ExitRule(stop_loss=0.05, take_profit=0.15),
                        risk_parameters=RiskParameters(position_size=0.10)
                    )
                ],
                entry_rules=[
                    EntryRule(indicator="RSI", condition=">", value=50)
                ],
                exit_rules=ExitRule(stop_loss=0.05, take_profit=0.15),
                hypothesis="Stocks in uptrend with positive sentiment will continue rising",
                assumptions=[
                    "Momentum persists over short to medium term",
                    "RSI above 50 indicates bullish momentum"
                ],
                risks=[
                    "Trend reversal can occur suddenly",
                    "False breakouts may result in losses"
                ]
            )
            components.append(component)

        else:
            # Generate mean reversion strategy
            component = StrategyComponent(
                name="Mean Reversion",
                description="Strategy that bets on price reversion to mean",
                signals=[
                    StrategySignal(
                        symbol="AAPL",
                        position_type=PositionType.LONG,
                        signal_type=SignalType.ENTRY,
                        confidence=0.80,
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
                hypothesis="Prices will revert to their mean after extreme moves",
                assumptions=[
                    "Prices oscillate around a mean value",
                    "Extreme readings eventually correct"
                ],
                risks=[
                    "Trends can persist longer than expected",
                    "Fundamental changes may prevent reversion"
                ]
            )
            components.append(component)

        return components


class RiskParameterCalculator:
    """Calculates risk parameters for strategies."""

    def calculate(
        self,
        strategy_components: List[StrategyComponent],
        quality_criteria: dict
    ) -> RiskParameters:
        """
        Calculate risk parameters based on strategy and quality criteria.

        In production, this would consider more factors.
        """
        # Default risk parameters
        return RiskParameters(
            position_size=0.10,
            max_position_size=0.20,
            max_drawdown_limit=quality_criteria.get("max_drawdown", 0.15),
            max_correlation=0.7,
            max_sector_exposure=0.30,
            var_limit=0.05
        )


class ValidationResult(BaseModel):
    """Result of strategy validation."""
    is_valid: bool
    errors: List[str] = []
    warnings: List[str] = []


class StrategyValidator:
    """Validates strategy structure and parameters."""

    def validate(
        self,
        strategy_components: List[StrategyComponent],
        risk_parameters: RiskParameters
    ) -> ValidationResult:
        """
        Validate strategy components and risk parameters.

        Returns:
            ValidationResult with is_valid flag and any errors/warnings
        """
        errors = []
        warnings = []

        # Check that we have at least one component
        if not strategy_components:
            errors.append("No strategy components generated")

        # Check risk parameters
        if risk_parameters.position_size > risk_parameters.max_position_size:
            errors.append("Position size exceeds maximum allowed")

        if risk_parameters.max_drawdown_limit > 0.5:
            warnings.append("Max drawdown limit seems high (> 50%)")

        return ValidationResult(
            is_valid=len(errors) == 0,
            errors=errors,
            warnings=warnings
        )


class VariantGenerator:
    """Generates strategy variants with parameter variations."""

    def __init__(self, num_variants: int = 5):
        self.num_variants = num_variants

    def generate_variants(
        self,
        strategies: List[TradingStrategy],
        num_variants: int = None
    ) -> List[StrategyVariant]:
        """
        Generate variants of strategies with parameter variations.

        Args:
            strategies: List of base strategies
            num_variants: Number of variants per strategy

        Returns:
            List of strategy variants
        """
        num_variants = num_variants or self.num_variants
        variants = []

        for strategy in strategies:
            for i in range(num_variants):
                # Generate parameter variations
                stop_loss_variation = 0.02 + (i * 0.01)  # 2%, 3%, 4%, ...
                take_profit_variation = 0.10 + (i * 0.02)  # 10%, 12%, 14%, ...

                variant = StrategyVariant(
                    variant_id=f"{strategy.strategy_id}_var_{i:03d}",
                    strategy=strategy,
                    parameter_variations={
                        "stop_loss": stop_loss_variation,
                        "take_profit": take_profit_variation,
                        "position_size": 0.05 + (i * 0.01)
                    },
                    expected_behavior=f"Lower risk with stop loss at {stop_loss_variation:.0%}"
                )
                variants.append(variant)

        return variants
