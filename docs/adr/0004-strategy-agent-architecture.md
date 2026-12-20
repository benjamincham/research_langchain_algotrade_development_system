# ADR-004: StrategyAgent Architecture

**Date:** 2026-01-20
**Status:** PROPOSED
**Author:** Chief Architect (Queen Coordinator)

## Context

The Research LangChain AlgoTrade Development System has completed Phases 1-4, establishing:
- Core infrastructure (LLM routing, error handling, configuration)
- Memory system (ChromaDB, lineage tracking, research findings)
- Tool registry (FinancialDataTool, NewsScraperTool, ValidationAgent)

Phase 5 requires implementing the **StrategyAgent** - a Tier 1 Leader agent responsible for generating trading strategies from research findings.

## Decision

Implement StrategyAgent with the following architecture:

### Agent Structure

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         STRATEGYAGENT                                    │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  Inputs:                                                                │
│  ├── ResearchFindings (from ResearchAgent)                              │
│  ├── QualityCriteria (user-defined passing thresholds)                  │
│  ├── MarketRegime (optional, from memory)                               │
│  └── IterationContext (for feedback loops)                              │
│                                                                         │
│  Outputs:                                                               │
│  ├── TradingStrategy (generated strategy)                               │
│  ├── StrategyVariants (multiple variants for backtesting)               │
│  └── StrategyMetadata (rationale, assumptions, risks)                   │
│                                                                         │
│  Sub-components:                                                         │
│  ├── StrategyGenerator (LLM-based strategy code generation)             │
│  ├── RiskParameterCalculator (calculates risk metrics)                  │
│  ├── StrategyValidator (validates strategy structure)                   │
│  └── VariantGenerator (creates N variants for testing)                  │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

### Core Schemas

```python
from pydantic import BaseModel, Field
from typing import List, Optional, Literal
from datetime import datetime
from enum import Enum


class PositionType(str, Enum):
    LONG = "long"
    SHORT = "short"
    NEUTRAL = "neutral"


class SignalType(str, Enum):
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
```

### Agent Class Structure

```python
from src.core.base_agent import BaseAgent
from src.tools.tool_registry import ToolRegistry


class StrategyAgent(BaseAgent):
    """Agent responsible for generating trading strategies from research findings."""

    def __init__(
        self,
        llm,
        memory_manager,
        tool_registry: ToolRegistry,
        num_variants: int = 5
    ):
        super().__init__(llm=llm, tool_registry=tool_registry)
        self.memory_manager = memory_manager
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
        # Step 1: Retrieve research findings
        research_findings = await self.memory_manager.retrieve_research(
            request.research_findings_id
        )

        # Step 2: Generate strategy components using LLM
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

        # Step 7: Store in memory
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

    def _generate_strategy_id(self) -> str:
        """Generate unique strategy ID."""
        import uuid
        return f"strat_{uuid.uuid4().hex[:12]}"
```

### Integration Points

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         INTEGRATION POINTS                               │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  Upstream (Inputs):                                                     │
│  ├── ResearchAgent.research_findings_id → StrategyAgent                 │
│  └── User config → QualityCriteria                                      │
│                                                                         │
│  Downstream (Outputs):                                                  │
│  ├── StrategyAgent.strategies → BacktestAgent                           │
│  └── StrategyAgent.variants → Parallel Backtest Node                    │
│                                                                         │
│  Side Effects:                                                          │
│  └── Stores generated strategies in StrategyLibrary (memory)            │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

## Consequences

### Positive
- Clear separation of concerns (generation, validation, variant creation)
- Type-safe schemas using Pydantic
- Compatible with existing BaseAgent class
- Supports feedback loops for iterative refinement
- Stores lineage for future reference

### Negative
- Additional complexity from variant generation
- Requires careful handling of LLM code generation

## Alternatives Considered

### Alternative 1: Simple Strategy Generator
- **Pros**: Simpler implementation
- **Cons**: Less flexibility, no variant support

### Alternative 2: LLM-only Strategy Generation
- **Pros**: Maximum flexibility
- **Cons**: Unreliable, no validation, poor quality

## Implementation Plan

| Step | Task | TDD Test File |
|------|------|---------------|
| 1 | Create schemas | test_strategy_agent_schemas.py |
| 2 | Implement StrategyGenerator | test_strategy_generator.py |
| 3 | Implement RiskParameterCalculator | test_risk_parameters.py |
| 4 | Implement StrategyValidator | test_strategy_validator.py |
| 5 | Implement VariantGenerator | test_variant_generator.py |
| 6 | Implement StrategyAgent class | test_strategy_agent.py |
| 7 | Integration tests | test_strategy_agent_integration.py |

## References

- Phase 5 Completion Plan: docs/PHASE_5_EXECUTION_PLAN.md
- Quality Gate Design: docs/design/QUALITY_GATES.md
- LangGraph Workflow: docs/design/LANGGRAPH_WORKFLOW_GUIDE.md
