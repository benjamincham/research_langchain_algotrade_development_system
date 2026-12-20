# ADR 0008: Self-Evolution Hooks (Pattern Recognition System)

## Status

PROPOSED

## Context

The system needs to learn from successful implementations and capture patterns for reuse. This enables:
- Automatic pattern discovery from successful code
- Knowledge preservation across sessions
- ADR generation from learned patterns

## Decision

Implement a self-evolution system with three components:

### PatternRecognition
- Captures successful implementation patterns
- Tracks success rates across uses
- Supports context-based pattern matching
- Exports/imports knowledge base

### SelfEvolutionHooks
- post_test_hook: Captures test patterns
- post_commit_hook: Captures implementation patterns
- post_deployment_hook: Captures deployment patterns
- Auto-updates knowledge-core.md

### PatternDrivenADRGenerator
- Generates ADRs from learned patterns
- Templates for different pattern types
- Learns from lessons and failures

## Decision Driver

- Pattern success rate tracking improves code quality
- Automated knowledge capture reduces manual documentation
- ADR generation ensures architectural decisions are recorded

## Consequences

**Positive:**
- Patterns are automatically captured and preserved
- High-success patterns can be recommended
- Knowledge-core.md stays up-to-date
- ADRs are generated from actual implementations

**Negative:**
- Adds complexity to the system
- Requires storage for pattern knowledge base
- May capture low-quality patterns initially

## Implementation

```python
from src.core.self_evolution import PatternRecognition, SelfEvolutionHooks

# Capture patterns
pr = PatternRecognition()
pr.capture_pattern(
    name="momentum_strategy",
    category="strategy_implementation",
    implementation="...",
    success_metrics={"sharpe_ratio": 1.5},
    context={"market": "trending"}
)

# Auto-update knowledge
hooks = SelfEvolutionHooks()
hooks.update_knowledge_core("docs/knowledge-core.md")
```

## Pattern Categories

- agent_implementation
- tool_implementation
- strategy_pattern
- deployment_pattern
- test_pattern

## References

- [Self-Evolution Implementation](../../../../src/core/self_evolution.py)
- [Tests](../../../../tests/unit/test_self_evolution.py)
