# ADR 0009: Quality Hooks System

## Status

PROPOSED

## Context

The system needs quality enforcement at multiple points in the development workflow:
- Before commits (linting, type checking, secret detection)
- After tests (coverage, metrics)
- Coverage enforcement (80% minimum)
- Code quality evaluation

## Decision

Implement a hooks system with four components:

### PreCommitHook
- Runs flake8, black, isort for linting
- Runs mypy for type checking
- Detects secrets (API keys, passwords, private keys)
- Blocks commits if checks fail

### PostTestHook
- Processes test results
- Updates coverage reports
- Logs test metrics
- Generates test summaries

### CoverageHook
- Enforces minimum 80% coverage
- Collects coverage data
- Generates coverage reports
- Fails builds below threshold

### QualityGateHook
- Evaluates complexity (AST-based)
- Checks documentation coverage
- Validates code style
- Calculates overall quality score

## Decision Driver

- Automated quality enforcement ensures consistency
- Prevents low-quality code from entering repository
- Coverage requirements prevent test debt
- Quality gates provide objective standards

## Consequences

**Positive:**
- Consistent code quality across the codebase
- Automated enforcement reduces manual review
- Coverage requirements improve test coverage
- Secret detection prevents credential leaks

**Negative:**
- Adds overhead to development workflow
- May block commits that are technically correct but don't meet style
- Requires maintenance of hook configurations

## Implementation

```python
from src.core.hooks import HooksManager

# Run pre-commit checks
manager = HooksManager()
result = manager.run_pre_commit(["src/agent.py"])
assert result["passed"], f"Checks failed: {result['errors']}"

# Check coverage
from src.core.hooks import CoverageHook
hook = CoverageHook(min_coverage=80.0)
result = hook.check_coverage(85.0)
assert result["passed"]

# Evaluate quality
from src.core.hooks import QualityGateHook
qgate = QualityGateHook(min_score=80)
result = qgate.evaluate_code(code_string)
assert result["passed"]
```

## Configuration

```python
PreCommitHook(
    linting_enabled=True,
    type_checking_enabled=True,
    secret_detection_enabled=True
)

CoverageHook(
    min_coverage=80.0,
    fail_on_coverage=True
)

QualityGateHook(
    min_score=80,
    gates=["complexity", "coverage", "documentation", "style"]
)
```

## References

- [Hooks Implementation](../../../../src/core/hooks/)
- [Tests](../../../../tests/unit/test_quality_hooks.py)
- [CLAUDE.md Hook Documentation](../../../../CLAUDE.md)
