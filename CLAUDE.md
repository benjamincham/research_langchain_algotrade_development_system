# CLAUDE.md - Research LangChain AlgoTrade Development System

This file provides project-specific guidance for Claude Code when working in this repository.

## Project Overview

Research LangChain AlgoTrade Development System - An AI-powered algorithmic trading research and development platform built with LangChain, LangGraph, and modern Python patterns.

## Development Commands

```bash
# Run all tests
python -m pytest

# Run specific test files
python -m pytest tests/unit/test_self_evolution.py -v
python -m pytest tests/unit/test_quality_hooks.py -v
python -m pytest tests/unit/test_hivemind.py -v

# Run with coverage
python -m pytest --cov=src --cov-report=term-missing

# Lint code
flake8 src/ tests/
black src/ tests/
isort src/ tests/
mypy src/
```

## Quality Hooks System

The project includes a comprehensive quality hooks system for code quality enforcement.

### Pre-Commit Hook Configuration

Before committing, run the pre-commit checks:

```python
from src.core.hooks import HooksManager

manager = HooksManager()
result = manager.run_pre_commit(["src/agent.py", "tests/test_agent.py"])
assert result["passed"], f"Pre-commit checks failed: {result['errors']}"
```

**Checks performed:**
- Linting (flake8, black, isort)
- Type checking (mypy)
- Secret detection (blocks API keys, passwords, private keys)

### Post-Test Hook Triggers

After running tests, hooks automatically:

1. **PostTestHook** - Processes test results:
   ```python
   from src.core.hooks import PostTestHook

   hook = PostTestHook()
   results = hook.process_results({
       "total": 100, "passed": 95, "failed": 5, "duration": 45.5
   })
   ```

2. **CoverageHook** - Enforces minimum 80% coverage:
   ```python
   from src.core.hooks import CoverageHook

   hook = CoverageHook(min_coverage=80.0)
   result = hook.check_coverage(85.0)
   assert result["passed"], f"Coverage {result['coverage']}% below threshold"
   ```

3. **QualityGateHook** - Evaluates code quality:
   ```python
   from src.core.hooks import QualityGateHook

   hook = QualityGateHook(min_score=80)
   result = hook.evaluate_code(code_string)
   assert result["passed"], f"Quality score {result['score']} below threshold"
   ```

### Coverage Enforcement Rules

- **Minimum Coverage**: 80% required
- **Coverage Check**: Runs automatically on `python -m pytest --cov`
- **Fail Behavior**: Tests will fail if coverage drops below threshold
- **Reporting**: Coverage reports saved to `./coverage_result.json`

### Quality Gate Thresholds

| Gate | Minimum Score | Description |
|------|---------------|-------------|
| Complexity | 70 | Limits cyclomatic complexity |
| Documentation | 70 | Requires docstrings |
| Style | 70 | Enforces code style |
| Overall | 80 | Combined score threshold |

## Self-Evolution System

The system includes self-learning capabilities that capture patterns from successful implementations.

### Pattern Recognition

```python
from src.core.self_evolution import PatternRecognition, SelfEvolutionHooks

# Capture a successful pattern
pr = PatternRecognition()
pr.capture_pattern(
    name="momentum_strategy",
    category="strategy_implementation",
    implementation="def momentum(): ...",
    success_metrics={"sharpe_ratio": 1.5},
    context={"market": "trending"}
)
```

### Auto-Updating Knowledge Core

After successful test runs, patterns are automatically captured:

```python
from src.core.self_evolution import SelfEvolutionHooks

hooks = SelfEvolutionHooks()
hooks.post_test_hook({
    "test_name": "test_strategy_generation",
    "success": True,
    "duration_ms": 150
})

# Update knowledge-core.md
hooks.update_knowledge_core("docs/knowledge-core.md")
```

### ADR Generation

Generate Architecture Decision Records from learned patterns:

```python
from src.core.self_evolution import PatternDrivenADRGenerator

generator = PatternDrivenADRGenerator()
adr = generator.generate_adr_from_pattern({
    "name": "new_pattern",
    "category": "agent_implementation",
    "success_rate": 0.95,
    "usage_count": 10,
    "context": {"domain": "trading"}
})

generator.export_adr(adr, "docs/adr/0008-new-pattern.md")
```

## Hivemind Infrastructure (20 Workers)

The project includes a distributed task execution system.

### Configuration

```python
from src.core.hivemind import HivemindConfig

config = HivemindConfig(
    num_workers=20,
    max_queue_size=1000,
    task_timeout=300.0,
    load_balancing_strategy="least_busy"
)
```

### Usage

```python
from src.core.hivemind import Queen, HivemindConfig

# Create queen with 20 workers
queen = Queen(num_workers=20)
queen.start()

# Submit tasks
task_id = queen.submit_task({
    "id": "research_task_1",
    "type": "market_research",
    "payload": {"tickers": ["AAPL", "MSFT"]}
})

# Distribute work to workers
distributed = queen.distribute_work()

# Check status
status = queen.get_status()
print(f"Active workers: {status['workers_active']}")
print(f"Queue size: {status['queue_size']}")

queen.stop()
```

### Load Balancing Strategies

- **round_robin**: Distributes tasks evenly across workers
- **least_busy**: Assigns to worker with fewest completed tasks
- **random**: Random worker selection

### Redis Integration

For distributed execution across multiple machines:

```python
from src.core.hivemind import TaskQueue

queue = TaskQueue(
    use_redis=True,
    redis_host="localhost",
    redis_port=6379,
    redis_key="hivemind:tasks"
)
```

## Test Organization

```
tests/
├── unit/              # Unit tests
│   ├── test_self_evolution.py
│   ├── test_quality_hooks.py
│   └── test_hivemind.py
├── integration/       # Integration tests
└── e2e/              # End-to-end tests
```

## Common Patterns

### Agent Pattern
All agents inherit from `BaseAgent` and implement async `run()` method.

### Tool Pattern
All tools inherit from `BaseTool` and implement `run()` method.

### Quality Gate Pattern
All agents pass through `QualityGate` before returning results.

## Code Style

- Follow PEP 8
- Use type hints
- Write docstrings for all public classes and methods
- Use async/await for I/O operations
- Keep functions small and focused

## Environment Variables

```
# Hivemind
HIVEMIND_WORKERS=20
HIVEMIND_QUEUE_SIZE=1000
HIVEMIND_TASK_TIMEOUT=300

# Redis
HIVEMIND_REDIS_HOST=localhost
HIVEMIND_REDIS_PORT=6379

# Logging
HIVEMIND_LOG_LEVEL=INFO
```

## Architecture

See `/docs/design/` for detailed architecture documentation.
See `/docs/adr/` for Architecture Decision Records.
