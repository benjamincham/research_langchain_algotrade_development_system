# ADR 0010: 20-Worker Hivemind Infrastructure

## Status

PROPOSED

## Context

The system needs distributed task execution for:
- Parallel research tasks
- Multiple strategy backtests
- Distributed execution across workers
- Load balancing for scalability

## Decision

Implement a hivemind infrastructure with five components:

### HivemindConfig
- Centralized configuration management
- Environment variable support
- Validation and defaults

### TaskQueue
- Priority-based task queue (1=low, 2=medium, 3=high)
- In-memory or Redis-backed
- Size limits and FIFO ordering within priority

### Worker
- Individual task executor
- Async task processing
- Metrics tracking (success/fail rates, duration)
- Health monitoring

### WorkerPool
- Manages pool of workers (default 20)
- Load balancing strategies:
  - round_robin: Even distribution
  - least_busy: Assign to least loaded worker
  - random: Random selection
- Worker scaling support

### Queen
- Central coordinator
- Task submission and distribution
- Status monitoring
- Task lifecycle management

## Decision Driver

- 20 workers enable parallel execution of independent tasks
- Load balancing optimizes resource utilization
- Redis support enables distributed execution
- Priority queue ensures critical tasks run first

## Consequences

**Positive:**
- Parallel execution speeds up research and backtesting
- Distributed architecture scales horizontally
- Priority support ensures critical tasks complete first
- Load balancing prevents worker overload

**Negative:**
- Adds infrastructure complexity
- Requires Redis for distributed mode
- Task affinity may be lost in distributed execution
- Debugging distributed tasks is harder

## Implementation

```python
from src.core.hivemind import Queen, HivemindConfig

# Create queen with 20 workers
config = HivemindConfig(num_workers=20)
queen = Queen(config=config)
queen.start()

# Submit tasks
task_id = queen.submit_task({
    "id": "research_1",
    "type": "market_research",
    "payload": {"tickers": ["AAPL", "MSFT"]}
}, priority=3)

# Distribute to workers
queen.distribute_work()

# Monitor status
status = queen.get_status()
print(f"Active workers: {status['workers_active']}")
print(f"Queue size: {status['queue_size']}")

queen.stop()
```

## Load Balancing Configuration

```python
from src.core.hivemind import WorkerPool

pool = WorkerPool(
    num_workers=20,
    strategy="least_busy",  # or "round_robin", "random"
    task_queue=queue
)
```

## Redis Integration

For multi-machine deployment:

```python
from src.core.hivemind import TaskQueue

queue = TaskQueue(
    use_redis=True,
    redis_host="redis.example.com",
    redis_port=6379,
    redis_key="hivemind:tasks"
)
```

## References

- [Hivemind Implementation](../../../../src/core/hivemind/)
- [Tests](../../../../tests/unit/test_hivemind.py)
- [CLAUDE.md Hivemind Documentation](../../../../CLAUDE.md)
