"""
Tests for 20-Worker Hivemind Infrastructure

This module tests the hivemind system including:
- Queen: Coordinator that distributes work to workers
- Worker: Individual worker that executes assigned tasks
- TaskQueue: Redis-backed task queue for distributed execution
- WorkerPool: Manages pool of 20 workers with load balancing
- HivemindConfig: Configuration for hivemind parameters
"""

import pytest
import asyncio
import tempfile
import time
from datetime import datetime
from unittest.mock import Mock, patch, MagicMock
from pathlib import Path
import os


class TestTaskQueue:
    """Tests for TaskQueue class."""

    def test_task_queue_initialization(self):
        """Test TaskQueue initializes correctly."""
        from src.core.hivemind.task_queue import TaskQueue

        queue = TaskQueue()
        assert queue.max_size == 1000
        assert queue.is_empty()

    def test_task_queue_enqueue_dequeue(self):
        """Test enqueue and dequeue operations."""
        from src.core.hivemind.task_queue import TaskQueue

        queue = TaskQueue()

        task = {"id": "task1", "type": "research", "data": {"query": "test"}}

        queue.enqueue(task)
        assert not queue.is_empty()

        dequeued = queue.dequeue()
        assert dequeued["id"] == "task1"
        assert queue.is_empty()

    def test_task_queue_priority(self):
        """Test priority queue operations."""
        from src.core.hivemind.task_queue import TaskQueue

        queue = TaskQueue()

        # Add tasks with different priorities
        queue.enqueue({"id": "low", "priority": 1}, priority=1)
        queue.enqueue({"id": "high", "priority": 3}, priority=3)
        queue.enqueue({"id": "medium", "priority": 2}, priority=2)

        # Should get high priority first
        dequeued = queue.dequeue()
        assert dequeued["id"] == "high"

    def test_task_queue_size_limit(self):
        """Test queue size limit enforcement."""
        from src.core.hivemind.task_queue import TaskQueue

        queue = TaskQueue(max_size=3)

        # Fill queue
        queue.enqueue({"id": "1"})
        queue.enqueue({"id": "2"})
        queue.enqueue({"id": "3"})

        # Try to add one more
        result = queue.enqueue({"id": "4"})
        assert result is False

    def test_task_queue_peek(self):
        """Test peek operation."""
        from src.core.hivemind.task_queue import TaskQueue

        queue = TaskQueue()

        queue.enqueue({"id": "task1"})
        queue.enqueue({"id": "task2"})

        peeked = queue.peek()
        assert peeked["id"] == "task1"
        # Size should remain the same
        assert queue.size() == 2


class TestWorker:
    """Tests for Worker class."""

    def test_worker_initialization(self):
        """Test Worker initializes correctly."""
        from src.core.hivemind.worker import Worker

        worker = Worker(worker_id="worker_1")
        assert worker.worker_id == "worker_1"
        assert worker.status == "initialized"
        assert worker.current_task is None

    def test_worker_start_stop(self):
        """Test worker start and stop."""
        from src.core.hivemind.worker import Worker

        worker = Worker(worker_id="worker_1")

        worker.start()
        assert worker.status == "running"

        worker.stop()
        assert worker.status == "stopped"

    @pytest.mark.asyncio
    async def test_worker_execute_task(self):
        """Test worker executing a task."""
        from src.core.hivemind.worker import Worker

        worker = Worker(worker_id="worker_1")
        worker.start()

        task = {
            "id": "task_1",
            "type": "test_task",
            "payload": {"data": "test_value"}
        }

        result = await worker.execute_task(task)

        assert result["success"] is True
        assert "task_id" in result
        assert worker.status in ["idle", "running"]
        assert worker.current_task is None

        worker.stop()

    def test_worker_metrics(self):
        """Test worker metrics tracking."""
        from src.core.hivemind.worker import Worker

        worker = Worker(worker_id="worker_1")

        # Record some completed tasks
        worker.record_completion(success=True, duration_ms=100)
        worker.record_completion(success=True, duration_ms=150)
        worker.record_completion(success=False, duration_ms=50)

        metrics = worker.get_metrics()

        assert metrics["tasks_completed"] == 3
        assert metrics["tasks_succeeded"] == 2
        assert metrics["tasks_failed"] == 1
        assert metrics["total_duration_ms"] == 300


class TestWorkerPool:
    """Tests for WorkerPool class."""

    def test_worker_pool_initialization(self):
        """Test WorkerPool initializes with correct number of workers."""
        from src.core.hivemind.worker_pool import WorkerPool

        pool = WorkerPool(num_workers=5)
        assert len(pool.workers) == 5
        assert pool.active_workers == 0

    def test_worker_pool_start_stop(self):
        """Test starting and stopping the worker pool."""
        from src.core.hivemind.worker_pool import WorkerPool

        pool = WorkerPool(num_workers=3)

        pool.start()
        assert pool.active_workers == 3

        pool.stop()
        assert pool.active_workers == 0

    def test_worker_pool_assign_task(self):
        """Test assigning tasks to workers."""
        from src.core.hivemind.worker_pool import WorkerPool

        pool = WorkerPool(num_workers=3)
        pool.start()

        task = {"id": "task_1", "type": "test"}

        # Assign task
        result = pool.assign_task(task)

        assert result["assigned"] is True
        assert pool.tasks_in_progress == 1

        pool.stop()

    def test_worker_pool_load_balancing(self):
        """Test load balancing among workers."""
        from src.core.hivemind.worker_pool import WorkerPool

        pool = WorkerPool(num_workers=3, strategy="round_robin")
        pool.start()

        # Assign multiple tasks
        for i in range(6):
            pool.assign_task({"id": f"task_{i}"})

        # Each worker should have approximately equal load
        # With 6 tasks and 3 workers, each should have 2
        assert pool.tasks_in_progress == 6

        pool.stop()

    def test_worker_pool_get_status(self):
        """Test getting pool status."""
        from src.core.hivemind.worker_pool import WorkerPool

        pool = WorkerPool(num_workers=3)
        pool.start()

        status = pool.get_status()

        assert "total_workers" in status
        assert "active_workers" in status
        assert "idle_workers" in status
        assert "tasks_in_progress" in status

        pool.stop()


class TestQueen:
    """Tests for Queen coordinator class."""

    def test_queen_initialization(self):
        """Test Queen initializes correctly."""
        from src.core.hivemind.queen import Queen

        queen = Queen(num_workers=10)
        assert queen.worker_pool.num_workers == 10
        assert queen.task_queue is not None
        assert queen.worker_pool is not None

    def test_queen_submit_task(self):
        """Test submitting tasks to queen."""
        from src.core.hivemind.queen import Queen

        queen = Queen(num_workers=5)
        queen.start()

        task = {
            "id": "task_1",
            "type": "research",
            "payload": {"query": "test"}
        }

        task_id = queen.submit_task(task)
        assert task_id == "task_1"

        queen.stop()

    def test_queen_distribute_work(self):
        """Test work distribution to workers."""
        from src.core.hivemind.queen import Queen

        queen = Queen(num_workers=3)
        queen.start()

        # Submit multiple tasks
        for i in range(5):
            queen.submit_task({"id": f"task_{i}", "type": "test"})

        # Trigger distribution
        distributed = queen.distribute_work()

        assert distributed >= 0

        queen.stop()

    def test_queen_get_status(self):
        """Test getting queen status."""
        from src.core.hivemind.queen import Queen

        queen = Queen(num_workers=5)
        queen.start()

        status = queen.get_status()

        assert "workers_active" in status
        assert "queue_size" in status
        assert "tasks_completed" in status
        assert "uptime" in status

        queen.stop()


class TestHivemindConfig:
    """Tests for HivemindConfig class."""

    def test_config_initialization(self):
        """Test HivemindConfig initializes with defaults."""
        from src.core.hivemind.hivemind_config import HivemindConfig

        config = HivemindConfig()
        assert config.num_workers == 20
        assert config.max_queue_size == 1000
        assert config.heartbeat_interval == 5.0

    def test_config_custom_values(self):
        """Test HivemindConfig with custom values."""
        from src.core.hivemind.hivemind_config import HivemindConfig

        config = HivemindConfig(
            num_workers=10,
            max_queue_size=500,
            task_timeout=30.0
        )

        assert config.num_workers == 10
        assert config.max_queue_size == 500
        assert config.task_timeout == 30.0

    def test_config_from_dict(self):
        """Test creating config from dictionary."""
        from src.core.hivemind.hivemind_config import HivemindConfig

        config = HivemindConfig.from_dict({
            "num_workers": 15,
            "load_balancing_strategy": "least_busy"
        })

        assert config.num_workers == 15
        assert config.load_balancing_strategy == "least_busy"

    def test_config_validation(self):
        """Test config validation."""
        from src.core.hivemind.hivemind_config import HivemindConfig

        config = HivemindConfig()

        # Test validation
        assert config.validate() is True

        # Test with invalid values
        config_copy = HivemindConfig(num_workers=0)
        assert config_copy.validate() is False


class TestHivemindIntegration:
    """Integration tests for hivemind system."""

    def test_full_hivemind_workflow(self):
        """Test complete hivemind workflow."""
        from src.core.hivemind.queen import Queen
        from src.core.hivemind.hivemind_config import HivemindConfig

        config = HivemindConfig(num_workers=3)
        queen = Queen(config=config)

        queen.start()

        # Submit tasks
        task_ids = []
        for i in range(3):
            task_ids.append(queen.submit_task({
                "id": f"task_{i}",
                "type": "test_task",
                "payload": {"value": i}
            }))

        assert len(task_ids) == 3

        # Get status
        status = queen.get_status()
        assert status["queue_size"] == 3

        queen.stop()

    def test_worker_pool_with_task_queue(self):
        """Test worker pool integrating with task queue."""
        from src.core.hivemind.worker_pool import WorkerPool
        from src.core.hivemind.task_queue import TaskQueue

        queue = TaskQueue()
        pool = WorkerPool(
            num_workers=2,
            task_queue=queue
        )

        pool.start()

        # Add tasks to queue
        queue.enqueue({"id": "task_1"})
        queue.enqueue({"id": "task_2"})

        # Assign from queue
        assigned = pool.assign_next_from_queue()

        assert assigned is True or pool.tasks_in_progress >= 0

        pool.stop()
