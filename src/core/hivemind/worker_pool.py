"""
Worker Pool

This module manages a pool of workers with load balancing:
- WorkerPool: Manages multiple workers
- Load balancing strategies (round_robin, least_busy, random)
- Worker health monitoring
"""

import asyncio
import random
import time
from typing import Dict, Any, List, Optional
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


class WorkerPool:
    """
    Manages a pool of workers with load balancing.

    Provides efficient task distribution across multiple workers.
    """

    def __init__(
        self,
        num_workers: int = 10,
        strategy: str = "round_robin",
        task_queue = None,
        worker_kwargs: Dict = None
    ):
        """
        Initialize WorkerPool.

        Args:
            num_workers: Number of workers to create
            strategy: Load balancing strategy ("round_robin", "least_busy", "random")
            task_queue: Optional shared task queue
            worker_kwargs: Additional arguments for workers
        """
        self.num_workers = num_workers
        self.strategy = strategy
        self.task_queue = task_queue
        self.worker_kwargs = worker_kwargs or {}

        self.workers: List = []
        self.active_workers = 0
        self.tasks_in_progress = 0
        self._round_robin_index = 0

        # Initialize workers
        self._create_workers()

    def _create_workers(self):
        """Create worker instances."""
        for i in range(self.num_workers):
            worker_id = f"worker_{i+1:03d}"
            worker = self._worker_class(
                worker_id=worker_id,
                task_queue=self.task_queue,
                **self.worker_kwargs
            )
            self.workers.append(worker)

        logger.info(f"Created {self.num_workers} workers")

    def _worker_class(self, **kwargs):
        """Get worker class (allows for testing with mocks)."""
        from src.core.hivemind.worker import Worker
        return Worker(**kwargs)

    def start(self):
        """Start all workers in the pool."""
        for worker in self.workers:
            worker.start()
            self.active_workers += 1

        logger.info(f"Started {self.active_workers} workers")

    def stop(self):
        """Stop all workers."""
        for worker in self.workers:
            worker.stop()

        self.active_workers = 0
        logger.info("Stopped all workers")

    def assign_task(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """
        Assign a task to an appropriate worker.

        Args:
            task: Task to assign

        Returns:
            Assignment result with worker_id
        """
        if self.active_workers == 0:
            return {"assigned": False, "reason": "no_active_workers"}

        worker = self._select_worker()

        if worker is None:
            return {"assigned": False, "reason": "no_available_worker"}

        self.tasks_in_progress += 1

        # Store task on worker for async execution
        worker.current_task = task
        task["_assigned_to"] = worker.worker_id

        logger.debug(f"Assigned task {task.get('_id')} to {worker.worker_id}")

        return {
            "assigned": True,
            "worker_id": worker.worker_id,
            "task_id": task.get("_id")
        }

    def assign_next_from_queue(self) -> bool:
        """
        Assign next task from queue to an available worker.

        Returns:
            True if task was assigned, False otherwise
        """
        if not self.task_queue or self.tasks_in_progress >= self.num_workers:
            return False

        task = self.task_queue.dequeue()
        if not task:
            return False

        result = self.assign_task(task)
        return result["assigned"]

    def _select_worker(self) -> Optional:
        """
        Select a worker based on load balancing strategy.

        Returns:
            Selected worker or None if no workers available
        """
        available_workers = [w for w in self.workers if w.status in ["idle", "running"]]

        if not available_workers:
            return None

        if self.strategy == "round_robin":
            return self._round_robin_select(available_workers)
        elif self.strategy == "least_busy":
            return self._least_busy_select(available_workers)
        elif self.strategy == "random":
            return random.choice(available_workers)
        else:
            return available_workers[0]

    def _round_robin_select(self, workers: List) -> object:
        """Select worker using round-robin strategy."""
        worker = workers[self._round_robin_index % len(workers)]
        self._round_robin_index += 1
        return worker

    def _least_busy_select(self, workers: List) -> object:
        """Select worker with least load."""
        return min(workers, key=lambda w: w.get_metrics().get("tasks_completed", 0))

    def complete_task(self, worker_id: str, success: bool, duration_ms: float):
        """
        Mark a task as completed.

        Args:
            worker_id: ID of the worker
            success: Whether task succeeded
            duration_ms: Task duration in milliseconds
        """
        self.tasks_in_progress = max(0, self.tasks_in_progress - 1)

        worker = self.get_worker(worker_id)
        if worker:
            worker.record_completion(success, duration_ms)

    def get_worker(self, worker_id: str) -> Optional[object]:
        """Get worker by ID."""
        for worker in self.workers:
            if worker.worker_id == worker_id:
                return worker
        return None

    def get_status(self) -> Dict[str, Any]:
        """Get pool status."""
        metrics = {
            w.worker_id: w.get_metrics() for w in self.workers
        }

        idle_count = sum(1 for w in self.workers if w.status == "idle")
        running_count = sum(1 for w in self.workers if w.status == "running")

        total_completed = sum(m.get("tasks_completed", 0) for m in metrics.values())
        total_failed = sum(m.get("tasks_failed", 0) for m in metrics.values())

        return {
            "total_workers": self.num_workers,
            "active_workers": self.active_workers,
            "idle_workers": idle_count,
            "running_workers": running_count,
            "tasks_in_progress": self.tasks_in_progress,
            "total_tasks_completed": total_completed,
            "total_tasks_failed": total_failed,
            "worker_metrics": metrics,
            "strategy": self.strategy,
            "timestamp": datetime.now().isoformat()
        }

    def get_load(self) -> Dict[str, Any]:
        """Get current load distribution."""
        loads = []
        for worker in self.workers:
            metrics = worker.get_metrics()
            loads.append({
                "worker_id": worker.worker_id,
                "status": worker.status,
                "tasks_completed": metrics.get("tasks_completed", 0),
                "current_load": 1 if worker.current_task else 0
            })

        return {
            "workers": loads,
            "total_load": sum(l["current_load"] for l in loads),
            "load_distribution": {
                "idle": sum(1 for l in loads if l["current_load"] == 0),
                "busy": sum(1 for l in loads if l["current_load"] == 1)
            }
        }

    def scale_workers(self, new_count: int):
        """
        Scale the number of workers.

        Args:
            new_count: New number of workers
        """
        if new_count < 1:
            raise ValueError("Worker count must be at least 1")

        if new_count > self.num_workers:
            # Add workers
            for i in range(self.num_workers, new_count):
                worker_id = f"worker_{i+1:03d}"
                worker = self._worker_class(
                    worker_id=worker_id,
                    task_queue=self.task_queue,
                    **self.worker_kwargs
                )
                worker.start()
                self.workers.append(worker)

        elif new_count < self.num_workers:
            # Remove workers
            workers_to_remove = self.workers[new_count:]
            for worker in workers_to_remove:
                worker.stop()
            self.workers = self.workers[:new_count]

        self.num_workers = new_count
        logger.info(f"Scaled worker pool to {new_count} workers")

    def __str__(self) -> str:
        return (f"WorkerPool(workers={self.num_workers}, "
                f"active={self.active_workers}, "
                f"tasks={self.tasks_in_progress}, "
                f"strategy={self.strategy})")

    def __repr__(self) -> str:
        return self.__str__()
