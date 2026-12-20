"""
Queen

This module provides the queen coordinator:
- Queen: Distributes work to workers
- Work distribution and monitoring
- Task lifecycle management
"""

import asyncio
import time
from datetime import datetime
from typing import Dict, Any, List, Optional
import logging

logger = logging.getLogger(__name__)


class Queen:
    """
    Queen coordinator that distributes work to workers.

    Acts as the central point for task submission and worker management.
    """

    def __init__(
        self,
        num_workers: int = 20,
        config = None,
        task_queue = None,
        worker_pool = None
    ):
        """
        Initialize Queen.

        Args:
            num_workers: Number of workers to create
            config: Optional HivemindConfig
            task_queue: Optional task queue
            worker_pool: Optional worker pool
        """
        self.config = config
        self.start_time: Optional[float] = None

        # Initialize or use provided components
        if task_queue:
            self.task_queue = task_queue
        else:
            from src.core.hivemind.task_queue import TaskQueue
            self.task_queue = TaskQueue()

        if worker_pool:
            self.worker_pool = worker_pool
        else:
            from src.core.hivemind.worker_pool import WorkerPool
            self.worker_pool = WorkerPool(
                num_workers=num_workers,
                task_queue=self.task_queue
            )

        # Task tracking
        self._tasks: Dict[str, Dict] = {}
        self._task_results: Dict[str, Dict] = {}
        self._is_running = False

        logger.info(f"Queen initialized with {num_workers} workers")

    def start(self):
        """Start the queen and all workers."""
        if self._is_running:
            logger.warning("Queen is already running")
            return

        self.start_time = time.time()
        self._is_running = True
        self.worker_pool.start()

        logger.info("Queen started")

    def stop(self):
        """Stop the queen and all workers."""
        self._is_running = False
        self.worker_pool.stop()

        logger.info("Queen stopped")

    def submit_task(
        self,
        task: Dict[str, Any],
        priority: int = 2
    ) -> str:
        """
        Submit a task for execution.

        Args:
            task: Task data dictionary
            priority: Task priority (1=low, 2=medium, 3=high)

        Returns:
            Task ID
        """
        task_id = task.get("id", f"task_{len(self._tasks)}")
        task["_id"] = task_id
        task["_status"] = "pending"
        task["_submitted_at"] = datetime.now().isoformat()

        self._tasks[task_id] = task

        self.task_queue.enqueue(task, priority=priority)

        logger.info(f"Submitted task {task_id} with priority {priority}")
        return task_id

    def submit_tasks(
        self,
        tasks: List[Dict[str, Any]],
        priority: int = 2
    ) -> List[str]:
        """
        Submit multiple tasks.

        Args:
            tasks: List of task data dictionaries
            priority: Default priority for all tasks

        Returns:
            List of task IDs
        """
        task_ids = []
        for task in tasks:
            task_ids.append(self.submit_task(task, priority))
        return task_ids

    def distribute_work(self) -> int:
        """
        Distribute pending tasks to available workers.

        Returns:
            Number of tasks distributed
        """
        if not self._is_running:
            logger.warning("Queen is not running")
            return 0

        distributed = 0

        while self.task_queue.size() > 0 and distributed < self.worker_pool.num_workers:
            task = self.task_queue.dequeue()
            if not task:
                break

            result = self.worker_pool.assign_task(task)

            if result["assigned"]:
                task_id = task.get("_id")
                self._tasks[task_id]["_status"] = "assigned"
                self._tasks[task_id]["_assigned_to"] = result["worker_id"]
                distributed += 1
            else:
                # Put task back
                self.task_queue.enqueue(task, priority=task.get("_priority", 2))
                break

        return distributed

    def get_task_status(self, task_id: str) -> Optional[Dict[str, Any]]:
        """Get status of a specific task."""
        return self._tasks.get(task_id)

    def get_all_task_status(self) -> Dict[str, str]:
        """Get status of all tasks."""
        return {
            task_id: task.get("_status", "unknown")
            for task_id, task in self._tasks.items()
        }

    def wait_for_completion(
        self,
        task_ids: List[str] = None,
        timeout: float = None
    ) -> Dict[str, Any]:
        """
        Wait for tasks to complete.

        Args:
            task_ids: List of task IDs to wait for (None = all)
            timeout: Maximum time to wait in seconds

        Returns:
            Completion status
        """
        target_ids = task_ids or list(self._tasks.keys())
        start_time = time.time()

        while True:
            all_complete = True
            for task_id in target_ids:
                task = self._tasks.get(task_id, {})
                if task.get("_status") not in ["completed", "failed"]:
                    all_complete = False
                    break

            if all_complete:
                return {"complete": True, "task_count": len(target_ids)}

            if timeout and (time.time() - start_time) > timeout:
                return {
                    "complete": False,
                    "reason": "timeout",
                    "elapsed": time.time() - start_time
                }

            time.sleep(0.1)

    def complete_task(
        self,
        task_id: str,
        result: Dict[str, Any]
    ) -> bool:
        """
        Mark a task as complete.

        Args:
            task_id: Task ID
            result: Task execution result

        Returns:
            True if task was found and updated
        """
        if task_id not in self._tasks:
            return False

        self._tasks[task_id]["_status"] = "completed"
        self._tasks[task_id]["_completed_at"] = datetime.now().isoformat()
        self._task_results[task_id] = result

        self.worker_pool.complete_task(
            worker_id=self._tasks[task_id].get("_assigned_to"),
            success=result.get("success", False),
            duration_ms=result.get("duration_ms", 0)
        )

        logger.info(f"Task {task_id} completed with success={result.get('success')}")
        return True

    def fail_task(self, task_id: str, error: str):
        """
        Mark a task as failed.

        Args:
            task_id: Task ID
            error: Error message
        """
        if task_id not in self._tasks:
            return

        self._tasks[task_id]["_status"] = "failed"
        self._tasks[task_id]["_error"] = error
        self._tasks[task_id]["_failed_at"] = datetime.now().isoformat()

        self.worker_pool.complete_task(
            worker_id=self._tasks[task_id].get("_assigned_to"),
            success=False,
            duration_ms=0
        )

        logger.error(f"Task {task_id} failed: {error}")

    def get_status(self) -> Dict[str, Any]:
        """Get queen status."""
        uptime = time.time() - self.start_time if self.start_time else 0

        completed = sum(1 for t in self._tasks.values() if t.get("_status") == "completed")
        failed = sum(1 for t in self._tasks.values() if t.get("_status") == "failed")
        pending = sum(1 for t in self._tasks.values() if t.get("_status") == "pending")
        assigned = sum(1 for t in self._tasks.values() if t.get("_status") == "assigned")

        return {
            "is_running": self._is_running,
            "workers_active": self.worker_pool.active_workers,
            "workers_total": self.worker_pool.num_workers,
            "queue_size": self.task_queue.size(),
            "tasks_total": len(self._tasks),
            "tasks_completed": completed,
            "tasks_failed": failed,
            "tasks_pending": pending,
            "tasks_in_progress": assigned,
            "uptime": uptime,
            "timestamp": datetime.now().isoformat()
        }

    def get_metrics(self) -> Dict[str, Any]:
        """Get detailed metrics."""
        pool_status = self.worker_pool.get_status()

        return {
            "queen": self.get_status(),
            "worker_pool": pool_status,
            "task_distribution": {
                "completed": pool_status.get("total_tasks_completed", 0),
                "failed": pool_status.get("total_tasks_failed", 0)
            }
        }

    def run_distributor(self):
        """Run the work distributor loop."""
        while self._is_running:
            try:
                self.distribute_work()
                time.sleep(0.1)
            except Exception as e:
                logger.error(f"Distributor error: {e}")
                time.sleep(1.0)

    def __str__(self) -> str:
        status = self.get_status()
        return (f"Queen(workers={status['workers_active']}/{status['workers_total']}, "
                f"queue={status['queue_size']}, "
                f"tasks={status['tasks_total']})")
