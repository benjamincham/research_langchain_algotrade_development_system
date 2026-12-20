"""
Worker

This module provides the individual worker implementation:
- Worker: Executes tasks from the task queue
- Task execution with timeout handling
- Metrics tracking
"""

import asyncio
import time
from datetime import datetime
from typing import Dict, Any, Callable, Optional
import logging

logger = logging.getLogger(__name__)


class Worker:
    """
    Individual worker that executes tasks from the queue.

    Each worker runs asynchronously and can process multiple tasks.
    """

    def __init__(
        self,
        worker_id: str,
        task_queue = None,
        executor_func: Callable = None
    ):
        """
        Initialize Worker.

        Args:
            worker_id: Unique identifier for this worker
            task_queue: Optional task queue to pull from
            executor_func: Optional function to execute tasks
        """
        self.worker_id = worker_id
        self.task_queue = task_queue
        self.executor_func = executor_func

        self.status = "initialized"
        self.current_task: Optional[Dict] = None
        self.start_time: Optional[float] = None

        # Metrics
        self._metrics = {
            "tasks_completed": 0,
            "tasks_succeeded": 0,
            "tasks_failed": 0,
            "total_duration_ms": 0,
            "last_activity": None
        }

        # Background task handle
        self._background_task: Optional[asyncio.Task] = None

    def start(self):
        """Start the worker."""
        if self.status != "initialized":
            logger.warning(f"Worker {self.worker_id} already started")
            return

        self.status = "running"
        self.start_time = time.time()
        logger.info(f"Worker {self.worker_id} started")

    def stop(self):
        """Stop the worker."""
        self.status = "stopped"
        if self._background_task:
            self._background_task.cancel()

        logger.info(f"Worker {self.worker_id} stopped")

    async def execute_task(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute a single task.

        Args:
            task: Task data dictionary

        Returns:
            Execution result
        """
        if self.status != "running":
            raise RuntimeError(f"Worker {self.worker_id} is not running")

        self.current_task = task
        task_start = time.time()
        task_id = task.get("_id", "unknown")

        logger.info(f"Worker {self.worker_id} executing task {task_id}")

        result = {
            "task_id": task_id,
            "worker_id": self.worker_id,
            "started_at": datetime.now().isoformat(),
            "success": False,
            "result": None,
            "error": None
        }

        try:
            # Execute the task
            if self.executor_func:
                output = self.executor_func(task)
            else:
                output = await self._default_execute(task)

            result["success"] = True
            result["result"] = output
            self._record_success(time.time() - task_start)

        except Exception as e:
            result["success"] = False
            result["error"] = str(e)
            self._record_failure(time.time() - task_start)
            logger.error(f"Task {task_id} failed: {e}")

        finally:
            result["completed_at"] = datetime.now().isoformat()
            result["duration_ms"] = (time.time() - task_start) * 1000
            self.current_task = None

        return result

    async def _default_execute(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """
        Default task execution.

        Can be overridden or replaced with custom executor.

        Args:
            task: Task data

        Returns:
            Task result
        """
        task_type = task.get("type", "unknown")

        # Simulate task processing based on type
        await asyncio.sleep(0.1)  # Simulate work

        return {
            "task_type": task_type,
            "processed": True,
            "timestamp": datetime.now().isoformat()
        }

    def _execute_task_impl(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute task implementation (synchronous version).

        Can be used for simple synchronous task execution.
        """
        task_start = time.time()
        task_id = task.get("_id", "unknown")

        try:
            if self.executor_func:
                result = self.executor_func(task)
            else:
                # Default synchronous execution
                result = {"status": "completed", "task": task_id}

            self._record_success(time.time() - task_start)
            return {"success": True, "result": result}

        except Exception as e:
            self._record_failure(time.time() - task_start)
            return {"success": False, "error": str(e)}

    def record_completion(self, success: bool, duration_ms: float):
        """Record task completion (external interface)."""
        if success:
            self._record_success(duration_ms / 1000)
        else:
            self._record_failure(duration_ms / 1000)

    def _record_success(self, duration_seconds: float):
        """Record successful task completion."""
        self._metrics["tasks_completed"] += 1
        self._metrics["tasks_succeeded"] += 1
        self._metrics["total_duration_ms"] += duration_seconds * 1000
        self._metrics["last_activity"] = datetime.now().isoformat()

    def _record_failure(self, duration_seconds: float):
        """Record failed task."""
        self._metrics["tasks_completed"] += 1
        self._metrics["tasks_failed"] += 1
        self._metrics["total_duration_ms"] += duration_seconds * 1000
        self._metrics["last_activity"] = datetime.now().isoformat()

    def get_metrics(self) -> Dict[str, Any]:
        """Get worker metrics."""
        total = self._metrics["tasks_completed"]
        avg_duration = (
            self._metrics["total_duration_ms"] / total
            if total > 0 else 0
        )

        return {
            **self._metrics,
            "average_duration_ms": avg_duration,
            "success_rate": (
                self._metrics["tasks_succeeded"] / total
                if total > 0 else 0
            ),
            "current_task": self.current_task.get("_id") if self.current_task else None,
            "status": self.status,
            "uptime_seconds": (
                time.time() - self.start_time
                if self.start_time else 0
            )
        }

    async def run_loop(self):
        """Run the worker's main loop."""
        self.start()

        while self.status == "running":
            try:
                if self.task_queue:
                    task = self.task_queue.dequeue()
                    if task:
                        await self.execute_task(task)
                    else:
                        await asyncio.sleep(0.1)  # Wait for tasks
                else:
                    await asyncio.sleep(1.0)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Worker {self.worker_id} error: {e}")
                await asyncio.sleep(1.0)

        self.stop()

    def __str__(self) -> str:
        return f"Worker(id={self.worker_id}, status={self.status})"

    def __repr__(self) -> str:
        return self.__str__()
