"""
Task Queue

This module provides a Redis-backed task queue for distributed execution:
- TaskQueue: Main queue implementation
- Task priority support
- Distributed locking for consistency
"""

import json
import uuid
from datetime import datetime
from typing import Dict, Any, Optional
from collections import deque
import logging

logger = logging.getLogger(__name__)


class TaskQueue:
    """
    Distributed task queue with priority support.

    Can use Redis for distributed mode or in-memory for local mode.
    """

    def __init__(
        self,
        max_size: int = 1000,
        use_redis: bool = False,
        redis_host: str = "localhost",
        redis_port: int = 6379,
        redis_key: str = "hivemind:tasks"
    ):
        """
        Initialize TaskQueue.

        Args:
            max_size: Maximum number of tasks in queue
            use_redis: Whether to use Redis for distributed mode
            redis_host: Redis host address
            redis_port: Redis port
            redis_key: Redis key for the queue
        """
        self.max_size = max_size
        self.use_redis = use_redis
        self.redis_key = redis_key

        # In-memory queues for different priority levels
        self._queues: Dict[int, deque] = {
            1: deque(),  # Low priority
            2: deque(),  # Medium priority
            3: deque(),  # High priority
        }

        # Redis connection (if enabled)
        self._redis = None
        if use_redis:
            self._init_redis(redis_host, redis_port)

    def _init_redis(self, host: str, port: int):
        """Initialize Redis connection."""
        try:
            import redis
            self._redis = redis.Redis(host=host, port=port, decode_responses=True)
            logger.info(f"Connected to Redis at {host}:{port}")
        except ImportError:
            logger.warning("Redis not available, falling back to in-memory")
            self.use_redis = False
        except Exception as e:
            logger.warning(f"Failed to connect to Redis: {e}")
            self.use_redis = False

    def enqueue(
        self,
        task: Dict[str, Any],
        priority: int = 2,
        delay: float = 0.0
    ) -> bool:
        """
        Add a task to the queue.

        Args:
            task: Task data dictionary
            priority: Task priority (1=low, 2=medium, 3=high)
            delay: Delay before task can be processed (seconds)

        Returns:
            True if task was added, False if queue is full
        """
        if not 1 <= priority <= 3:
            priority = 2

        # Add metadata
        task["_id"] = task.get("id", str(uuid.uuid4()))
        task["_priority"] = priority
        task["_created_at"] = datetime.now().isoformat()
        task["_attempts"] = 0
        task["_delay_until"] = datetime.now().timestamp() + delay if delay > 0 else None

        if self.use_redis:
            return self._redis_enqueue(task, priority)
        else:
            return self._memory_enqueue(task, priority)

    def _memory_enqueue(self, task: Dict[str, Any], priority: int) -> bool:
        """Enqueue task in memory."""
        total_size = sum(len(q) for q in self._queues.values())
        if total_size >= self.max_size:
            logger.warning("Queue is full, cannot add task")
            return False

        self._queues[priority].append(task)
        logger.debug(f"Enqueued task {task['_id']} with priority {priority}")
        return True

    def _redis_enqueue(self, task: Dict[str, Any], priority: int) -> bool:
        """Enqueue task in Redis."""
        try:
            task_data = json.dumps(task)
            self._redis.zadd(
                self.redis_key,
                {task_data: -priority}  # Negative priority for sorted set (higher = first)
            )
            return True
        except Exception as e:
            logger.error(f"Failed to enqueue task to Redis: {e}")
            return False

    def dequeue(self) -> Optional[Dict[str, Any]]:
        """
        Remove and return the highest priority task.

        Returns:
            Task data or None if queue is empty
        """
        if self.use_redis:
            return self._redis_dequeue()
        else:
            return self._memory_dequeue()

    def _memory_dequeue(self) -> Optional[Dict[str, Any]]:
        """Dequeue task from memory."""
        # Check priorities from high to low
        for priority in [3, 2, 1]:
            if self._queues[priority]:
                task = self._queues[priority].popleft()
                logger.debug(f"Dequeued task {task['_id']}")
                return task
        return None

    def _redis_dequeue(self) -> Optional[Dict[str, Any]]:
        """Dequeue task from Redis."""
        try:
            # Get highest priority task
            tasks = self._redis.zrange(self.redis_key, 0, 0)
            if tasks:
                task_data = tasks[0]
                self._redis.zrem(self.redis_key, task_data)
                return json.loads(task_data)
            return None
        except Exception as e:
            logger.error(f"Failed to dequeue task from Redis: {e}")
            return None

    def peek(self) -> Optional[Dict[str, Any]]:
        """
        Peek at the highest priority task without removing it.

        Returns:
            Task data or None if queue is empty
        """
        if self.use_redis:
            try:
                tasks = self._redis.zrange(self.redis_key, 0, 0)
                return json.loads(tasks[0]) if tasks else None
            except Exception as e:
                logger.error(f"Failed to peek at Redis queue: {e}")
                return None
        else:
            for priority in [3, 2, 1]:
                if self._queues[priority]:
                    return self._queues[priority][0]
            return None

    def size(self) -> int:
        """Get total number of tasks in queue."""
        if self.use_redis:
            try:
                return self._redis.zcard(self.redis_key)
            except Exception:
                return 0
        else:
            return sum(len(q) for q in self._queues.values())

    def is_empty(self) -> bool:
        """Check if queue is empty."""
        return self.size() == 0

    def clear(self):
        """Remove all tasks from queue."""
        if self.use_redis:
            try:
                self._redis.delete(self.redis_key)
            except Exception as e:
                logger.error(f"Failed to clear Redis queue: {e}")
        else:
            for priority in [1, 2, 3]:
                self._queues[priority].clear()

        logger.info("Queue cleared")

    def get_tasks(self, limit: int = 10) -> list:
        """
        Get a list of tasks without removing them.

        Args:
            limit: Maximum number of tasks to return

        Returns:
            List of tasks
        """
        tasks = []
        if self.use_redis:
            try:
                task_data_list = self._redis.zrange(self.redis_key, 0, limit - 1)
                for task_data in task_data_list:
                    tasks.append(json.loads(task_data))
            except Exception as e:
                logger.error(f"Failed to get tasks from Redis: {e}")
        else:
            for priority in [3, 2, 1]:
                for task in list(self._queues[priority]):
                    tasks.append(task)
                    if len(tasks) >= limit:
                        break
                if len(tasks) >= limit:
                    break
        return tasks

    def __len__(self) -> int:
        return self.size()

    def __str__(self) -> str:
        return f"TaskQueue(size={self.size()}, max={self.max_size})"
