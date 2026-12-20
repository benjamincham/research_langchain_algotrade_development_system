"""
Hivemind Configuration

This module provides configuration management for the hivemind system:
- HivemindConfig: Central configuration class
- Environment variable support
- Validation and defaults
"""

import os
from typing import Dict, Any, Optional
from dataclasses import dataclass, field
import logging

logger = logging.getLogger(__name__)


@dataclass
class HivemindConfig:
    """
    Configuration for the hivemind system.

    Provides centralized configuration with environment variable support.
    """

    # Worker configuration
    num_workers: int = 20
    max_workers: int = None  # If None, uses num_workers

    # Queue configuration
    max_queue_size: int = 1000
    task_timeout: float = 300.0  # 5 minutes

    # Worker configuration
    heartbeat_interval: float = 5.0
    worker_idle_timeout: float = 60.0

    # Load balancing
    load_balancing_strategy: str = "round_robin"  # or "least_busy"

    # Redis configuration (optional)
    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_db: int = 0

    # Logging
    log_level: str = "INFO"

    def __post_init__(self):
        """Initialize after dataclass creation."""
        if self.max_workers is None:
            self.max_workers = self.num_workers

        # Override with environment variables if set
        self._load_from_env()

    def _load_from_env(self):
        """Load configuration from environment variables."""
        env_mappings = {
            "HIVEMIND_WORKERS": ("num_workers", int),
            "HIVEMIND_QUEUE_SIZE": ("max_queue_size", int),
            "HIVEMIND_TASK_TIMEOUT": ("task_timeout", float),
            "HIVEMIND_HEARTBEAT": ("heartbeat_interval", float),
            "HIVEMIND_REDIS_HOST": ("redis_host", str),
            "HIVEMIND_REDIS_PORT": ("redis_port", int),
            "HIVEMIND_LOG_LEVEL": ("log_level", str),
            "HIVEMIND_LB_STRATEGY": ("load_balancing_strategy", str),
        }

        for env_var, (attr, type_func) in env_mappings.items():
            value = os.environ.get(env_var)
            if value is not None:
                try:
                    setattr(self, attr, type_func(value))
                    logger.debug(f"Loaded {attr} from {env_var}: {value}")
                except ValueError as e:
                    logger.warning(f"Invalid value for {env_var}: {e}")

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return {
            "num_workers": self.num_workers,
            "max_workers": self.max_workers,
            "max_queue_size": self.max_queue_size,
            "task_timeout": self.task_timeout,
            "heartbeat_interval": self.heartbeat_interval,
            "worker_idle_timeout": self.worker_idle_timeout,
            "load_balancing_strategy": self.load_balancing_strategy,
            "redis_host": self.redis_host,
            "redis_port": self.redis_port,
            "redis_db": self.redis_db,
            "log_level": self.log_level
        }

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "HivemindConfig":
        """Create config from dictionary."""
        kwargs = {}
        valid_fields = {
            f.name for f in cls.__dataclass_fields__.values()
        }

        for key, value in config_dict.items():
            if key in valid_fields:
                kwargs[key] = value

        return cls(**kwargs)

    def validate(self) -> bool:
        """Validate configuration."""
        errors = []

        if self.num_workers < 1:
            errors.append("num_workers must be at least 1")

        if self.max_queue_size < 1:
            errors.append("max_queue_size must be at least 1")

        if self.task_timeout < 1:
            errors.append("task_timeout must be at least 1 second")

        if self.heartbeat_interval < 0.5:
            errors.append("heartbeat_interval must be at least 0.5 seconds")

        if self.load_balancing_strategy not in ["round_robin", "least_busy", "random"]:
            errors.append("load_balancing_strategy must be one of: round_robin, least_busy, random")

        if errors:
            logger.error(f"Configuration validation failed: {errors}")
            return False

        return True

    def __str__(self) -> str:
        return (f"HivemindConfig(num_workers={self.num_workers}, "
                f"queue_size={self.max_queue_size}, "
                f"strategy={self.load_balancing_strategy})")
