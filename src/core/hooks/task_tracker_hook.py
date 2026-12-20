"""
Task Completion Hook

Tracks individual task completion and integrates with todo list.
Provides hooks for pre-task, post-task, and task failure scenarios.
"""

from datetime import datetime
from typing import Callable, Dict, List, Optional, Any
from pydantic import BaseModel, Field
import json
import os
from enum import Enum


class TaskStatus(str, Enum):
    """Task status enumeration."""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    BLOCKED = "blocked"
    SKIPPED = "skipped"


class Task(BaseModel):
    """Represents a single task."""
    task_id: str
    phase_id: str
    name: str
    description: str = ""
    status: TaskStatus = TaskStatus.PENDING
    priority: int = 1  # 1=high, 2=medium, 3=low
    assigned_to: Optional[str] = None
    dependencies: List[str] = Field(default_factory=list)
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    duration_seconds: Optional[float] = None
    error_message: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class TaskTracker:
    """
    Task tracking system with hooks for lifecycle management.
    """

    def __init__(self, task_file: str = "./tasks.json"):
        self.task_file = task_file
        self.tasks: Dict[str, Task] = {}
        self.hooks: Dict[str, List[Callable]] = {
            "pre_task": [],
            "post_task": [],
            "on_failure": [],
            "on_complete": []
        }
        self._load_tasks()

    def _load_tasks(self) -> None:
        """Load tasks from file."""
        if os.path.exists(self.task_file):
            try:
                with open(self.task_file, 'r') as f:
                    data = json.load(f)
                    for task_id, task_data in data.items():
                        task_data['status'] = TaskStatus(task_data['status'])
                        self.tasks[task_id] = Task(**task_data)
            except Exception:
                self.tasks = {}

    def _save_tasks(self) -> None:
        """Save tasks to file."""
        with open(self.task_file, 'w') as f:
            json.dump(
                {k: v.dict() for k, v in self.tasks.items()},
                f,
                indent=2
            )

    def register_hook(self, hook_type: str, callback: Callable) -> None:
        """Register a hook callback."""
        if hook_type in self.hooks:
            self.hooks[hook_type].append(callback)

    def _trigger_hooks(self, hook_type: str, task: Task, **kwargs) -> None:
        """Trigger all registered hooks of a type."""
        for callback in self.hooks.get(hook_type, []):
            try:
                callback(task, **kwargs)
            except Exception as e:
                print(f"Hook error: {e}")

    def add_task(
        self,
        task_id: str,
        phase_id: str,
        name: str,
        description: str = "",
        priority: int = 2,
        dependencies: List[str] = None
    ) -> Task:
        """Add a new task."""
        task = Task(
            task_id=task_id,
            phase_id=phase_id,
            name=name,
            description=description,
            priority=priority,
            dependencies=dependencies or []
        )
        self.tasks[task_id] = task
        self._save_tasks()
        return task

    def start_task(self, task_id: str) -> Optional[Task]:
        """Start a task."""
        if task_id not in self.tasks:
            return None

        task = self.tasks[task_id]
        task.status = TaskStatus.IN_PROGRESS
        task.started_at = datetime.now().isoformat()
        self._trigger_hooks("pre_task", task)
        self._save_tasks()
        return task

    def complete_task(self, task_id: str, metadata: Dict[str, Any] = None) -> Optional[Task]:
        """Complete a task successfully."""
        if task_id not in self.tasks:
            return None

        task = self.tasks[task_id]
        task.status = TaskStatus.COMPLETED
        task.completed_at = datetime.now().isoformat()
        if task.started_at:
            start = datetime.fromisoformat(task.started_at)
            task.duration_seconds = (datetime.now() - start).total_seconds()
        if metadata:
            task.metadata.update(metadata)

        self._trigger_hooks("post_task", task, success=True)
        self._trigger_hooks("on_complete", task)
        self._save_tasks()
        return task

    def fail_task(self, task_id: str, error_message: str) -> Optional[Task]:
        """Mark a task as failed."""
        if task_id not in self.tasks:
            return None

        task = self.tasks[task_id]
        task.status = TaskStatus.FAILED
        task.completed_at = datetime.now().isoformat()
        task.error_message = error_message
        if task.started_at:
            start = datetime.fromisoformat(task.started_at)
            task.duration_seconds = (datetime.now() - start).total_seconds()

        self._trigger_hooks("post_task", task, success=False)
        self._trigger_hooks("on_failure", task, error=error_message)
        self._save_tasks()
        return task

    def skip_task(self, task_id: str, reason: str = "") -> Optional[Task]:
        """Skip a task."""
        if task_id not in self.tasks:
            return None

        task = self.tasks[task_id]
        task.status = TaskStatus.SKIPPED
        task.completed_at = datetime.now().isoformat()
        task.metadata["skip_reason"] = reason
        self._save_tasks()
        return task

    def block_task(self, task_id: str, reason: str) -> Optional[Task]:
        """Block a task."""
        if task_id not in self.tasks:
            return None

        task = self.tasks[task_id]
        task.status = TaskStatus.BLOCKED
        task.metadata["block_reason"] = reason
        self._save_tasks()
        return task

    def get_task(self, task_id: str) -> Optional[Task]:
        """Get a task by ID."""
        return self.tasks.get(task_id)

    def get_tasks_by_phase(self, phase_id: str) -> List[Task]:
        """Get all tasks for a phase."""
        return [t for t in self.tasks.values() if t.phase_id == phase_id]

    def get_pending_tasks(self) -> List[Task]:
        """Get all pending tasks sorted by priority."""
        return sorted(
            [t for t in self.tasks.values() if t.status == TaskStatus.PENDING],
            key=lambda t: t.priority
        )

    def get_in_progress_tasks(self) -> List[Task]:
        """Get all in-progress tasks."""
        return [t for t in self.tasks.values() if t.status == TaskStatus.IN_PROGRESS]

    def can_start_task(self, task_id: str) -> bool:
        """Check if a task can start (dependencies are met)."""
        task = self.tasks.get(task_id)
        if not task:
            return False
        if task.status != TaskStatus.PENDING:
            return False
        for dep_id in task.dependencies:
            dep = self.tasks.get(dep_id)
            if not dep or dep.status != TaskStatus.COMPLETED:
                return False
        return True

    def get_summary(self) -> Dict[str, Any]:
        """Get a summary of task status."""
        return {
            "total": len(self.tasks),
            "completed": sum(1 for t in self.tasks.values() if t.status == TaskStatus.COMPLETED),
            "in_progress": sum(1 for t in self.tasks.values() if t.status == TaskStatus.IN_PROGRESS),
            "failed": sum(1 for t in self.tasks.values() if t.status == TaskStatus.FAILED),
            "blocked": sum(1 for t in self.tasks.values() if t.status == TaskStatus.BLOCKED),
            "pending": sum(1 for t in self.tasks.values() if t.status == TaskStatus.PENDING),
            "by_phase": {
                phase: {
                    "total": len(tasks),
                    "completed": sum(1 for t in tasks if t.status == TaskStatus.COMPLETED)
                }
                for phase, tasks in self._group_by_phase().items()
            }
        }

    def _group_by_phase(self) -> Dict[str, List[Task]]:
        """Group tasks by phase."""
        groups = {}
        for task in self.tasks.values():
            if task.phase_id not in groups:
                groups[task.phase_id] = []
            groups[task.phase_id].append(task)
        return groups

    def export_report(self, output_file: str = "./task_report.md") -> str:
        """Export task status as markdown report."""
        summary = self.get_summary()

        report = f"""# Task Progress Report
Generated: {datetime.now().isoformat()}

## Summary
- **Total Tasks**: {summary['total']}
- **Completed**: {summary['completed']}
- **In Progress**: {summary['in_progress']}
- **Failed**: {summary['failed']}
- **Blocked**: {summary['blocked']}
- **Pending**: {summary['pending']}

## Tasks by Phase

"""

        for phase_id, tasks in self._group_by_phase().items():
            phase_summary = summary['by_phase'][phase_id]
            report += f"### {phase_id} ({phase_summary['completed']}/{phase_summary['total']} complete)\n\n"

            for task in sorted(tasks, key=lambda t: (t.status.value, t.priority)):
                status_emoji = {
                    TaskStatus.PENDING: "⏳",
                    TaskStatus.IN_PROGRESS: "🔄",
                    TaskStatus.COMPLETED: "✅",
                    TaskStatus.FAILED: "❌",
                    TaskStatus.BLOCKED: "🚫",
                    TaskStatus.SKIPPED: "⏭️"
                }.get(task.status, "?")

                report += f"{status_emoji} **{task.name}**\n"
                report += f"   - ID: {task.task_id}\n"
                report += f"   - Status: {task.status.value}\n"
                if task.duration_seconds:
                    report += f"   - Duration: {task.duration_seconds:.1f}s\n"
                if task.error_message:
                    report += f"   - Error: {task.error_message}\n"
                report += "\n"

        with open(output_file, 'w') as f:
            f.write(report)

        return output_file


# Default task definitions for remaining phases
DEFAULT_TASKS = [
    # Phase 4: Tool Development Meta-System
    ("p4_t1", "phase_4", "Implement Metric Tool Generator Agent", "Create the agent that generates metric tools from specifications", 1),
    ("p4_t2", "phase_4", "Create tool generation prompts", "Design prompts for LLM-based tool generation", 2, ["p4_t1"]),
    ("p4_t3", "phase_4", "Implement code regeneration on errors", "Handle tool generation failures with retry logic", 2, ["p4_t1"]),
    ("p4_t4", "phase_4", "Integrate with tool registry", "Register generated tools in the tool registry", 2, ["p4_t1", "p4_t2"]),

    # Phase 9: Main Workflow Pipeline
    ("p9_t1", "phase_9", "Complete LangGraph workflow integration", "Finish end-to-end LangGraph workflow implementation", 1),
    ("p9_t2", "phase_9", "Implement Master Orchestrator", "Create the master orchestrator for multi-phase coordination", 1, ["p9_t1"]),
    ("p9_t3", "phase_9", "Integrate all agents end-to-end", "Connect Research → Strategy → Backtest → Quality Gate", 2, ["p9_t1", "p9_t2"]),

    # Phase 10: Testing & Documentation
    ("p10_t1", "phase_10", "Add memory system unit tests", "Increase memory system coverage to 80%", 1),
    ("p10_t2", "phase_10", "Add hivemind unit tests", "Increase hivemind coverage to 80%", 1),
    ("p10_t3", "phase_10", "Add hooks unit tests", "Increase hooks coverage to 80%", 2),
    ("p10_t4", "phase_10", "Update API documentation", "Document all public APIs", 3),
]


def initialize_task_tracker(task_file: str = "./tasks.json") -> TaskTracker:
    """Initialize a task tracker with default tasks."""
    tracker = TaskTracker(task_file)

    # Add default tasks if not already present
    for task_config in DEFAULT_TASKS:
        task_id = task_config[0]
        if task_id not in tracker.tasks:
            tracker.add_task(*task_config)

    return tracker
