"""
Phase Progress Tracking Hook

Tracks completion progress of Phases 4, 9, and 10.
Integrates with todo list for progress monitoring.
"""

from datetime import datetime
from typing import Dict, List, Optional, Any
from pydantic import BaseModel, Field
import json
import os


class PhaseProgress(BaseModel):
    """Track progress of a development phase."""
    phase_id: str
    phase_name: str
    tasks_total: int = 0
    tasks_completed: int = 0
    tasks_in_progress: int = 0
    coverage_target: float = 0.0
    coverage_current: float = 0.0
    status: str = "pending"  # pending, in_progress, complete, blocked
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    blockers: List[str] = Field(default_factory=list)
    last_updated: str = Field(default_factory=lambda: datetime.now().isoformat())


class PhaseProgressHook:
    """
    Hook for tracking phase progress.
    Use this to monitor completion of Phases 4, 9, and 10.
    """

    def __init__(self, progress_file: str = "./phase_progress.json"):
        self.progress_file = progress_file
        self.phases: Dict[str, PhaseProgress] = {}
        self._load_progress()

    def _load_progress(self) -> None:
        """Load progress from file if exists."""
        if os.path.exists(self.progress_file):
            try:
                with open(self.progress_file, 'r') as f:
                    data = json.load(f)
                    for phase_id, phase_data in data.items():
                        self.phases[phase_id] = PhaseProgress(**phase_data)
            except Exception:
                self.phases = {}

    def _save_progress(self) -> None:
        """Save progress to file."""
        with open(self.progress_file, 'w') as f:
            json.dump(
                {k: v.dict() for k, v in self.phases.items()},
                f,
                indent=2
            )

    def register_phase(
        self,
        phase_id: str,
        phase_name: str,
        tasks_total: int,
        coverage_target: float = 0.0
    ) -> PhaseProgress:
        """Register a new phase for tracking."""
        phase = PhaseProgress(
            phase_id=phase_id,
            phase_name=phase_name,
            tasks_total=tasks_total,
            coverage_target=coverage_target,
            status="in_progress",
            started_at=datetime.now().isoformat()
        )
        self.phases[phase_id] = phase
        self._save_progress()
        return phase

    def update_task_progress(
        self,
        phase_id: str,
        completed: int = 0,
        in_progress: int = 0
    ) -> Optional[PhaseProgress]:
        """Update task completion progress for a phase."""
        if phase_id not in self.phases:
            return None

        phase = self.phases[phase_id]
        phase.tasks_completed = completed
        phase.tasks_in_progress = in_progress
        phase.last_updated = datetime.now().isoformat()

        # Auto-complete if all tasks done
        if phase.tasks_completed >= phase.tasks_total:
            phase.status = "complete"
            phase.completed_at = datetime.now().isoformat()

        self._save_progress()
        return phase

    def update_coverage(self, phase_id: str, coverage: float) -> Optional[PhaseProgress]:
        """Update coverage for a phase."""
        if phase_id not in self.phases:
            return None

        phase = self.phases[phase_id]
        phase.coverage_current = coverage
        phase.last_updated = datetime.now().isoformat()

        # Check if coverage target met
        if coverage >= phase.coverage_target:
            phase.status = "complete"
            phase.completed_at = datetime.now().isoformat()

        self._save_progress()
        return phase

    def add_blocker(self, phase_id: str, blocker: str) -> Optional[PhaseProgress]:
        """Add a blocker to a phase."""
        if phase_id not in self.phases:
            return None

        phase = self.phases[phase_id]
        phase.blockers.append(blocker)
        phase.status = "blocked"
        phase.last_updated = datetime.now().isoformat()
        self._save_progress()
        return phase

    def remove_blocker(self, phase_id: str, blocker: str) -> Optional[PhaseProgress]:
        """Remove a blocker from a phase."""
        if phase_id not in self.phases:
            return None

        phase = self.phases[phase_id]
        if blocker in phase.blockers:
            phase.blockers.remove(blocker)

        if not phase.blockers:
            phase.status = "in_progress"

        phase.last_updated = datetime.now().isoformat()
        self._save_progress()
        return phase

    def get_progress(self, phase_id: str) -> Optional[PhaseProgress]:
        """Get progress for a specific phase."""
        return self.phases.get(phase_id)

    def get_all_progress(self) -> Dict[str, PhaseProgress]:
        """Get progress for all phases."""
        return self.phases

    def get_summary(self) -> Dict[str, Any]:
        """Get a summary of all phase progress."""
        return {
            "total_phases": len(self.phases),
            "completed": sum(1 for p in self.phases.values() if p.status == "complete"),
            "in_progress": sum(1 for p in self.phases.values() if p.status == "in_progress"),
            "blocked": sum(1 for p in self.phases.values() if p.status == "blocked"),
            "pending": sum(1 for p in self.phases.values() if p.status == "pending"),
            "phases": {
                pid: {
                    "name": p.phase_name,
                    "status": p.status,
                    "progress": f"{p.tasks_completed}/{p.tasks_total} tasks",
                    "coverage": f"{p.coverage_current:.1f}% / {p.coverage_target:.1f}%",
                    "blockers": p.blockers
                }
                for pid, p in self.phases.items()
            }
        }

    def export_report(self, output_file: str = "./phase_progress_report.md") -> str:
        """Export progress as a markdown report."""
        summary = self.get_summary()

        report = f"""# Phase Progress Report
Generated: {datetime.now().isoformat()}

## Summary
- **Total Phases**: {summary['total_phases']}
- **Completed**: {summary['completed']}
- **In Progress**: {summary['in_progress']}
- **Blocked**: {summary['blocked']}
- **Pending**: {summary['pending']}

## Phase Details

"""

        for pid, p in summary['phases'].items():
            report += f"""### {pid}: {p['name']}
- **Status**: {p['status']}
- **Progress**: {p['progress']}
- **Coverage**: {p['coverage']}
"""
            if p['blockers']:
                report += f"- **Blockers**:\n"
                for blocker in p['blockers']:
                    report += f"  - {blocker}\n"
            report += "\n"

        with open(output_file, 'w') as f:
            f.write(report)

        return output_file


# Phase definitions for the remaining work
REMAINING_PHASES = {
    "phase_4": {
        "name": "Tool Development Meta-System",
        "tasks_total": 4,
        "coverage_target": 0.80,
        "description": "Implement Metric Tool Generator Agent for dynamic tool creation"
    },
    "phase_9": {
        "name": "Main Workflow Pipeline",
        "tasks_total": 3,
        "coverage_target": 0.85,
        "description": "Complete LangGraph workflow with Master Orchestrator"
    },
    "phase_10": {
        "name": "Testing & Documentation",
        "tasks_total": 4,
        "coverage_target": 0.80,
        "description": "Increase test coverage to 80% and complete documentation"
    }
}
