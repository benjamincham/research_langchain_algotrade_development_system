"""
Quality Hooks System

This package provides quality enforcement hooks for the development workflow:

- PreCommitHook: Runs linting, type checks, and secret detection before commits
- PostTestHook: Processes test results and updates coverage reports
- CoverageHook: Enforces minimum coverage thresholds
- QualityGateHook: Evaluates code quality against multiple gates
- PhaseProgressHook: Tracks progress of development phases
- TaskTrackerHook: Tracks individual task completion
- HooksManager: Central manager for all hooks
"""

from .pre_commit_hook import PreCommitHook
from .post_test_hook import PostTestHook
from .coverage_hook import CoverageHook
from .quality_gate_hook import QualityGateHook
from .phase_progress_hook import PhaseProgressHook, REMAINING_PHASES
from .task_tracker_hook import TaskTracker, TaskStatus, initialize_task_tracker


class HooksManager:
    """
    Central manager for all quality hooks.

    Provides unified interface for running all hooks.
    """

    def __init__(self):
        """Initialize HooksManager with all hooks."""
        self.pre_commit = PreCommitHook()
        self.post_test = PostTestHook()
        self.coverage = CoverageHook()
        self.quality_gate = QualityGateHook()
        self.phase_progress = PhaseProgressHook()
        self.task_tracker = initialize_task_tracker()

    def run_pre_commit(self, files: list) -> dict:
        """Run pre-commit hooks on files."""
        return self.pre_commit.run(files)

    def run_post_test(self, results: dict) -> dict:
        """Process test results."""
        return self.post_test.process_results(results)

    def run_coverage_check(self, files: list = None) -> dict:
        """Run coverage check."""
        return self.coverage.run_coverage_check(files)

    def run_quality_gate(self, code: str) -> dict:
        """Run quality gate evaluation."""
        return self.quality_gate.evaluate_code(code)

    def run_all_checks(self, files: list) -> dict:
        """Run all quality checks on files."""
        results = {
            "pre_commit": self.run_pre_commit(files),
            "coverage": self.run_coverage_check(files),
            "quality_gate": self.quality_gate.evaluate_files(files)
        }
        results["passed"] = all(
            r.get("passed", True) for r in results.values()
        )
        return results

    def get_phase_summary(self) -> dict:
        """Get summary of all phase progress."""
        return self.phase_progress.get_summary()

    def get_task_summary(self) -> dict:
        """Get summary of all task progress."""
        return self.task_tracker.get_summary()


__all__ = [
    "PreCommitHook",
    "PostTestHook",
    "CoverageHook",
    "QualityGateHook",
    "PhaseProgressHook",
    "PhaseProgress",
    "TaskTracker",
    "TaskStatus",
    "REMAINING_PHASES",
    "initialize_task_tracker",
    "HooksManager"
]
