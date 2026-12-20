"""
Post-Test Hook

This module provides post-test processing including:
- Processing test results
- Updating coverage reports
- Logging test metrics
- Generating test summaries
"""

import json
import os
from datetime import datetime
from typing import Dict, List, Any, Optional
import logging

logger = logging.getLogger(__name__)


class PostTestHook:
    """
    Post-test hook that processes test results and updates metrics.

    Provides:
    - Test result processing
    - Coverage report updates
    - Metrics logging
    - Test summaries
    """

    def __init__(
        self,
        coverage_threshold: float = 80.0,
        report_path: str = None
    ):
        """
        Initialize PostTestHook.

        Args:
            coverage_threshold: Minimum coverage threshold
            report_path: Path to store coverage reports
        """
        self.coverage_threshold = coverage_threshold
        self.report_path = report_path or "./test_reports"
        self.metrics_logged: List[Dict] = []
        self._ensure_report_dir()

    def _ensure_report_dir(self):
        """Ensure the report directory exists."""
        os.makedirs(self.report_path, exist_ok=True)

    def process_results(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process test results and calculate metrics.

        Args:
            results: Raw test results containing total, passed, failed, skipped, duration

        Returns:
            Processed results with calculated metrics
        """
        total = results.get("total", 0)
        passed = results.get("passed", 0)
        failed = results.get("failed", 0)
        skipped = results.get("skipped", 0)
        duration = results.get("duration", 0)

        pass_rate = passed / total if total > 0 else 0.0

        processed = {
            "total": total,
            "passed": passed,
            "failed": failed,
            "skipped": skipped,
            "pass_rate": pass_rate,
            "duration_seconds": duration,
            "timestamp": datetime.now().isoformat(),
            "status": "passed" if failed == 0 else "failed"
        }

        logger.info(f"Test results: {passed}/{total} passed ({pass_rate:.1%})")
        return processed

    def log_metrics(self, metrics: Dict[str, Any]):
        """
        Log individual test metrics.

        Args:
            metrics: Test metrics including test_name, status, duration, etc.
        """
        metrics["timestamp"] = datetime.now().isoformat()
        self.metrics_logged.append(metrics)
        logger.debug(f"Logged metrics for {metrics.get('test_name', 'unknown')}")

    def update_coverage_report(
        self,
        report_path: str,
        coverage_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Update the coverage report file.

        Args:
            report_path: Path to the coverage report file
            coverage_data: Coverage data including total_coverage, files_covered, etc.

        Returns:
            Update result
        """
        try:
            # Read existing report if it exists
            existing_data = {}
            if os.path.exists(report_path):
                with open(report_path, 'r') as f:
                    existing_data = json.load(f)

            # Update with new data
            existing_data["last_updated"] = datetime.now().isoformat()
            existing_data["coverage"] = coverage_data

            # Write updated report
            with open(report_path, 'w') as f:
                json.dump(existing_data, f, indent=2)

            logger.info(f"Updated coverage report at {report_path}")
            return {"updated": True, "path": report_path}

        except Exception as e:
            logger.error(f"Failed to update coverage report: {e}")
            return {"updated": False, "error": str(e)}

    def generate_coverage_report(
        self,
        files: List[str],
        covered_lines: Dict[str, List[int]],
        output_path: str = None
    ) -> Dict[str, Any]:
        """
        Generate a coverage report for given files.

        Args:
            files: List of files to analyze
            covered_lines: Dictionary mapping file paths to list of covered line numbers
            output_path: Optional path to save the report

        Returns:
            Coverage report data
        """
        total_lines = 0
        covered_line_count = 0

        for filepath in files:
            if not os.path.exists(filepath):
                continue

            try:
                with open(filepath, 'r') as f:
                    lines = f.readlines()
                    total_lines += len(lines)

                file_covered = covered_lines.get(filepath, [])
                covered_line_count += len(file_covered)
            except Exception as e:
                logger.warning(f"Could not analyze {filepath}: {e}")

        coverage = covered_line_count / total_lines if total_lines > 0 else 0.0

        report = {
            "total_files": len(files),
            "total_lines": total_lines,
            "covered_lines": covered_line_count,
            "coverage": coverage,
            "timestamp": datetime.now().isoformat(),
            "status": "passed" if coverage >= self.coverage_threshold else "failed"
        }

        # Save report if path provided
        if output_path:
            self.update_coverage_report(output_path, report)

        return report

    def get_summary(self) -> Dict[str, Any]:
        """
        Get a summary of all logged test metrics.

        Returns:
            Summary dictionary
        """
        total = len(self.metrics_logged)
        passed = sum(1 for m in self.metrics_logged if m.get("status") == "passed")
        failed = sum(1 for m in self.metrics_logged if m.get("status") == "failed")

        avg_duration = 0
        if total > 0:
            durations = [m.get("duration_ms", 0) for m in self.metrics_logged]
            avg_duration = sum(durations) / len(durations)

        return {
            "total_tests": total,
            "passed": passed,
            "failed": failed,
            "pass_rate": passed / total if total > 0 else 0.0,
            "avg_duration_ms": avg_duration,
            "last_updated": datetime.now().isoformat()
        }

    def export_metrics(self, filepath: str) -> Dict[str, Any]:
        """
        Export all logged metrics to a JSON file.

        Args:
            filepath: Path to export file

        Returns:
            Export result
        """
        try:
            with open(filepath, 'w') as f:
                json.dump(self.metrics_logged, f, indent=2)

            logger.info(f"Exported metrics to {filepath}")
            return {"exported": True, "path": filepath}

        except Exception as e:
            logger.error(f"Failed to export metrics: {e}")
            return {"exported": False, "error": str(e)}

    def check_coverage_threshold(self, coverage: float) -> Dict[str, Any]:
        """
        Check if coverage meets the threshold.

        Args:
            coverage: Coverage percentage (0-100)

        Returns:
            Check result
        """
        passed = coverage >= self.coverage_threshold

        return {
            "passed": passed,
            "coverage": coverage,
            "threshold": self.coverage_threshold,
            "message": f"Coverage {coverage:.1f}% {'meets' if passed else 'below'} threshold of {self.coverage_threshold}%"
        }
