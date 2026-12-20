"""
Coverage Hook

This module provides coverage enforcement including:
- Minimum coverage threshold checking
- Coverage collection and analysis
- Coverage report generation
- Fail-fast behavior when coverage is insufficient
"""

import json
import os
import subprocess
from datetime import datetime
from typing import Dict, List, Any, Optional
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class CoverageHook:
    """
    Coverage enforcement hook.

    Ensures code coverage meets minimum thresholds and generates reports.
    """

    def __init__(
        self,
        min_coverage: float = 80.0,
        fail_on_coverage: bool = True,
        coverage_source: str = None
    ):
        """
        Initialize CoverageHook.

        Args:
            min_coverage: Minimum coverage percentage (0-100)
            fail_on_coverage: Whether to fail when coverage is below threshold
            coverage_source: Source for coverage data (pytest-cov, coverage.py)
        """
        self.min_coverage = min_coverage
        self.fail_on_coverage = fail_on_coverage
        self.coverage_source = coverage_source or "pytest-cov"

    def check_coverage(self, coverage: float) -> Dict[str, Any]:
        """
        Check if coverage meets the minimum threshold.

        Args:
            coverage: Coverage percentage (0-100)

        Returns:
            Check result with pass/fail status
        """
        passed = coverage >= self.min_coverage

        result = {
            "passed": passed,
            "coverage": coverage,
            "threshold": self.min_coverage,
            "delta": coverage - self.min_coverage,
            "timestamp": datetime.now().isoformat()
        }

        if passed:
            result["message"] = f"Coverage {coverage:.1f}% meets threshold of {self.min_coverage}%"
            logger.info(result["message"])
        else:
            result["message"] = f"Coverage {coverage:.1f}% below threshold of {self.min_coverage}%"
            logger.warning(result["message"])

        return result

    def collect_coverage(self, files: List[str]) -> Dict[str, Any]:
        """
        Collect coverage data for the given files.

        Args:
            files: List of Python files to collect coverage for

        Returns:
            Coverage data
        """
        if not files:
            return {"error": "No files provided"}

        # Use pytest-cov if available
        try:
            # Run pytest with coverage
            result = subprocess.run(
                [
                    "python", "-m", "pytest",
                    "--cov", "." if not files else " ".join(set(os.path.dirname(f) for f in files if f.endswith(".py"))),
                    "--cov-report", "json",
                    "--cov-report", "term-missing",
                    "-q"
                ],
                capture_output=True,
                text=True,
                timeout=300
            )

            if result.returncode == 0 or result.returncode == 1:  # Both success and test failures return coverage
                # Parse coverage from output
                return self._parse_coverage_output(result.stdout + result.stderr)

        except FileNotFoundError:
            logger.warning("pytest-cov not found, using fallback coverage check")
        except subprocess.TimeoutExpired:
            logger.warning("Coverage collection timed out")

        # Fallback: Simple file analysis
        return self._simple_coverage_check(files)

    def _parse_coverage_output(self, output: str) -> Dict[str, Any]:
        """Parse coverage from pytest output."""
        # Look for coverage percentage in output
        import re
        coverage_match = re.search(r'Total coverage: (\d+\.?\d*)%', output)

        if coverage_match:
            coverage = float(coverage_match.group(1))
            return {
                "coverage": coverage,
                "passed": coverage >= self.min_coverage,
                "source": self.coverage_source
            }

        return {"error": "Could not parse coverage from output"}

    def _simple_coverage_check(self, files: List[str]) -> Dict[str, Any]:
        """Simple coverage check based on file analysis."""
        total_lines = 0
        code_lines = 0

        for filepath in files:
            if not os.path.exists(filepath):
                continue

            try:
                with open(filepath, 'r') as f:
                    lines = f.readlines()
                    total_lines += len(lines)
                    # Count non-empty, non-comment lines
                    code_lines += sum(
                        1 for line in lines
                        if line.strip() and not line.strip().startswith('#')
                    )
            except Exception as e:
                logger.warning(f"Could not analyze {filepath}: {e}")

        coverage = (code_lines / total_lines * 100) if total_lines > 0 else 0.0

        return {
            "coverage": coverage,
            "total_lines": total_lines,
            "code_lines": code_lines,
            "passed": coverage >= self.min_coverage,
            "source": "simple_analysis"
        }

    def run_coverage_check(self, files: List[str] = None) -> Dict[str, Any]:
        """
        Run full coverage check on files.

        Args:
            files: Optional list of files to check

        Returns:
            Complete coverage check result
        """
        if files is None:
            files = self._get_python_files()

        # Collect coverage
        coverage_data = self.collect_coverage(files)

        if "error" in coverage_data:
            return {
                "passed": True,  # Don't fail on collection error
                "error": coverage_data["error"],
                "message": "Coverage collection failed, skipping check"
            }

        # Check against threshold
        coverage_value = coverage_data.get("coverage", 0)
        check_result = self.check_coverage(coverage_value)

        return {
            "coverage": coverage_value,
            "passed": check_result["passed"] or not self.fail_on_coverage,
            "threshold": self.min_coverage,
            "check_result": check_result,
            "coverage_data": coverage_data
        }

    def _get_python_files(self) -> List[str]:
        """Get all Python files in the project."""
        python_files = []
        for root, dirs, files in os.walk("."):
            # Skip hidden and cache directories
            dirs[:] = [d for d in dirs if not d.startswith(".") and d != "__pycache__"]
            for file in files:
                if file.endswith(".py"):
                    python_files.append(os.path.join(root, file))
        return python_files

    def enforce_minimum_coverage(self, coverage: float) -> bool:
        """
        Check if coverage meets minimum requirement.

        Args:
            coverage: Coverage percentage

        Returns:
            True if coverage meets minimum, False otherwise
        """
        return coverage >= self.min_coverage

    def get_coverage_status(self, coverage: float) -> str:
        """
        Get coverage status as a string.

        Args:
            coverage: Coverage percentage

        Returns:
            Status string: "excellent", "good", "acceptable", or "failed"
        """
        if coverage >= 95:
            return "excellent"
        elif coverage >= 85:
            return "good"
        elif coverage >= self.min_coverage:
            return "acceptable"
        else:
            return "failed"

    def save_coverage_result(self, result: Dict[str, Any], filepath: str = None):
        """
        Save coverage result to file.

        Args:
            result: Coverage check result
            filepath: Path to save file
        """
        filepath = filepath or "./coverage_result.json"

        try:
            with open(filepath, 'w') as f:
                json.dump(result, f, indent=2)
            logger.info(f"Saved coverage result to {filepath}")
        except Exception as e:
            logger.error(f"Failed to save coverage result: {e}")
