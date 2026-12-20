"""
Pre-Commit Hook

This module provides pre-commit validation including:
- Linting with flake8, black, isort
- Type checking with mypy
- Secret detection
- Code style enforcement
"""

import os
import re
import subprocess
import tempfile
from typing import Dict, List, Any, Optional
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class PreCommitHook:
    """
    Pre-commit hook that validates code before commit.

    Runs:
    - Linting (flake8, black, isort)
    - Type checking (mypy)
    - Secret detection
    """

    def __init__(
        self,
        linting_enabled: bool = True,
        type_checking_enabled: bool = True,
        secret_detection_enabled: bool = True
    ):
        """
        Initialize PreCommitHook.

        Args:
            linting_enabled: Enable linting checks
            type_checking_enabled: Enable type checking
            secret_detection_enabled: Enable secret detection
        """
        self.linting_enabled = linting_enabled
        self.type_checking_enabled = type_checking_enabled
        self.secret_detection_enabled = secret_detection_enabled

        # Patterns that indicate secrets
        self.blocked_patterns = {
            "api_key": r"(?i)(api[_-]?key|apikey)[\s]*[=:]['\"]+([a-zA-Z0-9_\-]{20,})['\"]?",
            "password": r"(?i)(password|passwd|pwd)[\s]*[=:]['\"]+([^'\"]{8,})['\"]?",
            "secret": r"(?i)secret[\s]*[=:]['\"]+([a-zA-Z0-9_\-]{16,})['\"]?",
            "private_key": r"-----BEGIN (RSA|EC|DSA|OPENSSH) PRIVATE KEY-----",
            "aws_key": r"(?i)AKIA[0-9A-Z]{16}",
            "token": r"(?i)(token|auth[_-]?token)[\s]*[=:]['\"]+([a-zA-Z0-9_\-\.]{20,})['\"]?",
        }

    def run(self, files: List[str]) -> Dict[str, Any]:
        """
        Run all pre-commit checks on the given files.

        Args:
            files: List of file paths to check

        Returns:
            Dictionary containing check results
        """
        checks = {
            "linting": None,
            "type_checking": None,
            "secret_detection": None
        }

        results = {
            "files_checked": len(files),
            "checks": checks,
            "passed": True,
            "errors": []
        }

        # Run linting
        if self.linting_enabled:
            lint_result = self.run_linting(files)
            checks["linting"] = lint_result
            if not lint_result["passed"]:
                results["passed"] = False
                results["errors"].extend(lint_result.get("errors", []))

        # Run type checking
        if self.type_checking_enabled:
            type_result = self.run_type_checking(files)
            checks["type_checking"] = type_result
            if not type_result["passed"]:
                results["passed"] = False
                results["errors"].extend(type_result.get("errors", []))

        # Run secret detection
        if self.secret_detection_enabled:
            secret_result = self.detect_secrets(files)
            checks["secret_detection"] = secret_result
            if secret_result.get("findings"):
                results["passed"] = False
                results["errors"].extend(secret_result.get("findings", []))

        logger.info(f"Pre-commit hook completed: passed={results['passed']}, errors={len(results['errors'])}")
        return results

    def run_linting(self, files: List[str]) -> Dict[str, Any]:
        """
        Run linting checks on the given files.

        Args:
            files: List of Python file paths to check

        Returns:
            Linting results
        """
        errors = []
        python_files = [f for f in files if f.endswith(".py")]

        if not python_files:
            return {"passed": True, "errors": []}

        # Run flake8
        try:
            result = subprocess.run(
                ["flake8", "--max-line-length=120", "--extend-ignore=E501"] + python_files,
                capture_output=True,
                text=True,
                timeout=60
            )

            if result.returncode != 0:
                for line in result.stdout.strip().split("\n"):
                    if line:
                        errors.append({"tool": "flake8", "message": line})
        except FileNotFoundError:
            logger.warning("flake8 not found, skipping linting")
        except subprocess.TimeoutExpired:
            logger.warning("flake8 timed out")

        # Run black check
        try:
            result = subprocess.run(
                ["black", "--check", "--diff"] + python_files,
                capture_output=True,
                text=True,
                timeout=60
            )

            if result.returncode != 0:
                for line in result.stdout.strip().split("\n"):
                    if line and not line.startswith("would reformat"):
                        errors.append({"tool": "black", "message": line})
        except FileNotFoundError:
            logger.warning("black not found, skipping formatting check")
        except subprocess.TimeoutExpired:
            logger.warning("black timed out")

        # Run isort check
        try:
            result = subprocess.run(
                ["isort", "--check-only", "--diff"] + python_files,
                capture_output=True,
                text=True,
                timeout=60
            )

            if result.returncode != 0:
                for line in result.stdout.strip().split("\n"):
                    if line:
                        errors.append({"tool": "isort", "message": line})
        except FileNotFoundError:
            logger.warning("isort not found, skipping import sorting check")
        except subprocess.TimeoutExpired:
            logger.warning("isort timed out")

        return {
            "passed": len(errors) == 0,
            "errors": errors,
            "files_checked": len(python_files)
        }

    def run_type_checking(self, files: List[str]) -> Dict[str, Any]:
        """
        Run type checking on the given files.

        Args:
            files: List of Python file paths to check

        Returns:
            Type checking results
        """
        errors = []
        python_files = [f for f in files if f.endswith(".py")]

        if not python_files:
            return {"passed": True, "errors": []}

        try:
            result = subprocess.run(
                ["mypy", "--ignore-missing-imports", "--no-error-summary"] + python_files,
                capture_output=True,
                text=True,
                timeout=120
            )

            if result.returncode != 0:
                for line in result.stdout.strip().split("\n"):
                    if line:
                        errors.append({"tool": "mypy", "message": line})
        except FileNotFoundError:
            logger.warning("mypy not found, skipping type checking")
        except subprocess.TimeoutExpired:
            logger.warning("mypy timed out")

        return {
            "passed": len(errors) == 0,
            "errors": errors,
            "files_checked": len(python_files)
        }

    def detect_secrets(self, files: List[str]) -> Dict[str, Any]:
        """
        Detect secrets in the given files.

        Args:
            files: List of file paths to check

        Returns:
            Secret detection results
        """
        findings = []

        for filepath in files:
            if not os.path.isfile(filepath):
                continue

            try:
                with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                    content = f.read()

                for pattern_name, pattern in self.blocked_patterns.items():
                    matches = re.finditer(pattern, content)
                    for match in matches:
                        line_num = content[:match.start()].count('\n') + 1
                        findings.append({
                            "file": filepath,
                            "line": line_num,
                            "pattern": pattern_name,
                            "match": match.group()[:50]
                        })
            except Exception as e:
                logger.warning(f"Could not scan {filepath}: {e}")

        return {
            "findings": findings,
            "passed": len(findings) == 0,
            "files_scanned": len(files)
        }

    def _check_blocked_patterns(self, content: str) -> Dict[str, Any]:
        """Check content for blocked patterns."""
        findings = []

        for pattern_name, pattern in self.blocked_patterns.items():
            if re.search(pattern, content):
                findings.append(pattern_name)

        return {
            "found": len(findings) > 0,
            "patterns": findings
        }
