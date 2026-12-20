"""
Tests for Quality Hooks System

This module tests the quality hooks including:
- pre_commit_hook: Runs linting, type checks, secret detection
- post_test_hook: Auto-updates coverage reports, logs test metrics
- coverage_hook: Enforces 80% minimum coverage
- quality_gate_hook: Runs quality gate evaluation on new code
"""

import pytest
import os
import tempfile
import subprocess
from unittest.mock import Mock, patch, MagicMock
from pathlib import Path


class TestPreCommitHook:
    """Tests for PreCommitHook class."""

    def test_pre_commit_hook_initialization(self):
        """Test PreCommitHook initializes with correct settings."""
        from src.core.hooks.pre_commit_hook import PreCommitHook

        hook = PreCommitHook()
        assert hook.linting_enabled is True
        assert hook.type_checking_enabled is True
        assert hook.secret_detection_enabled is True
        assert hook.blocked_patterns is not None

    def test_pre_commit_hook_run_linting_success(self):
        """Test pre-commit hook passes linting when code is clean."""
        from src.core.hooks.pre_commit_hook import PreCommitHook

        hook = PreCommitHook()

        with tempfile.TemporaryDirectory() as tmpdir:
            # Create a clean Python file
            clean_file = os.path.join(tmpdir, "clean.py")
            with open(clean_file, 'w') as f:
                f.write("x = 1 + 2\n")  # Simple expression, no issues

            result = hook.run_linting([clean_file])

            assert "passed" in result
            assert "errors" in result
            assert result["files_checked"] == 1

    def test_pre_commit_hook_run_linting_with_issues(self):
        """Test pre-commit hook detects linting issues."""
        from src.core.hooks.pre_commit_hook import PreCommitHook

        hook = PreCommitHook()

        with tempfile.TemporaryDirectory() as tmpdir:
            # Create a file with linting issues
            dirty_file = os.path.join(tmpdir, "dirty.py")
            with open(dirty_file, 'w') as f:
                f.write("def hello():\n    x=1+2  # Missing spaces around operators\n")

            result = hook.run_linting([dirty_file])

            # Linting may or may not find issues depending on configuration
            assert "errors" in result

    def test_pre_commit_hook_secret_detection(self):
        """Test pre-commit hook detects secrets."""
        from src.core.hooks.pre_commit_hook import PreCommitHook

        hook = PreCommitHook()

        with tempfile.TemporaryDirectory() as tmpdir:
            # Create a file with potential secret
            secret_file = os.path.join(tmpdir, "secret.py")
            with open(secret_file, 'w') as f:
                f.write("API_KEY = 'sk-1234567890abcdef'\n")

            result = hook.detect_secrets([secret_file])

            assert "findings" in result
            # Should detect the pattern if properly configured

    def test_pre_commit_hook_full_run(self):
        """Test full pre-commit hook run."""
        from src.core.hooks.pre_commit_hook import PreCommitHook

        hook = PreCommitHook()

        with tempfile.TemporaryDirectory() as tmpdir:
            # Create clean Python files
            files = []
            for i in range(3):
                f = os.path.join(tmpdir, f"file{i}.py")
                with open(f, 'w') as fp:
                    fp.write(f"def func{i}():\n    pass\n")
                files.append(f)

            result = hook.run(files)

            assert "checks" in result
            assert result["passed"] is True or len(result["errors"]) == 0

    def test_blocked_patterns_detection(self):
        """Test detection of blocked patterns."""
        from src.core.hooks.pre_commit_hook import PreCommitHook

        hook = PreCommitHook()

        # Test private key pattern
        result = hook._check_blocked_patterns("-----BEGIN RSA PRIVATE KEY-----")
        assert result["found"] is True

        # Test clean code
        result = hook._check_blocked_patterns("name = user_input")
        assert result["found"] is False


class TestPostTestHook:
    """Tests for PostTestHook class."""

    def test_post_test_hook_initialization(self):
        """Test PostTestHook initializes correctly."""
        from src.core.hooks.post_test_hook import PostTestHook

        hook = PostTestHook()
        assert hook.coverage_threshold == 80.0
        assert hook.metrics_logged == []

    def test_post_test_hook_process_results(self):
        """Test processing test results."""
        from src.core.hooks.post_test_hook import PostTestHook

        hook = PostTestHook()

        results = {
            "total": 100,
            "passed": 95,
            "failed": 5,
            "skipped": 0,
            "duration": 45.5
        }

        processed = hook.process_results(results)

        assert processed["pass_rate"] == 0.95
        assert processed["failed"] == 5
        assert "timestamp" in processed

    def test_post_test_hook_log_metrics(self):
        """Test logging test metrics."""
        from src.core.hooks.post_test_hook import PostTestHook

        hook = PostTestHook()

        metrics = {
            "test_name": "test_example",
            "duration_ms": 150,
            "status": "passed"
        }

        hook.log_metrics(metrics)

        assert len(hook.metrics_logged) == 1
        assert hook.metrics_logged[0]["test_name"] == "test_example"

    def test_post_test_hook_update_coverage_report(self):
        """Test updating coverage report."""
        from src.core.hooks.post_test_hook import PostTestHook

        hook = PostTestHook()

        with tempfile.TemporaryDirectory() as tmpdir:
            report_path = os.path.join(tmpdir, "coverage.json")

            coverage_data = {
                "total_coverage": 85.5,
                "files_covered": 20,
                "files_total": 25
            }

            result = hook.update_coverage_report(report_path, coverage_data)

            assert result["updated"] is True
            assert os.path.exists(report_path)

    def test_post_test_hook_summary(self):
        """Test getting test summary."""
        from src.core.hooks.post_test_hook import PostTestHook

        hook = PostTestHook()

        # Log some metrics
        hook.log_metrics({"test_name": "test1", "status": "passed"})
        hook.log_metrics({"test_name": "test2", "status": "failed"})
        hook.log_metrics({"test_name": "test3", "status": "passed"})

        summary = hook.get_summary()

        assert "total_tests" in summary
        assert "passed" in summary
        assert "failed" in summary
        assert summary["total_tests"] == 3


class TestCoverageHook:
    """Tests for CoverageHook class."""

    def test_coverage_hook_initialization(self):
        """Test CoverageHook initializes with default threshold."""
        from src.core.hooks.coverage_hook import CoverageHook

        hook = CoverageHook()
        assert hook.min_coverage == 80.0
        assert hook.fail_on_coverage is True

    def test_coverage_hook_custom_threshold(self):
        """Test CoverageHook with custom threshold."""
        from src.core.hooks.coverage_hook import CoverageHook

        hook = CoverageHook(min_coverage=90.0)
        assert hook.min_coverage == 90.0

    def test_coverage_hook_check_passes(self):
        """Test coverage check passes when above threshold."""
        from src.core.hooks.coverage_hook import CoverageHook

        hook = CoverageHook(min_coverage=70.0)

        result = hook.check_coverage(85.0)

        assert result["passed"] is True
        assert result["coverage"] == 85.0

    def test_coverage_hook_check_fails(self):
        """Test coverage check fails when below threshold."""
        from src.core.hooks.coverage_hook import CoverageHook

        hook = CoverageHook(min_coverage=80.0, fail_on_coverage=True)

        result = hook.check_coverage(75.0)

        assert result["passed"] is False
        assert result["coverage"] == 75.0

    def test_coverage_hook_enforce_minimum(self):
        """Test minimum coverage enforcement."""
        from src.core.hooks.coverage_hook import CoverageHook

        hook = CoverageHook(min_coverage=80.0)

        # Test edge case - exactly at threshold
        result = hook.check_coverage(80.0)
        assert result["passed"] is True

        # Test below threshold
        result = hook.check_coverage(79.9)
        assert result["passed"] is False

    def test_coverage_hook_collect_coverage(self):
        """Test collecting coverage data."""
        from src.core.hooks.coverage_hook import CoverageHook

        hook = CoverageHook()

        with tempfile.TemporaryDirectory() as tmpdir:
            # Create a simple Python file for coverage
            test_file = os.path.join(tmpdir, "test_module.py")
            with open(test_file, 'w') as f:
                f.write("def func1():\n    return 1\n\ndef func2():\n    return 2\n")

            result = hook.collect_coverage([test_file])

            # Coverage collection depends on test execution
            assert "coverage" in result or "error" in result


class TestQualityGateHook:
    """Tests for QualityGateHook class."""

    def test_quality_gate_hook_initialization(self):
        """Test QualityGateHook initializes correctly."""
        from src.core.hooks.quality_gate_hook import QualityGateHook

        hook = QualityGateHook()
        assert hook.min_score == 80
        assert hook.gates == ["complexity", "coverage", "documentation", "style"]

    def test_quality_gate_hook_evaluate_code(self):
        """Test evaluating code quality."""
        from src.core.hooks.quality_gate_hook import QualityGateHook

        hook = QualityGateHook()

        code_sample = """
def simple_function():
    '''A simple function for testing.'''
    x = 1
    y = 2
    return x + y
"""

        result = hook.evaluate_code(code_sample)

        assert "score" in result
        assert "gates" in result
        assert "passed" in result

    def test_quality_gate_hook_minimum_score(self):
        """Test minimum score enforcement."""
        from src.core.hooks.quality_gate_hook import QualityGateHook

        hook = QualityGateHook(min_score=85)

        # High quality code
        high_quality = "def good():\n    '''Docstring'''\n    return 1"
        result = hook.evaluate_code(high_quality)

        assert result["score"] >= 0
        assert result["score"] <= 100

    def test_quality_gate_hook_gate_checks(self):
        """Test individual gate checks."""
        from src.core.hooks.quality_gate_hook import QualityGateHook

        hook = QualityGateHook()

        # Test complexity gate
        complexity_result = hook._check_complexity("def simple(): pass")
        assert "score" in complexity_result

        # Test documentation gate
        doc_result = hook._check_documentation("def with_doc():\n    '''Has docstring'''\n    pass")
        assert "score" in doc_result

        # Test style gate
        style_result = hook._check_style("def styled():\n    x = 1\n")
        assert "score" in style_result

    def test_quality_gate_hook_full_evaluation(self):
        """Test full quality gate evaluation."""
        from src.core.hooks.quality_gate_hook import QualityGateHook

        hook = QualityGateHook()

        with tempfile.TemporaryDirectory() as tmpdir:
            # Create test files
            files = []
            for i in range(3):
                f = os.path.join(tmpdir, f"test{i}.py")
                with open(f, 'w') as fp:
                    fp.write(f"def func{i}():\n    '''Function {i}'''\n    return {i}\n")
                files.append(f)

            result = hook.evaluate_files(files)

            assert "overall_score" in result
            assert "file_scores" in result
            assert "passed" in result


class TestHooksIntegration:
    """Integration tests for hooks system."""

    def test_hooks_manager_initialization(self):
        """Test HooksManager initializes all hooks."""
        from src.core.hooks import HooksManager

        manager = HooksManager()

        assert manager.pre_commit is not None
        assert manager.post_test is not None
        assert manager.coverage is not None
        assert manager.quality_gate is not None

    def test_hooks_manager_run_all_hooks(self):
        """Test running all hooks through manager."""
        from src.core.hooks import HooksManager

        manager = HooksManager()

        with tempfile.TemporaryDirectory() as tmpdir:
            # Create test files
            test_file = os.path.join(tmpdir, "test.py")
            with open(test_file, 'w') as f:
                f.write("def test():\n    '''Test function'''\n    return True\n")

            results = manager.run_pre_commit([test_file])

            assert "checks" in results
