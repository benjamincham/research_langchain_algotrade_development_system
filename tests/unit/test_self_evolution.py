"""
Tests for Self-Evolution Hooks (Pattern Recognition System)

This module tests the pattern recognition system that learns from successful
implementations and auto-updates knowledge-core.md.
"""

import pytest
import json
import os
import tempfile
from datetime import datetime
from unittest.mock import Mock, patch, MagicMock
from pathlib import Path


class TestPatternRecognition:
    """Tests for PatternRecognition class."""

    def test_pattern_recognition_initialization(self):
        """Test PatternRecognition initializes with default values."""
        from src.core.self_evolution import PatternRecognition

        pr = PatternRecognition()
        assert pr.knowledge_base == {}
        assert pr.pattern_history == []
        assert pr.learning_enabled is True

    def test_pattern_recognition_custom_config(self):
        """Test PatternRecognition with custom configuration."""
        from src.core.self_evolution import PatternRecognition
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            pr = PatternRecognition(
                knowledge_base_path=tmpdir,
                learning_enabled=False
            )
            assert pr.knowledge_base_path == tmpdir
            assert pr.learning_enabled is False

    def test_capture_pattern_success(self):
        """Test capturing a successful implementation pattern."""
        from src.core.self_evolution import PatternRecognition

        pr = PatternRecognition()
        pattern = pr.capture_pattern(
            name="test_pattern",
            category="agent_implementation",
            implementation="def test_agent(): pass",
            success_metrics={"accuracy": 0.95, "latency_ms": 100},
            context={"domain": "trading", "llm": "gpt-4"}
        )

        assert pattern["name"] == "test_pattern"
        assert pattern["category"] == "agent_implementation"
        assert pattern["success_rate"] == 1.0
        assert pattern["usage_count"] == 1
        assert "first_seen" in pattern

    def test_capture_pattern_multiple_uses(self):
        """Test pattern success rate updates with multiple captures."""
        from src.core.self_evolution import PatternRecognition

        pr = PatternRecognition()

        # Capture pattern multiple times
        pr.capture_pattern(name="multi_pattern", category="tool_usage", implementation="test")
        pr.capture_pattern(name="multi_pattern", category="tool_usage", implementation="test")
        pr.capture_pattern(name="multi_pattern", category="tool_usage", implementation="test", success=False)

        pattern = pr.get_pattern("multi_pattern")
        assert pattern["usage_count"] == 3
        assert pattern["success_rate"] == pytest.approx(0.666, rel=0.01)

    def test_get_pattern_nonexistent(self):
        """Test getting a pattern that doesn't exist."""
        from src.core.self_evolution import PatternRecognition

        pr = PatternRecognition()
        result = pr.get_pattern("nonexistent")
        assert result is None

    def test_find_similar_patterns(self):
        """Test finding similar patterns by context."""
        from src.core.self_evolution import PatternRecognition

        pr = PatternRecognition()

        # Add patterns with different contexts
        pr.capture_pattern(
            name="trading_agent", category="agent",
            context={"domain": "trading", "asset": "stocks"}
        )
        pr.capture_pattern(
            name="crypto_agent", category="agent",
            context={"domain": "trading", "asset": "crypto"}
        )
        pr.capture_pattern(
            name="sentiment_analysis", category="analysis",
            context={"domain": "research", "asset": "general"}
        )

        # Find trading patterns
        trading_patterns = pr.find_similar_patterns(context={"domain": "trading"})
        assert len(trading_patterns) == 2

    def test_get_best_patterns(self):
        """Test getting best performing patterns."""
        from src.core.self_evolution import PatternRecognition

        pr = PatternRecognition()

        # Add patterns with different success rates
        pr.capture_pattern(name="best_pattern", category="test", implementation="A", success=True)
        pr.capture_pattern(name="best_pattern", category="test", implementation="A", success=True)
        pr.capture_pattern(name="good_pattern", category="test", implementation="B", success=True)
        pr.capture_pattern(name="ok_pattern", category="test", implementation="C", success=False)

        best = pr.get_best_patterns(min_success_rate=0.8)
        assert len(best) >= 2

    def test_export_knowledge_base(self):
        """Test exporting knowledge base to file."""
        from src.core.self_evolution import PatternRecognition

        pr = PatternRecognition()
        pr.capture_pattern(name="export_test", category="export", implementation="test")

        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            temp_path = f.name

        try:
            pr.export_knowledge_base(temp_path)
            assert os.path.exists(temp_path)

            with open(temp_path, 'r') as f:
                data = json.load(f)

            assert "patterns" in data
            assert len(data["patterns"]) >= 1
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)


class TestSelfEvolutionHooks:
    """Tests for SelfEvolutionHooks class."""

    def test_hooks_initialization(self):
        """Test SelfEvolutionHooks initializes correctly."""
        from src.core.self_evolution import SelfEvolutionHooks

        hooks = SelfEvolutionHooks()
        assert hooks.pattern_recognition is not None
        assert hooks.auto_update_enabled is True
        assert "post_test" in hooks.hooks_enabled
        assert "post_commit" in hooks.hooks_enabled

    def test_post_test_hook_success(self):
        """Test post-test hook captures successful test patterns."""
        from src.core.self_evolution import SelfEvolutionHooks

        hooks = SelfEvolutionHooks()

        test_result = {
            "test_name": "test_strategy_generation",
            "success": True,
            "duration_ms": 150,
            "category": "e2e"
        }

        result = hooks.post_test_hook(test_result)

        assert result["captured"] is True
        assert result["pattern_name"] == "test_strategy_generation"
        assert hooks.pattern_recognition.get_pattern("test_strategy_generation") is not None

    def test_post_test_hook_failure(self):
        """Test post-test hook captures failed test patterns."""
        from src.core.self_evolution import SelfEvolutionHooks

        hooks = SelfEvolutionHooks()

        test_result = {
            "test_name": "test_failing_test",
            "success": False,
            "duration_ms": 50,
            "category": "unit"
        }

        result = hooks.post_test_hook(test_result)
        assert result["captured"] is True
        # Failed patterns should have 0 success rate
        pattern = hooks.pattern_recognition.get_pattern("test_failing_test")
        assert pattern["success_rate"] == 0.0

    def test_on_test_success(self):
        """Test on_test_success callback."""
        from src.core.self_evolution import SelfEvolutionHooks

        hooks = SelfEvolutionHooks()
        callback_called = False

        def test_callback(result):
            nonlocal callback_called
            callback_called = True

        hooks.register_callback("post_test", test_callback)

        result = {"test_name": "callback_test", "success": True}
        hooks.post_test_hook(result)

        assert callback_called is True

    def test_registered_callbacks(self):
        """Test registering and calling callbacks."""
        from src.core.self_evolution import SelfEvolutionHooks

        hooks = SelfEvolutionHooks()

        call_order = []

        def callback_a(result):
            call_order.append("a")

        def callback_b(result):
            call_order.append("b")

        hooks.register_callback("post_test", callback_a)
        hooks.register_callback("post_test", callback_b)

        hooks.post_test_hook({"test_name": "order_test", "success": True})

        assert call_order == ["a", "b"]

    def test_update_knowledge_core(self):
        """Test updating knowledge-core.md with learned patterns."""
        from src.core.self_evolution import SelfEvolutionHooks

        hooks = SelfEvolutionHooks()
        hooks.pattern_recognition.capture_pattern(name="learned_pattern", category="test", implementation="test")

        with tempfile.TemporaryDirectory() as tmpdir:
            temp_path = os.path.join(tmpdir, "knowledge_core.md")
            with open(temp_path, 'w') as f:
                f.write("# Knowledge Core\n\n## Patterns\n")

            result = hooks.update_knowledge_core(temp_path)
            assert result["updated"] is True

            with open(temp_path, 'r') as f:
                content = f.read()

            assert "learned_pattern" in content


class TestPatternDrivenADRGenerator:
    """Tests for PatternDrivenADRGenerator class."""

    def test_adr_generator_initialization(self):
        """Test ADR generator initializes correctly."""
        from src.core.self_evolution import PatternDrivenADRGenerator

        generator = PatternDrivenADRGenerator()
        assert generator.adr_templates is not None
        assert len(generator.adr_templates) > 0

    def test_generate_adr_from_pattern(self):
        """Test generating ADR from learned pattern."""
        from src.core.self_evolution import PatternDrivenADRGenerator

        generator = PatternDrivenADRGenerator()

        pattern_data = {
            "name": "test_pattern",
            "category": "agent_implementation",
            "implementation": "def test(): pass",
            "success_rate": 0.95,
            "usage_count": 10,
            "context": {"domain": "trading"}
        }

        adr = generator.generate_adr_from_pattern(pattern_data)

        assert "test_pattern" in adr["title"]
        assert "status" in adr
        assert adr["adr_type"] == "agent_implementation"

    def test_generate_adr_template_selection(self):
        """Test ADR template selection based on category."""
        from src.core.self_evolution import PatternDrivenADRGenerator

        generator = PatternDrivenADRGenerator()

        agent_adr = generator.generate_adr_from_pattern(
            {"name": "agent", "category": "agent_implementation", "implementation": "", "success_rate": 0.9, "usage_count": 5, "context": {}}
        )
        tool_adr = generator.generate_adr_from_pattern(
            {"name": "tool", "category": "tool_implementation", "implementation": "", "success_rate": 0.85, "metrics": {}, "context": {}}
        )

        assert agent_adr["adr_type"] == "agent_implementation"
        assert tool_adr["adr_type"] == "tool_implementation"

    def test_learn_from_lesson(self):
        """Test learning from lessons and generating ADRs."""
        from src.core.self_evolution import PatternDrivenADRGenerator

        generator = PatternDrivenADRGenerator()

        lesson = {
            "event": "test_failure",
            "pattern": "timeout_pattern",
            "root_cause": "async contention",
            "solution": "Use semaphore for concurrency control",
            "evidence": {"tests_affected": 5, "resolution_time": "2 hours"}
        }

        adr = generator.learn_from_lesson(lesson)

        assert adr["status"] == "proposed"
        assert "timeout_pattern" in adr["title"].lower() or "timeout" in adr["context"].lower()

    def test_export_adr(self):
        """Test exporting ADR to file."""
        from src.core.self_evolution import PatternDrivenADRGenerator

        generator = PatternDrivenADRGenerator()

        adr = generator.generate_adr_from_pattern(
            {"name": "export_test", "category": "agent_implementation", "implementation": "test", "success_rate": 1.0, "usage_count": 1, "context": {}}
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            temp_path = os.path.join(tmpdir, "test_adr.md")

            result = generator.export_adr(adr, temp_path)
            assert result["exported"] is True
            assert os.path.exists(temp_path)

            with open(temp_path, 'r') as f:
                content = f.read()

            assert "export_test" in content
