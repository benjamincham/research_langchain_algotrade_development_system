"""
Unit tests for QualityGateAgent schemas.

Tests the fuzzy logic scoring, criterion evaluation, and failure analysis.
"""

import pytest
from datetime import datetime
import sys
import os

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))


class TestCriterion:
    """Tests for Criterion schema."""

    def test_criterion_creation(self):
        """Test creating a basic criterion."""
        from src.agents.quality_gate import Criterion, CriterionCategory, CriterionOperator

        criterion = Criterion(
            name="Sharpe Ratio",
            description="Risk-adjusted return measure",
            category=CriterionCategory.PERFORMANCE,
            metric="sharpe_ratio",
            operator=CriterionOperator.GREATER_EQUAL,
            threshold=1.0,
            weight=2.0,
            is_required=True
        )

        assert criterion.name == "Sharpe Ratio"
        assert criterion.metric == "sharpe_ratio"
        assert criterion.threshold == 1.0
        assert criterion.weight == 2.0
        assert criterion.is_required is True

    def test_criterion_with_soft_threshold(self):
        """Test criterion with soft threshold for fuzzy scoring."""
        from src.agents.quality_gate import Criterion, CriterionCategory, CriterionOperator

        criterion = Criterion(
            name="Max Drawdown",
            description="Maximum peak-to-trough decline",
            category=CriterionCategory.RISK,
            metric="max_drawdown",
            operator=CriterionOperator.LESS_EQUAL,
            threshold=0.15,
            weight=2.0,
            is_required=True,
            soft_threshold=0.20
        )

        assert criterion.soft_threshold == 0.20


class TestCriterionResult:
    """Tests for CriterionResult schema."""

    def test_criterion_result_pass(self):
        """Test criterion result when passed."""
        from src.agents.quality_gate import (
            Criterion, CriterionResult, CriterionCategory, CriterionOperator
        )

        criterion = Criterion(
            name="Sharpe Ratio",
            description="Risk-adjusted return",
            category=CriterionCategory.PERFORMANCE,
            metric="sharpe_ratio",
            operator=CriterionOperator.GREATER_EQUAL,
            threshold=1.0,
            weight=2.0
        )

        result = CriterionResult(
            criterion=criterion,
            value=1.5,
            score=1.0,
            passed=True,
            details="Sharpe Ratio: 1.500 >= 1.000 (score: 1.00)"
        )

        assert result.passed is True
        assert result.score == 1.0
        assert result.value == 1.5

    def test_criterion_result_fail(self):
        """Test criterion result when failed."""
        from src.agents.quality_gate import (
            Criterion, CriterionResult, CriterionCategory, CriterionOperator
        )

        criterion = Criterion(
            name="Max Drawdown",
            description="Maximum decline",
            category=CriterionCategory.RISK,
            metric="max_drawdown",
            operator=CriterionOperator.LESS_EQUAL,
            threshold=0.15,
            weight=2.0
        )

        result = CriterionResult(
            criterion=criterion,
            value=0.25,
            score=0.3,
            passed=False,
            details="Max Drawdown: 0.250 > 0.150 (score: 0.30)"
        )

        assert result.passed is False
        assert result.score == 0.3


class TestGateResult:
    """Tests for GateResult schema."""

    def test_gate_result_success(self):
        """Test gate result for successful pass."""
        from src.agents.quality_gate import (
            Criterion, CriterionResult, GateResult, CriterionCategory, CriterionOperator
        )

        criterion = Criterion(
            name="Sharpe Ratio",
            description="Risk-adjusted return",
            category=CriterionCategory.PERFORMANCE,
            metric="sharpe_ratio",
            operator=CriterionOperator.GREATER_EQUAL,
            threshold=1.0,
            weight=2.0
        )

        results = [
            CriterionResult(
                criterion=criterion,
                value=1.5,
                score=1.0,
                passed=True,
                details="Test"
            )
        ]

        gate_result = GateResult(
            passed=True,
            overall_score=1.0,
            criterion_results=results,
            next_action="success",
            feedback="All criteria met"
        )

        assert gate_result.passed is True
        assert gate_result.overall_score == 1.0
        assert gate_result.next_action == "success"

    def test_gate_result_failure(self):
        """Test gate result for failure with analysis."""
        from src.agents.quality_gate import (
            Criterion, CriterionResult, GateResult, FailureAnalysis,
            FailureClassification, CriterionCategory, CriterionOperator
        )

        failure_analysis = FailureAnalysis(
            classification=FailureClassification.PARAMETER_ISSUE,
            reasoning="Strategy close to passing, needs parameter tuning",
            suggested_action="tune",
            confidence=0.8
        )

        gate_result = GateResult(
            passed=False,
            overall_score=0.5,
            criterion_results=[],
            next_action="tune",
            failure_analysis=failure_analysis,
            feedback="Sharpe ratio below threshold"
        )

        assert gate_result.passed is False
        assert gate_result.failure_analysis is not None
        assert gate_result.failure_analysis.classification == FailureClassification.PARAMETER_ISSUE


class TestFailureAnalysis:
    """Tests for FailureAnalysis schema."""

    def test_failure_analysis_classifications(self):
        """Test all failure classification types."""
        from src.agents.quality_gate import FailureAnalysis, FailureClassification

        for classification in FailureClassification:
            analysis = FailureAnalysis(
                classification=classification,
                reasoning=f"Test reasoning for {classification.value}",
                suggested_action="test",
                confidence=0.75
            )
            assert analysis.classification == classification
            assert analysis.confidence == 0.75


class TestTrajectoryAnalysis:
    """Tests for TrajectoryAnalysis schema."""

    def test_trajectory_statuses(self):
        """Test all trajectory status types."""
        from src.agents.quality_gate import TrajectoryAnalysis, TrajectoryStatus

        for status in TrajectoryStatus:
            analysis = TrajectoryAnalysis(
                status=status,
                reasoning=f"Test reasoning for {status.value}",
                recommendation="CONTINUE",
                confidence=0.7
            )
            assert analysis.status == status

    def test_trajectory_converging(self):
        """Test trajectory analysis for converging trend."""
        from src.agents.quality_gate import TrajectoryAnalysis, TrajectoryStatus

        analysis = TrajectoryAnalysis(
            status=TrajectoryStatus.CONVERGING,
            reasoning="Metrics improving over recent iterations",
            recommendation="CONTINUE",
            confidence=0.85
        )

        assert analysis.status == TrajectoryStatus.CONVERGING
        assert analysis.recommendation == "CONTINUE"

    def test_trajectory_diverging(self):
        """Test trajectory analysis for diverging trend."""
        from src.agents.quality_gate import TrajectoryAnalysis, TrajectoryStatus

        analysis = TrajectoryAnalysis(
            status=TrajectoryStatus.DIVERGING,
            reasoning="Metrics declining, may need different approach",
            recommendation="PIVOT",
            confidence=0.80
        )

        assert analysis.status == TrajectoryStatus.DIVERGING
        assert analysis.recommendation == "PIVOT"


class TestQualityGateAgent:
    """Tests for QualityGateAgent class."""

    def test_agent_initialization(self):
        """Test agent initialization with defaults."""
        from src.agents.quality_gate import QualityGateAgent

        agent = QualityGateAgent()

        assert agent.llm is None
        assert agent.memory_manager is None
        assert "sharpe_ratio" in agent.criteria
        assert "max_drawdown" in agent.criteria

    def test_agent_with_custom_criteria(self):
        """Test agent with custom criteria."""
        from src.agents.quality_gate import QualityGateAgent, Criterion, CriterionCategory, CriterionOperator

        custom = Criterion(
            name="Custom Metric",
            description="Custom test metric",
            category=CriterionCategory.CUSTOM,
            metric="custom_metric",
            operator=CriterionOperator.GREATER_EQUAL,
            threshold=0.5,
            weight=1.0
        )

        agent = QualityGateAgent(custom_criteria=[custom])

        assert "Custom Metric" in agent.criteria
        assert "custom_metric" in [c.metric for c in agent.criteria.values()]

    def test_find_best_result(self):
        """Test finding best backtest result."""
        from src.agents.quality_gate import QualityGateAgent

        agent = QualityGateAgent()

        results = [
            {"sharpe_ratio": 0.5, "max_drawdown": 0.10},
            {"sharpe_ratio": 1.5, "max_drawdown": 0.15},
            {"sharpe_ratio": 1.0, "max_drawdown": 0.08}
        ]

        best = agent._find_best_result(results)
        assert best["sharpe_ratio"] == 1.5

    def test_find_best_result_empty(self):
        """Test finding best result with empty list."""
        from src.agents.quality_gate import QualityGateAgent

        agent = QualityGateAgent()
        best = agent._find_best_result([])
        assert best is None

    def test_fuzzy_score_above_threshold(self):
        """Test fuzzy scoring when above threshold."""
        from src.agents.quality_gate import QualityGateAgent, Criterion, CriterionOperator, CriterionCategory

        agent = QualityGateAgent()

        criterion = Criterion(
            name="Sharpe",
            description="Test",
            category=CriterionCategory.PERFORMANCE,
            metric="sharpe",
            operator=CriterionOperator.GREATER_EQUAL,
            threshold=1.0,
            soft_threshold=0.8
        )

        score = agent._fuzzy_score(1.5, criterion)
        assert score == 1.0

    def test_fuzzy_score_below_soft_threshold(self):
        """Test fuzzy scoring when below soft threshold."""
        from src.agents.quality_gate import QualityGateAgent, Criterion, CriterionOperator, CriterionCategory

        agent = QualityGateAgent()

        criterion = Criterion(
            name="Sharpe",
            description="Test",
            category=CriterionCategory.PERFORMANCE,
            metric="sharpe",
            operator=CriterionOperator.GREATER_EQUAL,
            threshold=1.0,
            soft_threshold=0.8
        )

        score = agent._fuzzy_score(0.85, criterion)
        assert 0.5 < score < 1.0

    def test_fuzzy_score_below_hard_threshold(self):
        """Test fuzzy scoring when below hard threshold."""
        from src.agents.quality_gate import QualityGateAgent, Criterion, CriterionOperator, CriterionCategory

        agent = QualityGateAgent()

        criterion = Criterion(
            name="Sharpe",
            description="Test",
            category=CriterionCategory.PERFORMANCE,
            metric="sharpe",
            operator=CriterionOperator.GREATER_EQUAL,
            threshold=1.0,
            soft_threshold=0.8
        )

        score = agent._fuzzy_score(0.3, criterion)
        assert score < 0.5

    def test_calculate_overall_score(self):
        """Test calculating weighted overall score."""
        from src.agents.quality_gate import QualityGateAgent, Criterion, CriterionResult, CriterionCategory, CriterionOperator

        agent = QualityGateAgent()

        criteria_results = [
            CriterionResult(
                criterion=Criterion(
                    name="Sharpe",
                    description="Test",
                    category=CriterionCategory.PERFORMANCE,
                    metric="sharpe",
                    operator=CriterionOperator.GREATER_EQUAL,
                    threshold=1.0,
                    weight=2.0
                ),
                value=1.5,
                score=1.0,
                passed=True,
                details="Test"
            ),
            CriterionResult(
                criterion=Criterion(
                    name="Drawdown",
                    description="Test",
                    category=CriterionCategory.RISK,
                    metric="drawdown",
                    operator=CriterionOperator.LESS_EQUAL,
                    threshold=0.15,
                    weight=1.0
                ),
                value=0.10,
                score=1.0,
                passed=True,
                details="Test"
            )
        ]

        score = agent._calculate_overall_score(criteria_results)
        # (1.0 * 2.0 + 1.0 * 1.0) / (2.0 + 1.0) = 3.0 / 3.0 = 1.0
        assert score == 1.0

    def test_determine_passed_all_pass(self):
        """Test determine_passed when all criteria pass."""
        from src.agents.quality_gate import QualityGateAgent, Criterion, CriterionResult, CriterionCategory, CriterionOperator

        agent = QualityGateAgent()

        criteria_results = [
            CriterionResult(
                criterion=Criterion(
                    name="Sharpe",
                    description="Test",
                    category=CriterionCategory.PERFORMANCE,
                    metric="sharpe",
                    operator=CriterionOperator.GREATER_EQUAL,
                    threshold=1.0,
                    weight=2.0,
                    is_required=True
                ),
                value=1.5,
                score=1.0,
                passed=True,
                details="Test"
            )
        ]

        passed = agent._determine_passed(criteria_results, 0.9)
        assert passed is True

    def test_determine_passed_required_failed(self):
        """Test determine_passed when required criterion fails."""
        from src.agents.quality_gate import QualityGateAgent, Criterion, CriterionResult, CriterionCategory, CriterionOperator

        agent = QualityGateAgent()

        criteria_results = [
            CriterionResult(
                criterion=Criterion(
                    name="Sharpe",
                    description="Test",
                    category=CriterionCategory.PERFORMANCE,
                    metric="sharpe",
                    operator=CriterionOperator.GREATER_EQUAL,
                    threshold=1.0,
                    weight=2.0,
                    is_required=True
                ),
                value=0.5,
                score=0.3,
                passed=False,
                details="Test"
            )
        ]

        passed = agent._determine_passed(criteria_results, 0.9)
        assert passed is False

    def test_determine_passed_low_overall_score(self):
        """Test determine_passed when overall score too low."""
        from src.agents.quality_gate import QualityGateAgent, Criterion, CriterionResult, CriterionCategory, CriterionOperator

        agent = QualityGateAgent()

        criteria_results = [
            CriterionResult(
                criterion=Criterion(
                    name="Sharpe",
                    description="Test",
                    category=CriterionCategory.PERFORMANCE,
                    metric="sharpe",
                    operator=CriterionOperator.GREATER_EQUAL,
                    threshold=1.0,
                    weight=2.0
                ),
                value=0.9,
                score=0.6,
                passed=True,
                details="Test"
            )
        ]

        passed = agent._determine_passed(criteria_results, 0.6)
        # Below 0.7 threshold
        assert passed is False

    def test_apply_user_criteria(self):
        """Test applying user-defined criteria overrides."""
        from src.agents.quality_gate import QualityGateAgent

        agent = QualityGateAgent()

        user_criteria = {"sharpe_ratio": 1.5, "max_drawdown": 0.10}
        criteria = agent._apply_user_criteria(user_criteria)

        assert criteria["sharpe_ratio"].threshold == 1.5
        assert criteria["max_drawdown"].threshold == 0.10


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
