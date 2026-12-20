"""
Quality Gate Hook

This module provides quality gate evaluation including:
- Code complexity analysis
- Coverage checking
- Documentation verification
- Style enforcement
- Overall quality scoring
"""

import ast
import os
from typing import Dict, List, Any, Optional
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


class QualityGateHook:
    """
    Quality gate evaluation hook.

    Evaluates code against multiple quality gates and provides scores.
    """

    def __init__(
        self,
        min_score: int = 80,
        gates: List[str] = None
    ):
        """
        Initialize QualityGateHook.

        Args:
            min_score: Minimum passing score (0-100)
            gates: List of gates to evaluate
        """
        self.min_score = min_score
        self.gates = gates or ["complexity", "coverage", "documentation", "style"]

    def evaluate_code(self, code: str) -> Dict[str, Any]:
        """
        Evaluate code quality.

        Args:
            code: Python code to evaluate

        Returns:
            Quality evaluation result
        """
        gate_scores = {}

        # Run all gates
        if "complexity" in self.gates:
            gate_scores["complexity"] = self._check_complexity(code)

        if "documentation" in self.gates:
            gate_scores["documentation"] = self._check_documentation(code)

        if "style" in self.gates:
            gate_scores["style"] = self._check_style(code)

        # Calculate overall score
        if gate_scores:
            avg_score = sum(s["score"] for s in gate_scores.values()) / len(gate_scores)
        else:
            avg_score = 100.0

        result = {
            "score": avg_score,
            "gates": gate_scores,
            "passed": avg_score >= self.min_score,
            "timestamp": datetime.now().isoformat()
        }

        logger.info(f"Quality gate evaluation: score={avg_score:.1f}, passed={result['passed']}")
        return result

    def evaluate_files(self, files: List[str]) -> Dict[str, Any]:
        """
        Evaluate quality for multiple files.

        Args:
            files: List of file paths to evaluate

        Returns:
            Combined quality evaluation
        """
        file_scores = []
        total_score = 0

        for filepath in files:
            if not os.path.exists(filepath):
                continue

            try:
                with open(filepath, 'r') as f:
                    code = f.read()

                file_result = self.evaluate_code(code)
                file_scores.append({
                    "file": filepath,
                    "score": file_result["score"],
                    "passed": file_result["passed"]
                })
                total_score += file_result["score"]

            except Exception as e:
                logger.warning(f"Could not evaluate {filepath}: {e}")
                file_scores.append({
                    "file": filepath,
                    "score": 0,
                    "error": str(e)
                })

        overall_score = total_score / len(file_scores) if file_scores else 0

        return {
            "overall_score": overall_score,
            "file_scores": file_scores,
            "passed": overall_score >= self.min_score,
            "files_evaluated": len(file_scores),
            "timestamp": datetime.now().isoformat()
        }

    def _check_complexity(self, code: str) -> Dict[str, Any]:
        """Check code complexity."""
        try:
            tree = ast.parse(code)

            # Count nodes
            func_defs = sum(1 for node in ast.walk(tree) if isinstance(node, ast.FunctionDef))
            class_defs = sum(1 for node in ast.walk(tree) if isinstance(node, ast.ClassDef))

            # Check for deeply nested code
            max_depth = self._get_max_nesting(tree)

            # Score based on complexity
            # Higher is worse, so we subtract from 100
            complexity_penalty = 0
            complexity_penalty += func_defs * 2  # Each function adds penalty
            complexity_penalty += class_defs * 5  # Each class adds more penalty
            complexity_penalty += max_depth * 10  # Nesting is costly

            score = max(0, min(100, 100 - complexity_penalty))

            return {
                "score": score,
                "functions": func_defs,
                "classes": class_defs,
                "max_nesting": max_depth,
                "passed": score >= self.min_score
            }

        except SyntaxError:
            return {
                "score": 0,
                "error": "Invalid syntax",
                "passed": False
            }

    def _get_max_nesting(self, node: ast.AST, current_depth: int = 0) -> int:
        """Get maximum nesting depth in AST."""
        max_depth = current_depth

        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.If, ast.For, ast.While, ast.Try, ast.With)):
                child_depth = self._get_max_nesting(child, current_depth + 1)
                max_depth = max(max_depth, child_depth)
            else:
                max_depth = max(max_depth, self._get_max_nesting(child, current_depth))

        return max_depth

    def _check_documentation(self, code: str) -> Dict[str, Any]:
        """Check code documentation."""
        try:
            tree = ast.parse(code)

            # Count docstrings
            has_module_docstring = ast.get_docstring(tree) is not None

            func_with_docs = 0
            total_funcs = 0

            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    total_funcs += 1
                    if ast.get_docstring(node) is not None:
                        func_with_docs += 1

            doc_ratio = func_with_docs / total_funcs if total_funcs > 0 else 1.0

            # Bonus for module docstring
            score = (doc_ratio * 70) + (30 if has_module_docstring else 0)

            return {
                "score": score,
                "module_documented": has_module_docstring,
                "functions_documented": func_with_docs,
                "total_functions": total_funcs,
                "passed": score >= self.min_score
            }

        except SyntaxError:
            return {
                "score": 0,
                "error": "Invalid syntax",
                "passed": False
            }

    def _check_style(self, code: str) -> Dict[str, Any]:
        """Check code style."""
        issues = []

        lines = code.split('\n')

        # Check line length
        for i, line in enumerate(lines, 1):
            if len(line) > 120:
                issues.append(f"Line {i} exceeds 120 characters")

        # Check for tabs vs spaces
        for i, line in enumerate(lines, 1):
            if '\t' in line:
                issues.append(f"Line {i} contains tabs instead of spaces")

        # Check for very long lines (soft check at 80)
        long_lines = [i for i, line in enumerate(lines, 1) if len(line) > 80]
        if len(long_lines) > len(lines) * 0.1:  # More than 10% long lines
            issues.append("Too many lines exceed 80 characters")

        # Check for proper naming (simple heuristic)
        for i, line in enumerate(lines, 1):
            # Check for variables starting with capital letters (class names)
            if ' = ' in line:
                parts = line.split(' = ')
                if parts[0].strip().istitle():
                    issues.append(f"Line {i}: Variable '{parts[0].strip()}' uses title case")

        score = max(0, 100 - len(issues) * 5)

        return {
            "score": score,
            "issues": issues,
            "passed": score >= self.min_score
        }

    def get_quality_summary(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Get a summary of quality evaluation.

        Args:
            results: Quality evaluation results

        Returns:
            Summary dictionary
        """
        return {
            "overall_score": results.get("score", 0),
            "passed": results.get("passed", False),
            "min_required": self.min_score,
            "gates_evaluated": list(results.get("gates", {}).keys()),
            "timestamp": results.get("timestamp")
        }

    def compare_against_baseline(
        self,
        current: float,
        baseline: float
    ) -> Dict[str, Any]:
        """
        Compare current quality against baseline.

        Args:
            current: Current quality score
            baseline: Baseline quality score

        Returns:
            Comparison result
        """
        delta = current - baseline

        return {
            "current": current,
            "baseline": baseline,
            "delta": delta,
            "improved": delta > 0,
            "degraded": delta < 0,
            "status": "improved" if delta > 0 else ("degraded" if delta < 0 else "stable")
        }
