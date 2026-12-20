"""
Self-Evolution Hooks (Pattern Recognition System)

This module provides:
- Pattern recognition system that learns from successful implementations
- Auto-updates knowledge-core.md after successful test runs
- Captures patterns from ADRs and implementation patterns
- Creates new ADRs based on lessons learned

Philosophy: The Love of Wisdom (Philia Sophia) - Research-Driven Development
"""

import json
import os
import re
from datetime import datetime
from typing import Any, Dict, List, Optional, Callable
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class PatternRecognition:
    """
    Pattern recognition system that learns from implementations.

    Captures successful patterns, tracks success rates, and provides
    intelligent suggestions based on historical performance.
    """

    def __init__(
        self,
        knowledge_base_path: str = None,
        learning_enabled: bool = True
    ):
        """
        Initialize PatternRecognition.

        Args:
            knowledge_base_path: Path to store learned patterns
            learning_enabled: Whether to enable automatic learning
        """
        self.knowledge_base_path = knowledge_base_path or os.environ.get(
            "KNOWLEDGE_BASE_PATH",
            "./knowledge_base"
        )
        self.learning_enabled = learning_enabled
        self.knowledge_base: Dict[str, Dict] = {}
        self.pattern_history: List[Dict] = []
        self._initialized = False  # Don't auto-create on init with custom path

    def _ensure_knowledge_base_dir(self):
        """Ensure the knowledge base directory exists."""
        os.makedirs(self.knowledge_base_path, exist_ok=True)

    def capture_pattern(
        self,
        name: str,
        category: str,
        implementation: str = "",
        success_metrics: Dict[str, float] = None,
        context: Dict[str, Any] = None,
        success: bool = True
    ) -> Dict[str, Any]:
        """
        Capture a successful implementation pattern.

        Args:
            name: Pattern name/identifier
            category: Pattern category (e.g., "agent_implementation", "tool_usage")
            implementation: Code or description of the implementation
            success_metrics: Metrics about the success (e.g., {"accuracy": 0.95})
            context: Context where this pattern was used
            success: Whether the operation was successful

        Returns:
            The captured pattern data
        """
        timestamp = datetime.now().isoformat()

        if name in self.knowledge_base:
            # Update existing pattern
            pattern = self.knowledge_base[name]
            pattern["usage_count"] += 1
            if success:
                successful_uses = pattern.get("successful_uses", 0) + 1
                pattern["successful_uses"] = successful_uses
            pattern["last_used"] = timestamp
            pattern["success_rate"] = pattern["successful_uses"] / pattern["usage_count"]

            # Update metrics
            if success_metrics:
                existing_metrics = pattern.get("metrics", {})
                for key, value in success_metrics.items():
                    if key in existing_metrics:
                        # Average the metrics
                        existing_metrics[key] = (existing_metrics[key] + value) / 2
                    else:
                        existing_metrics[key] = value
                pattern["metrics"] = existing_metrics

            # Update context
            if context:
                existing_context = pattern.get("context", {})
                existing_context.update(context)
                pattern["context"] = existing_context
        else:
            # Create new pattern
            pattern = {
                "name": name,
                "category": category,
                "implementation": implementation,
                "usage_count": 1,
                "successful_uses": 1 if success else 0,
                "success_rate": 1.0 if success else 0.0,
                "first_seen": timestamp,
                "last_used": timestamp,
                "metrics": success_metrics or {},
                "context": context or {},
                "pattern_id": f"{category}_{name}_{timestamp}"
            }
            self.knowledge_base[name] = pattern

        # Add to history
        self.pattern_history.append({
            "pattern_name": name,
            "success": success,
            "timestamp": timestamp,
            "context": context
        })

        # Auto-save if learning is enabled
        if self.learning_enabled:
            self._auto_save()

        logger.info(f"Captured pattern: {name} (category: {category}, success: {success})")
        return pattern

    def get_pattern(self, name: str) -> Optional[Dict[str, Any]]:
        """
        Get a pattern by name.

        Args:
            name: Pattern name to retrieve

        Returns:
            Pattern data or None if not found
        """
        return self.knowledge_base.get(name)

    def find_similar_patterns(
        self,
        context: Dict[str, Any] = None,
        category: str = None,
        min_success_rate: float = 0.0
    ) -> List[Dict[str, Any]]:
        """
        Find patterns similar to the given context.

        Args:
            context: Context to match against
            category: Optional category filter
            min_success_rate: Minimum success rate to consider

        Returns:
            List of matching patterns sorted by success rate
        """
        matches = []

        for pattern in self.knowledge_base.values():
            # Filter by category
            if category and pattern["category"] != category:
                continue

            # Filter by success rate
            if pattern["success_rate"] < min_success_rate:
                continue

            # Check context similarity
            if context:
                pattern_context = pattern.get("context", {})
                context_match = True
                for key, value in context.items():
                    if key in pattern_context and pattern_context[key] != value:
                        context_match = False
                        break
                if not context_match:
                    continue

            matches.append(pattern)

        # Sort by success rate and usage count
        matches.sort(key=lambda p: (p["success_rate"], p["usage_count"]), reverse=True)
        return matches

    def get_best_patterns(
        self,
        category: str = None,
        min_success_rate: float = 0.8,
        limit: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Get the best performing patterns.

        Args:
            category: Optional category filter
            min_success_rate: Minimum success rate threshold
            limit: Maximum number of patterns to return

        Returns:
            List of best performing patterns
        """
        patterns = [
            p for p in self.knowledge_base.values()
            if p["success_rate"] >= min_success_rate and
            (category is None or p["category"] == category)
        ]

        patterns.sort(key=lambda p: (p["success_rate"], p["usage_count"]), reverse=True)
        return patterns[:limit]

    def export_knowledge_base(self, filepath: str) -> Dict[str, Any]:
        """
        Export the knowledge base to a file.

        Args:
            filepath: Path to export file

        Returns:
            Export result metadata
        """
        export_data = {
            "export_timestamp": datetime.now().isoformat(),
            "patterns": list(self.knowledge_base.values()),
            "total_patterns": len(self.knowledge_base),
            "version": "1.0"
        }

        with open(filepath, 'w') as f:
            json.dump(export_data, f, indent=2)

        logger.info(f"Exported knowledge base to {filepath}")
        return {"exported": True, "path": filepath, "count": len(self.knowledge_base)}

    def import_knowledge_base(self, filepath: str) -> Dict[str, Any]:
        """
        Import a knowledge base from a file.

        Args:
            filepath: Path to import file

        Returns:
            Import result metadata
        """
        with open(filepath, 'r') as f:
            import_data = json.load(f)

        for pattern in import_data.get("patterns", []):
            self.knowledge_base[pattern["name"]] = pattern

        logger.info(f"Imported {len(import_data.get('patterns', []))} patterns from {filepath}")
        return {"imported": True, "count": len(import_data.get("patterns", []))}

    def _ensure_initialized(self):
        """Ensure the knowledge base is initialized."""
        if not self._initialized:
            self._ensure_knowledge_base_dir()
            self._initialized = True

    def _auto_save(self):
        """Auto-save the knowledge base."""
        self._ensure_initialized()
        self.export_knowledge_base(os.path.join(self.knowledge_base_path, "knowledge_base.json"))


class SelfEvolutionHooks:
    """
    Self-evolution hooks that capture patterns from system operations.

    Provides hooks for:
    - post_test: Capture successful/failed test patterns
    - post_commit: Capture implementation patterns
    - post_deployment: Capture deployment patterns
    """

    def __init__(self, pattern_recognition: PatternRecognition = None):
        """
        Initialize SelfEvolutionHooks.

        Args:
            pattern_recognition: Optional PatternRecognition instance
        """
        self.pattern_recognition = pattern_recognition or PatternRecognition()
        self.callbacks: Dict[str, List[Callable]] = {
            "post_test": [],
            "post_commit": [],
            "post_deployment": []
        }
        self.hooks_enabled = ["post_test", "post_commit", "post_deployment"]
        self.auto_update_enabled = True

    def register_callback(self, hook_name: str, callback: Callable):
        """
        Register a callback for a specific hook.

        Args:
            hook_name: Name of the hook
            callback: Callback function to register
        """
        if hook_name in self.callbacks:
            self.callbacks[hook_name].append(callback)

    def post_test_hook(self, test_result: Dict[str, Any]) -> Dict[str, Any]:
        """
        Hook called after test execution.

        Captures the test pattern and its success/failure.

        Args:
            test_result: Test execution result containing:
                - test_name: Name of the test
                - success: Whether the test passed
                - duration_ms: Execution time in milliseconds
                - category: Test category (unit, e2e, integration)

        Returns:
            Hook processing result
        """
        hook_name = "post_test"
        if hook_name not in self.hooks_enabled:
            return {"skipped": True, "reason": "hook_disabled"}

        test_name = test_result.get("test_name", "unknown_test")
        success = test_result.get("success", False)
        category = test_result.get("category", "unknown")

        # Capture the pattern
        pattern = self.pattern_recognition.capture_pattern(
            name=test_name,
            category=f"test_{category}",
            success=success,
            success_metrics={
                "duration_ms": test_result.get("duration_ms", 0)
            },
            context={
                "test_category": category
            }
        )

        # Call registered callbacks
        for callback in self.callbacks.get(hook_name, []):
            callback(test_result)

        result = {
            "captured": True,
            "pattern_name": test_name,
            "pattern_success_rate": pattern["success_rate"],
            "timestamp": datetime.now().isoformat()
        }

        logger.info(f"Post-test hook captured: {test_name} (success: {success})")
        return result

    def post_commit_hook(self, commit_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Hook called after code commit.

        Captures the implementation pattern from the commit.

        Args:
            commit_data: Commit data containing:
                - commit_message: Commit message
                - files_changed: List of files changed
                - author: Commit author

        Returns:
            Hook processing result
        """
        hook_name = "post_commit"
        if hook_name not in self.hooks_enabled:
            return {"skipped": True, "reason": "hook_disabled"}

        commit_message = commit_data.get("commit_message", "no_message")
        files = commit_data.get("files_changed", [])

        # Generate pattern name from commit message
        pattern_name = commit_message[:50].replace(" ", "_").lower()

        # Capture the pattern
        pattern = self.pattern_recognition.capture_pattern(
            name=pattern_name,
            category="implementation",
            context={
                "files_changed": len(files),
                "author": commit_data.get("author", "unknown")
            }
        )

        # Call registered callbacks
        for callback in self.callbacks.get(hook_name, []):
            callback(commit_data)

        result = {
            "captured": True,
            "pattern_name": pattern_name,
            "files_affected": len(files),
            "timestamp": datetime.now().isoformat()
        }

        logger.info(f"Post-commit hook captured: {pattern_name}")
        return result

    def post_deployment_hook(self, deployment_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Hook called after deployment.

        Captures the deployment pattern and its success.

        Args:
            deployment_data: Deployment data containing:
                - version: Version deployed
                - environment: Deployment environment
                - success: Whether deployment was successful
                - duration_ms: Deployment duration

        Returns:
            Hook processing result
        """
        hook_name = "post_deployment"
        if hook_name not in self.hooks_enabled:
            return {"skipped": True, "reason": "hook_disabled"}

        version = deployment_data.get("version", "unknown")
        success = deployment_data.get("success", False)
        environment = deployment_data.get("environment", "unknown")

        # Capture the pattern
        pattern = self.pattern_recognition.capture_pattern(
            name=f"deploy_{version}_{environment}",
            category="deployment",
            success=success,
            success_metrics={
                "duration_ms": deployment_data.get("duration_ms", 0)
            },
            context={
                "version": version,
                "environment": environment
            }
        )

        # Call registered callbacks
        for callback in self.callbacks.get(hook_name, []):
            callback(deployment_data)

        result = {
            "captured": True,
            "version": version,
            "environment": environment,
            "success": success,
            "timestamp": datetime.now().isoformat()
        }

        logger.info(f"Post-deployment hook captured: {version} to {environment}")
        return result

    def update_knowledge_core(self, knowledge_core_path: str) -> Dict[str, Any]:
        """
        Update knowledge-core.md with learned patterns.

        Args:
            knowledge_core_path: Path to knowledge-core.md

        Returns:
            Update result metadata
        """
        if not self.auto_update_enabled:
            return {"updated": False, "reason": "auto_update_disabled"}

        try:
            # Read existing content
            existing_content = ""
            if os.path.exists(knowledge_core_path):
                with open(knowledge_core_path, 'r') as f:
                    existing_content = f.read()

            # Generate new patterns section
            patterns = self.pattern_recognition.get_best_patterns(min_success_rate=0.8)

            patterns_section = self._generate_patterns_section(patterns)

            # Insert or replace patterns section
            if "## Learned Patterns" in existing_content:
                # Replace existing section
                pattern = re.compile(r"## Learned Patterns\n.*?(?=\n## |\Z)", re.DOTALL)
                new_content = pattern.sub(patterns_section, existing_content, count=1)
            else:
                # Append new section
                new_content = existing_content + "\n\n" + patterns_section

            # Write updated content
            with open(knowledge_core_path, 'w') as f:
                f.write(new_content)

            logger.info(f"Updated knowledge-core.md with {len(patterns)} patterns")
            return {
                "updated": True,
                "patterns_count": len(patterns),
                "path": knowledge_core_path
            }

        except Exception as e:
            logger.error(f"Failed to update knowledge-core.md: {e}")
            return {"updated": False, "error": str(e)}

    def _generate_patterns_section(self, patterns: List[Dict[str, Any]]) -> str:
        """Generate markdown section for learned patterns."""
        if not patterns:
            return "## Learned Patterns\n\nNo patterns learned yet."

        section = "## Learned Patterns\n\n"
        section += f"*Last updated: {datetime.now().isoformat()}*\n\n"
        section += "| Pattern | Category | Success Rate | Uses | Context |\n"
        section += "|---------|----------|--------------|------|---------|\n"

        for pattern in patterns:
            context_str = ", ".join(f"{k}={v}" for k, v in list(pattern.get("context", {}).items())[:3])
            section += f"| {pattern['name']} | {pattern['category']} | {pattern['success_rate']:.1%} | {pattern['usage_count']} | {context_str} |\n"

        return section


class PatternDrivenADRGenerator:
    """
    Generates Architecture Decision Records (ADRs) from learned patterns.

    Creates new ADRs based on:
    - Successful implementation patterns
    - Lessons learned from failures
    - Performance metrics
    """

    def __init__(self):
        """Initialize PatternDrivenADRGenerator."""
        self.adr_templates = {
            "agent_implementation": {
                "template": """
## ADR: {name}

### Status
PROPOSED

### Context
Pattern discovered in {category} with success rate {success_rate:.1%}.

### Decision
Implement {name} based on learned pattern with {usage_count} successful uses.

### Decision Driver
- Pattern has {usage_count} uses with {success_rate:.1%} success rate
- Context: {context}

### Consequences
**Positive:**
- Based on proven implementation pattern
- Reduces risk of failure
- Leverages existing knowledge

**Negative:**
- May not fit all use cases
- Requires validation for new contexts
""",
                "fields": ["name", "category", "success_rate", "usage_count", "context"]
            },
            "tool_implementation": {
                "template": """
## ADR: {name}

### Status
PROPOSED

### Context
Tool pattern discovered in {category} category.

### Decision
Implement {name} following the captured pattern.

### Decision Driver
- Pattern category: {category}
- Success metrics: {metrics}

### Consequences
**Positive:**
- Proven implementation approach
- Performance metrics available

**Negative:**
- May need adaptation for specific requirements
""",
                "fields": ["name", "category", "metrics"]
            },
            "failure_recovery": {
                "template": """
## ADR: {name}

### Status
PROPOSED

### Context
Recovery pattern from lesson: {lesson_summary}

### Decision
Implement {name} as recovery solution.

### Decision Driver
- Event: {event}
- Root Cause: {root_cause}
- Solution: {solution}

### Consequences
**Positive:**
- Addresses known failure mode
- Prevents recurrence

**Negative:**
- May add complexity
- Requires monitoring
""",
                "fields": ["name", "event", "root_cause", "solution", "lesson_summary"]
            }
        }

    def generate_adr_from_pattern(
        self,
        pattern_data: Dict[str, Any],
        adr_type: str = None
    ) -> Dict[str, Any]:
        """
        Generate an ADR from a learned pattern.

        Args:
            pattern_data: Pattern data to generate ADR from
            adr_type: Override ADR type

        Returns:
            Generated ADR data
        """
        category = pattern_data.get("category", "general")
        adr_type = adr_type or self._categorize_adr_type(category)

        template_info = self.adr_templates.get(adr_type, self.adr_templates["agent_implementation"])
        template = template_info["template"]

        # Fill in template
        adr_content = template.format(**pattern_data)

        adr = {
            "adr_id": f"ADR-{datetime.now().strftime('%Y%m%d')}-{pattern_data['name'][:20]}",
            "title": f"ADR: {pattern_data['name']}",
            "status": "proposed",
            "date": datetime.now().isoformat(),
            "adr_type": adr_type,
            "content": adr_content.strip(),
            "pattern_source": pattern_data.get("pattern_id", "unknown"),
            "context": pattern_data.get("context", {})
        }

        logger.info(f"Generated ADR from pattern: {pattern_data['name']}")
        return adr

    def learn_from_lesson(
        self,
        lesson: Dict[str, Any],
        category: str = "failure_recovery"
    ) -> Dict[str, Any]:
        """
        Learn from a lesson and generate an ADR.

        Args:
            lesson: Lesson data containing:
                - event: What happened
                - pattern: Pattern name
                - root_cause: Root cause of the issue
                - solution: Implemented solution
                - evidence: Supporting evidence
            category: ADR category

        Returns:
            Generated ADR
        """
        adr_data = {
            "name": f"Recovery-{lesson.get('pattern', 'unknown')}",
            "event": lesson.get("event", "unknown"),
            "root_cause": lesson.get("root_cause", "unknown"),
            "solution": lesson.get("solution", "unknown"),
            "lesson_summary": f"Learned from {lesson.get('event', 'event')}: {lesson.get('root_cause', 'root cause')}",
            "category": category,
            "success_rate": 1.0,  # Recovery patterns are based on successful fixes
            "usage_count": 1,
            "context": lesson.get("evidence", {})
        }

        return self.generate_adr_from_pattern(adr_data, adr_type="failure_recovery")

    def export_adr(
        self,
        adr: Dict[str, Any],
        filepath: str
    ) -> Dict[str, Any]:
        """
        Export an ADR to a markdown file.

        Args:
            adr: ADR data to export
            filepath: Path to export file

        Returns:
            Export result metadata
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        with open(filepath, 'w') as f:
            f.write(adr["content"])

        logger.info(f"Exported ADR to {filepath}")
        return {
            "exported": True,
            "path": filepath,
            "adr_id": adr.get("adr_id", "unknown")
        }

    def _categorize_adr_type(self, category: str) -> str:
        """Categorize the ADR type based on pattern category."""
        if "agent" in category.lower():
            return "agent_implementation"
        elif "tool" in category.lower():
            return "tool_implementation"
        elif "failure" in category.lower() or "recovery" in category.lower():
            return "failure_recovery"
        else:
            return "agent_implementation"
