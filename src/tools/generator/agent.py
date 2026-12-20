"""
Metric Tool Generator Agent

Main agent for generating metric tools from natural language specifications.
Orchestrates prompts, validation, and code regeneration.
"""

import asyncio
from typing import Dict, Any, Optional
from loguru import logger

from src.tools.tool_registry import BaseTool, ToolRegistry, ToolInputSchema
from src.tools.generator.prompts import ToolGenerationPrompts
from src.tools.generator.validator import ToolValidator, ValidationResult
from src.tools.generator.code_fixer import CodeRegenerator


class ToolGenerationResult:
    """Result of tool generation attempt."""

    def __init__(
        self,
        success: bool,
        code: str = None,
        tool_name: str = None,
        validation: Dict = None,
        attempts: int = 0,
        error: str = None
    ):
        self.success = success
        self.code = code
        self.tool_name = tool_name
        self.validation = validation
        self.attempts = attempts
        self.error = error

    def dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "success": self.success,
            "code": self.code,
            "tool_name": self.tool_name,
            "validation": self.validation,
            "attempts": self.attempts,
            "error": self.error
        }

    def __getitem__(self, key: str):
        """Allow dict-like subscript access."""
        return self.dict().get(key)


class MetricToolGeneratorAgent:
    """
    Agent that generates metric tools from specifications.

    Workflow:
    1. Receive metric specification
    2. Generate tool code using LLM
    3. Validate code (syntax, schema, runtime)
    4. Regenerate on failure (with error feedback)
    5. Register valid tool in registry
    """

    def __init__(
        self,
        registry: ToolRegistry = None,
        llm_client: Any = None
    ):
        """
        Initialize the metric tool generator agent.

        Args:
            registry: Optional tool registry for registration
            llm_client: Optional LLM client for code generation
        """
        self.prompts = ToolGenerationPrompts()
        self.validator = ToolValidator()
        self.regenerator = CodeRegenerator()
        self.registry = registry
        self.llm_client = llm_client

        # Try to initialize LLM client if not provided
        if self.llm_client is None:
            try:
                from src.core.llm_client import get_default_llm
                self.llm_client = get_default_llm(temperature=0.1)
                logger.info("MetricToolGeneratorAgent: LLM client initialized")
            except Exception as e:
                logger.warning(f"MetricToolGeneratorAgent: Could not initialize LLM client: {e}")

    def generate_tool(
        self,
        metric_spec: str,
        max_retries: int = 3,
        register: bool = True,
        registry: Optional[ToolRegistry] = None,
        timeout: float = 60.0
    ) -> ToolGenerationResult:
        """
        Generate a tool from a metric specification.

        Args:
            metric_spec: Natural language description of the metric
            max_retries: Maximum regeneration attempts on failure
            register: Whether to register the tool
            registry: Optional registry to use (overrides default)
            timeout: Timeout for generation

        Returns:
            ToolGenerationResult with success status and code
        """
        target_registry = registry or self.registry

        logger.info(f"Generating tool for: {metric_spec}")

        # Step 1: Generate code using LLM
        prompt = self.prompts.get_metric_prompt(metric_spec)
        code = self._generate_code(prompt)

        if not code:
            return ToolGenerationResult(
                success=False,
                error="Failed to generate code from LLM"
            )

        # Step 2: Validate and regenerate as needed
        validation_result = self._validate_with_retry(code, max_retries)

        # Step 3: Extract tool name
        tool_name = self._extract_tool_name(code)

        # Step 4: Register if valid and requested
        if validation_result["valid"] and register and target_registry:
            self._register_tool(code, target_registry)

        return ToolGenerationResult(
            success=validation_result["valid"],
            code=code if validation_result["valid"] else validation_result.get("final_code"),
            tool_name=tool_name,
            validation=validation_result,
            attempts=validation_result.get("attempts", 1),
            error=validation_result.get("error")
        )

    def generate_tool_sync(
        self,
        metric_spec: str,
        max_retries: int = 3,
        register: bool = True
    ) -> ToolGenerationResult:
        """
        Synchronous wrapper for generate_tool.
        """
        return asyncio.run(
            self.generate_tool_async(
                metric_spec,
                max_retries,
                register
            )
        )

    async def generate_tool_async(
        self,
        metric_spec: str,
        max_retries: int = 3,
        register: bool = True
    ) -> ToolGenerationResult:
        """
        Async version of generate_tool.
        """
        return self.generate_tool(metric_spec, max_retries, register)

    def _generate_code(self, prompt: str) -> Optional[str]:
        """
        Generate code using LLM.

        Args:
            prompt: The prompt for code generation

        Returns:
            Generated code, or None if failed
        """
        if self.llm_client is None:
            # Return mock code for testing
            return self._generate_mock_code(prompt)

        try:
            response = self.llm_client.generate(
                prompt,
                max_tokens=1500,
                temperature=0.1
            )

            code = self._extract_code(response)
            logger.debug(f"Generated {len(code)} characters of code")
            return code

        except Exception as e:
            logger.error(f"Code generation error: {e}")
            return None

    def _validate_with_retry(
        self,
        code: str,
        max_retries: int
    ) -> Dict[str, Any]:
        """
        Validate code and regenerate on failure.

        Args:
            code: Code to validate
            max_retries: Maximum regeneration attempts

        Returns:
            Validation result dict
        """
        attempts = 0
        current_code = code
        last_error = None

        while attempts < max_retries + 1:
            attempts += 1

            # Full validation
            result = self.validator.validate_full(current_code)

            if result["valid"]:
                logger.info(f"Validation passed on attempt {attempts}")
                return {
                    "valid": True,
                    "code": current_code,
                    "attempts": attempts,
                    "validation": result
                }

            # Get error for regeneration
            errors = result.get("errors", [])
            last_error = errors[0] if errors else "Unknown validation error"

            logger.warning(f"Validation failed (attempt {attempts}): {last_error}")

            if attempts < max_retries + 1:
                # Try to regenerate
                regen_result = self.regenerator.generate_with_retry(
                    current_code,
                    last_error,
                    max_retries=1
                )

                if regen_result["success"]:
                    current_code = regen_result["code"]
                else:
                    # Regeneration failed, use what we have
                    break

        return {
            "valid": False,
            "final_code": current_code,
            "attempts": attempts,
            "error": last_error,
            "validation": result
        }

    def _extract_tool_name(self, code: str) -> Optional[str]:
        """Extract tool name from generated code."""
        import re

        # Look for name assignment
        name_match = re.search(r'name:\s*str\s*=\s*["\'](.+?)["\']', code)
        if name_match:
            return name_match.group(1)

        # Look for class definition
        class_match = re.search(r'class\s+(\w+)\(BaseTool\):', code)
        if class_match:
            return class_match.group(1).lower()

        return None

    def _register_tool(self, code: str, registry: ToolRegistry) -> bool:
        """
        Register a tool in the registry.

        Args:
            code: Tool code
            registry: Registry to register in

        Returns:
            True if registered successfully
        """
        try:
            # Execute code to get tool class
            namespace = {
                '__name__': '__tool__',
                'ToolInputSchema': ToolInputSchema,
                'BaseTool': BaseTool,
                'Field': Field,
                'Type': type,
            }

            exec(code, namespace)

            # Find tool class
            tool_class = None
            for name, obj in namespace.items():
                if (isinstance(obj, type) and
                    issubclass(obj, BaseTool) and
                    obj is not BaseTool):
                    tool_class = obj
                    break

            if tool_class:
                tool = tool_class()
                registry.register_tool(tool)
                logger.info(f"Registered tool: {tool.name}")
                return True
            else:
                logger.error("No tool class found in generated code")
                return False

        except Exception as e:
            logger.error(f"Tool registration error: {e}")
            return False

    def _extract_code(self, response: str) -> Optional[str]:
        """Extract Python code from LLM response."""
        import re

        # Check for code blocks
        code_block_match = re.search(
            r'```python?\n(.*?)```',
            response,
            re.DOTALL
        )

        if code_block_match:
            return code_block_match.group(1).strip()

        # Check for just code
        return response.strip() if response.strip() else None

    def _generate_mock_code(self, prompt: str) -> str:
        """Generate mock code for testing without LLM."""
        # Extract tool name from prompt
        import re

        tool_match = re.search(r'(RSI|SMA|EMA|MACD|Bollinger|Volatility|Momentum|Trend)', prompt, re.IGNORECASE)
        tool_name = tool_match.group(1).upper() if tool_match else "Custom"

        class_name = f"{tool_name}Tool"

        return f'''from typing import Type
from src.tools.tool_registry import BaseTool, ToolInputSchema
from pydantic import Field

class {class_name}Input(ToolInputSchema):
    period: int = Field(14, description="Lookback period")
    value: float = Field(..., description="Input value")

class {class_name}(BaseTool):
    name: str = "{tool_name.lower()}_calculator"
    description: str = "Calculates {tool_name} indicator"
    input_schema = {class_name}Input

    async def run(self, period: int = 14, value: float = 0.0) -> dict:
        result = value * period / 100
        return {{"{tool_name.lower()}": result, "period": period}}
'''


# For Field import in _register_tool
from pydantic import Field
