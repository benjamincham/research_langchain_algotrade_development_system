"""
Tool Generation Prompts

Provides prompts for LLM-based metric tool generation.
Includes system prompts, metric specification prompts, error fix prompts,
and validation prompts.
"""

from typing import Dict, Any


class ToolGenerationPrompts:
    """
    Manages prompts for tool generation tasks.

    Provides structured prompts for:
    - System context (how to write tools)
    - Metric specification to code
    - Error fixing and code regeneration
    - Code validation
    """

    # System prompt as a class constant
    SYSTEM_PROMPT = """You are an expert Python developer specializing in creating trading metric tools.

Your task is to generate valid Python code for a trading metric tool based on the specification.

## Tool Structure Requirements:

1. **Input Schema** (Pydantic):
```python
class {ToolName}Input(ToolInputSchema):
    param1: int = Field(14, description="Description of param1")
    param2: float = Field(..., description="Required parameter")
```

2. **Tool Class**:
```python
class {ToolName}(BaseTool):
    name: str = "tool_name"
    description: str = "Clear description of what the tool does"
    input_schema = {ToolName}Input

    async def run(self, param1: int = 14, param2: float = 0.0) -> dict:
        # Your implementation here
        return {"result": computed_value}
```

3. **Requirements**:
   - Must import from `src.tools.tool_registry`
   - Must use async def for run method
   - Must return a dict with results
   - Must have valid Python syntax
   - Class name must be valid (no numbers, start with letter)
   - Use Type annotations for input_schema

## Example:

Input: "Calculate RSI with 14-period lookback"

Output:
```python
from typing import Type
from src.tools.tool_registry import BaseTool, ToolInputSchema
from pydantic import Field

class RSIInput(ToolInputSchema):
    period: int = Field(14, description="Lookback period for RSI calculation")

class RSI(BaseTool):
    name: str = "rsi_calculator"
    description: str = "Calculates Relative Strength Index with configurable period"
    input_schema = RSIInput

    async def run(self, period: int = 14) -> dict:
        # RSI calculation logic
        return {"rsi": 65.5, "period": period}
```

Generate the tool code now. Only output the Python code, no explanations.
"""

    def __init__(self):
        pass

    def get_system_prompt(self) -> str:
        """Get the base system prompt for tool generation."""
        return self.SYSTEM_PROMPT

    def get_metric_prompt(self, metric_spec: str) -> str:
        """
        Generate a prompt for creating a tool from a metric specification.

        Args:
            metric_spec: Natural language description of the metric

        Returns:
            Full prompt for LLM to generate tool code
        """
        return f"""Generate a Python tool to {metric_spec}.

Follow the tool structure requirements. Only output the Python code.
"""

    def get_error_fix_prompt(self, error_msg: str, code: str) -> str:
        """
        Generate a prompt for fixing code with errors.

        Args:
            error_msg: The error message from validation
            code: The code that failed validation

        Returns:
            Prompt for regenerating corrected code
        """
        return f"""The previous code had an error:
```
{error_msg}
```

Code:
```python
{code}
```

Fix the error and provide corrected code. Only output the Python code.
"""

    def get_validation_prompt(self, tool_code: str) -> str:
        """
        Generate a prompt for validating generated code.

        Args:
            tool_code: The generated tool code

        Returns:
            Prompt for validating the code
        """
        return f"""Validate this tool code:

```python
{tool_code}
```

Check for:
1. Valid Python syntax
2. Correct BaseTool subclass
3. Valid input_schema assignment
4. Async run method with correct signature
5. Dict return type

Respond with VALID if correct, or list errors found.
"""

    def get_template_prompt(self, template_name: str, parameters: Dict[str, Any]) -> str:
        """
        Generate a prompt using a pre-defined template.

        Args:
            template_name: Name of the template (momentum, mean_reversion, etc.)
            parameters: Parameters to substitute into template

        Returns:
            Filled template prompt
        """
        templates = {
            "momentum": f"""Create a momentum indicator tool with:
- Period: {parameters.get('period', 14)}
- Threshold: {parameters.get('threshold', 0.05)}

Implement a tool that detects momentum signals.""",
            "mean_reversion": f"""Create a mean reversion tool with:
- Lookback period: {parameters.get('period', 20)}
- Standard deviation bands: {parameters.get('std_dev', 2.0)}

Implement a tool that identifies mean reversion opportunities.""",
            "volatility": f"""Create a volatility tool with:
- Period: {parameters.get('period', 14)}
- Method: {parameters.get('method', 'standard')}

Implement a tool that measures market volatility.""",
            "trend": f"""Create a trend following tool with:
- Fast period: {parameters.get('fast_period', 10)}
- Slow period: {parameters.get('slow_period', 20)}

Implement a tool that identifies trend direction.""",
        }

        base_prompt = templates.get(
            template_name,
            f"Create a {template_name} tool with parameters: {parameters}"
        )

        return self.get_metric_prompt(base_prompt)

    def get_code_review_prompt(self, code: str) -> str:
        """
        Generate a prompt for code review.

        Args:
            code: The code to review

        Returns:
            Code review prompt
        """
        return f"""Review this trading tool code for issues:

```python
{code}
```

Check for:
1. Syntax errors
2. Type safety issues
3. Logic errors
4. Missing edge case handling
5. Performance concerns

Respond with a JSON review:
{{"approved": true/false, "issues": ["list of issues"], "suggestions": ["list of suggestions"]}}
"""
