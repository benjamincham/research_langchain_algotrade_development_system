"""
Tool Development Meta-System

This package provides tools for dynamically generating and registering
metric tools based on LLM prompts.

Modules:
- prompts: LLM prompts for tool generation
- validator: Validation for generated tool code
- code_fixer: Code regeneration on validation errors
- agent: Main Metric Tool Generator Agent
"""

from .prompts import ToolGenerationPrompts
from .validator import ToolValidator, ValidationResult
from .code_fixer import CodeRegenerator, ErrorInfo
from .agent import MetricToolGeneratorAgent, ToolGenerationResult


class ToolGenerator:
    """
    High-level interface for tool generation.

    Provides simple methods for creating tools from specifications.
    """

    def __init__(self, registry=None):
        """
        Initialize the tool generator.

        Args:
            registry: Optional tool registry for auto-registration
        """
        self.agent = MetricToolGeneratorAgent(registry=registry)
        self.registry = registry

    def create_tool(
        self,
        name,
        description,
        input_fields,
        code_template=None,
        registry=None
    ):
        """
        Create a tool with specified parameters.

        Args:
            name: Tool name
            description: Tool description
            input_fields: Dict of field_name -> (type, default, description)
            code_template: Optional custom code template
            registry: Registry for registration

        Returns:
            Dict with success status and tool info
        """
        # Build input schema
        input_schema_code, input_class_name = self._build_input_schema(name, input_fields)

        # Build tool code
        tool_code = self._build_tool_code(
            name,
            description,
            input_schema_code,
            code_template,
            input_class_name
        )

        # Validate
        validator = ToolValidator()
        result = validator.validate_full(tool_code)

        if result["valid"]:
            # Register if requested
            target_registry = registry or self.registry
            if target_registry:
                self._register_tool(tool_code, target_registry)

        return {
            "success": result["valid"],
            "tool_name": name,
            "code": tool_code,
            "validation": result
        }

    def create_from_template(self, template_name, name, parameters=None):
        """
        Create a tool from a template.

        Args:
            template_name: Name of the template to use
            name: Tool name
            parameters: Parameters for the template

        Returns:
            Dict with success status and tool info
        """
        prompts = ToolGenerationPrompts()
        prompt = prompts.get_template_prompt(template_name, parameters or {})

        result = self.agent.generate_tool(prompt, register=False)

        return {
            "success": result.success,
            "tool_name": result.tool_name or name,
            "code": result.code,
            "validation": result.validation,
            "attempts": result.attempts
        }

    def _build_input_schema(self, name, fields):
        """Build input schema code."""
        # Use consistent naming: PascalCase for class name
        input_class_name = f"{name.title().replace('_', '')}Input"
        lines = [f'class {input_class_name}(ToolInputSchema):']

        for field_name, (field_type, default, description) in fields.items():
            type_str = "int" if field_type == int else "float" if field_type == float else "str"
            default_str = str(default) if not isinstance(default, str) else f'"{default}"'
            lines.append(f'    {field_name}: {type_str} = Field({default_str}, description="{description}")')

        return '\n'.join(lines), input_class_name

    def _build_tool_code(self, name, description, input_schema_code, code_template, input_class_name):
        """Build complete tool code."""
        class_name = f"{name.title().replace('_', '')}Tool"

        if not code_template:
            default_run = '''
    async def run(self, **kwargs) -> dict:
        return {"status": "ok"}
'''
        else:
            # Properly handle the code template
            # Remove leading empty lines and common leading whitespace
            import textwrap
            lines = code_template.strip().split('\n')
            # Remove leading empty lines
            while lines and not lines[0].strip():
                lines.pop(0)
            if lines:
                # Find minimum indentation (ignoring empty lines)
                min_indent = min(len(line) - len(line.lstrip())
                               for line in lines if line.strip())
                # Remove common indentation from all lines
                cleaned_lines = [line[min_indent:] if line.strip() else line
                               for line in lines]
                cleaned_template = '\n'.join(cleaned_lines)
            else:
                cleaned_template = code_template

            default_run = f'''
    async def run(self, **kwargs) -> dict:
        {cleaned_template}
'''

        return f'''from typing import Type
from src.tools.tool_registry import BaseTool, ToolInputSchema
from pydantic import Field

{input_schema_code}

class {class_name}(BaseTool):
    name: str = "{name}"
    description: str = "{description}"
    input_schema: Type[ToolInputSchema] = {input_class_name}
{default_run}
'''

    def _register_tool(self, code, registry):
        """Register a tool in the registry."""
        try:
            from src.tools.tool_registry import BaseTool, ToolInputSchema
            namespace = {
                '__name__': '__tool__',
                'ToolInputSchema': ToolInputSchema,
                'BaseTool': BaseTool,
                'Field': Field,
            }
            exec(code, namespace)

            for obj in namespace.values():
                if isinstance(obj, type) and issubclass(obj, BaseTool) and obj is not BaseTool:
                    registry.register_tool(obj())
                    return True
            return False
        except Exception as e:
            logger.error(f"Registration failed: {e}")
            return False


# Import Field for _register_tool
from pydantic import Field
from loguru import logger


__all__ = [
    "ToolGenerator",
    "ToolGenerationPrompts",
    "ToolValidator",
    "ValidationResult",
    "CodeRegenerator",
    "ErrorInfo",
    "MetricToolGeneratorAgent",
    "ToolGenerationResult"
]
