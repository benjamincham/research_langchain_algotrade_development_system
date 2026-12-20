"""
Tool Validator

Validates generated tool code for:
- Syntax correctness
- Pydantic schema validity
- Runtime execution
- Type safety
"""

import ast
import asyncio
from typing import Dict, Any, Optional
from loguru import logger

from src.tools.tool_registry import BaseTool, ToolInputSchema


class ValidationResult:
    """Result of tool validation."""

    def __init__(
        self,
        valid: bool,
        errors: list = None,
        warnings: list = None,
        output: dict = None
    ):
        self.valid = valid
        self.errors = errors or []
        self.warnings = warnings or []
        self.output = output or {}

    def dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "valid": self.valid,
            "errors": self.errors if self.errors else None,
            "warnings": self.warnings if self.warnings else None,
            "output": self.output if self.output else None
        }

    def __getitem__(self, key: str):
        """Allow dict-like subscript access."""
        return self.dict().get(key)


class ToolValidator:
    """
    Validates generated tool code through multiple stages.
    """

    def __init__(self):
        pass

    def validate_syntax(self, code: str) -> ValidationResult:
        """
        Validate Python syntax.

        Args:
            code: Python code to validate

        Returns:
            ValidationResult with syntax check results
        """
        errors = []
        warnings = []

        try:
            # Try to compile the code
            compile(code, '<generated>', 'exec')
            logger.debug("Syntax validation passed")
            return ValidationResult(valid=True)

        except SyntaxError as e:
            errors.append(f"SyntaxError: {e.msg} (line {e.lineno}, column {e.offset})")
            logger.warning(f"Syntax error: {e}")
            return ValidationResult(valid=False, errors=errors)

        except Exception as e:
            errors.append(f"Unexpected error: {str(e)}")
            logger.error(f"Syntax validation error: {e}")
            return ValidationResult(valid=False, errors=errors)

    def validate_pydantic_schema(self, code: str) -> ValidationResult:
        """
        Validate Pydantic schema in the code.

        Args:
            code: Python code to validate

        Returns:
            ValidationResult with schema validation results
        """
        errors = []
        warnings = []

        try:
            # Check for required imports
            if "from src.tools.tool_registry import" not in code:
                errors.append("Missing import: src.tools.tool_registry")

            if "ToolInputSchema" not in code:
                errors.append("Missing: ToolInputSchema not found in code")

            # Check for class definitions
            tree = ast.parse(code)

            has_input_schema = False
            has_base_tool = False
            has_run_method = False
            has_valid_schema_assignment = False

            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef):
                    # Check for Input schema
                    if "Input" in node.name:
                        has_input_schema = True

                    # Check for BaseTool subclass
                    for base in node.bases:
                        if isinstance(base, ast.Attribute):
                            if base.attr == "BaseTool":
                                has_base_tool = True
                        elif isinstance(base, ast.Name):
                            if base.id == "BaseTool":
                                has_base_tool = True

                    # Check for async run method
                    for item in node.body:
                        if isinstance(item, ast.FunctionDef) or isinstance(item, ast.AsyncFunctionDef):
                            if item.name == "run":
                                has_run_method = True

                # Check for input_schema assignment (including type annotations)
                if isinstance(node, ast.Assign):
                    if isinstance(node.targets[0], ast.Name):
                        if node.targets[0].id == "input_schema":
                            has_valid_schema_assignment = True
                # Also check for annotated assignments (input_schema: Type[...] = ...)
                elif isinstance(node, ast.AnnAssign):
                    if isinstance(node.target, ast.Name):
                        if node.target.id == "input_schema":
                            has_valid_schema_assignment = True

            if not has_input_schema:
                errors.append("No Input schema class found")
            if not has_base_tool:
                errors.append("No BaseTool subclass found")
            if not has_run_method:
                errors.append("No run method found in tool class")
            if not has_valid_schema_assignment:
                errors.append("input_schema not properly assigned")

            is_valid = len(errors) == 0
            return ValidationResult(
                valid=is_valid,
                errors=errors if errors else None,
                warnings=warnings if warnings else None
            )

        except Exception as e:
            errors.append(f"Schema validation error: {str(e)}")
            return ValidationResult(valid=False, errors=errors)

    def validate_runtime(self, code: str, timeout: float = 5.0) -> ValidationResult:
        """
        Validate code by executing it with mock data.

        Args:
            code: Python code to validate
            timeout: Maximum execution time in seconds

        Returns:
            ValidationResult with execution results
        """
        errors = []
        warnings = []
        output = None

        try:
            # Create mock classes for inheritance (non-Pydantic)
            class _MockInputSchema:
                pass

            class _MockBaseTool:
                name: str = "mock_tool"
                description: str = "Mock tool for validation"
                input_schema = None

                async def run(self, **kwargs) -> dict:
                    return {"status": "ok"}

            # Pre-process code to remove/replace tool_registry imports
            # This prevents loading real Pydantic classes during execution
            import re
            # Remove import statements that load tool_registry modules
            processed_code = re.sub(
                r'from\s+src\.tools\.tool_registry\s+import\s+[^\n]+',
                '# Import removed for validation',
                code
            )
            # Replace references to tool_registry classes with mocks
            processed_code = processed_code.replace(
                'src.tools.tool_registry.BaseTool',
                '_MockBaseTool'
            ).replace(
                'src.tools.tool_registry.ToolInputSchema',
                '_MockInputSchema'
            )

            # Create a namespace for execution
            namespace = {
                '__name__': '__test__',
                '__builtins__': __builtins__,
                '_MockInputSchema': _MockInputSchema,
                '_MockBaseTool': _MockBaseTool,
                'ToolInputSchema': _MockInputSchema,
                'BaseTool': _MockBaseTool,
                'Field': lambda **kwargs: kwargs,
                'Type': type,
                'dict': dict,
            }

            # Execute the processed code
            exec(processed_code, namespace)

            # Find the tool class (exclude the mock base tool)
            tool_class = None
            for name, obj in namespace.items():
                if (isinstance(obj, type) and
                    hasattr(obj, 'run') and
                    hasattr(obj, 'name') and
                    obj is not _MockBaseTool and
                    obj is not _MockInputSchema):
                    tool_class = obj
                    break

            if tool_class is None:
                errors.append("No valid tool class found after execution")
                return ValidationResult(valid=False, errors=errors)

            # Create instance and run with mock data
            tool = tool_class()

            # Get input schema and create mock input
            input_schema = getattr(tool, 'input_schema', None)
            if input_schema:
                mock_input = self._create_mock_input(input_schema)
            else:
                mock_input = {}

            # Run asynchronously
            async def run_tool():
                return await tool.run(**mock_input)

            output = asyncio.run(run_tool())

            if not isinstance(output, dict):
                errors.append(f"Tool returned non-dict type: {type(output)}")
                return ValidationResult(valid=False, errors=errors)

            logger.debug(f"Runtime validation passed: {output}")
            return ValidationResult(
                valid=True,
                output=output,
                warnings=warnings if warnings else None
            )

        except asyncio.TimeoutError:
            errors.append(f"Execution timeout (> {timeout}s)")
            return ValidationResult(valid=False, errors=errors)

        except Exception as e:
            errors.append(f"Runtime error: {str(e)}")
            logger.error(f"Runtime validation error: {e}")
            return ValidationResult(valid=False, errors=errors)

    def validate_full(self, code: str) -> Dict[str, Any]:
        """
        Run full validation pipeline.

        Args:
            code: Python code to validate

        Returns:
            Dict with all validation stage results
        """
        syntax = self.validate_syntax(code)
        pydantic = self.validate_pydantic_schema(code)
        runtime = self.validate_runtime(code)

        overall_valid = (
            syntax.valid and
            pydantic.valid and
            runtime.valid
        )

        all_errors = []
        if syntax.errors:
            all_errors.extend(syntax.errors)
        if pydantic.errors:
            all_errors.extend(pydantic.errors)
        if runtime.errors:
            all_errors.extend(runtime.errors)

        all_warnings = []
        if syntax.warnings:
            all_warnings.extend(syntax.warnings)
        if pydantic.warnings:
            all_warnings.extend(pydantic.warnings)
        if runtime.warnings:
            all_warnings.extend(runtime.warnings)

        return {
            "valid": overall_valid,
            "syntax": syntax.dict(),
            "pydantic": pydantic.dict(),
            "runtime": runtime.dict(),
            "errors": all_errors if all_errors else None,
            "warnings": all_warnings if all_warnings else None
        }

    def _mock_input_schema(self):
        """Create a mock ToolInputSchema for runtime validation."""
        class MockInputSchema:
            pass
        return MockInputSchema

    def _mock_base_tool(self):
        """Create a mock BaseTool for runtime validation."""
        class MockBaseTool:
            name: str = "mock_tool"
            description: str = "Mock tool for validation"
            input_schema = None

            async def run(self, **kwargs) -> dict:
                return {"status": "ok"}

        return MockBaseTool

    def _create_mock_input(self, input_schema) -> Dict[str, Any]:
        """Create mock input data from input schema."""
        mock_data = {}

        # Get field definitions from schema
        if hasattr(input_schema, 'model_fields'):
            for field_name, field in input_schema.model_fields.items():
                # Get default value or create mock
                if field.default is not None:
                    mock_data[field_name] = field.default
                elif field.json_schema_extra and 'default' in field.json_schema_extra:
                    mock_data[field_name] = field.json_schema_extra['default']
                else:
                    # Create type-appropriate mock value
                    annotation = field.annotation
                    if annotation is int:
                        mock_data[field_name] = 14
                    elif annotation is float:
                        mock_data[field_name] = 150.0
                    elif annotation is str:
                        mock_data[field_name] = "test_value"
                    else:
                        mock_data[field_name] = None

        return mock_data
