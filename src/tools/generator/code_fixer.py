"""
Code Regenerator

Handles code regeneration when validation fails.
Implements retry logic with error parsing and fix generation.
"""

import re
from typing import Dict, Optional, Any
from loguru import logger


class ErrorInfo:
    """Parsed error information."""

    def __init__(
        self,
        error_type: str = "",
        message: str = "",
        line: int = None,
        column: int = None,
        name: str = None
    ):
        self.type = error_type
        self.message = message
        self.line = line
        self.column = column
        self.name = name  # For NameError

    def dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "type": self.type,
            "message": self.message,
            "line": self.line,
            "column": self.column,
            "name": self.name
        }

    def __getitem__(self, key: str):
        """Allow dict-like subscript access."""
        return self.dict().get(key)


class CodeRegenerator:
    """
    Handles code regeneration on validation errors.

    Features:
    - Parses error messages from various validation stages
    - Generates fixes using LLM
    - Implements retry logic with max attempts
    """

    def __init__(self, max_retries: int = 3, timeout: float = 30.0, llm_client: Any = None):
        """
        Initialize the code regenerator.

        Args:
            max_retries: Maximum regeneration attempts
            timeout: Timeout for LLM calls
            llm_client: Optional LLM client for code generation
        """
        self.max_retries = max_retries
        self.timeout = timeout
        self.llm_client = llm_client

        # Try to initialize LLM client if not provided
        if self.llm_client is None:
            try:
                from src.core.llm_client import get_default_llm
                self.llm_client = get_default_llm(temperature=0.1)
                logger.info("CodeRegenerator: LLM client initialized")
            except Exception as e:
                logger.warning(f"CodeRegenerator: Could not initialize LLM client: {e}")

    def parse_error(self, error_msg: str) -> ErrorInfo:
        """
        Parse an error message to extract structured information.

        Args:
            error_msg: Error message string

        Returns:
            ErrorInfo with parsed details
        """
        error_info = ErrorInfo(message=error_msg)

        # SyntaxError: invalid syntax (line 10, column 45)
        syntax_match = re.search(
            r"SyntaxError:\s*(.+?)\s*\(line\s*(\d+)(?:,\s*column\s*(\d+))?\)",
            error_msg
        )
        if syntax_match:
            error_info.type = "SyntaxError"
            error_info.message = syntax_match.group(1).strip()
            error_info.line = int(syntax_match.group(2))
            if syntax_match.group(3):
                error_info.column = int(syntax_match.group(3))
            logger.debug(f"Parsed SyntaxError at line {error_info.line}")
            return error_info

        # NameError: name 'X' is not defined
        name_match = re.search(
            r"NameError:\s*name\s*['\"](.+?)['\"]\s*is\s*not\s*defined",
            error_msg
        )
        if name_match:
            error_info.type = "NameError"
            error_info.name = name_match.group(1)
            error_info.message = f"'{error_info.name}' is not defined"
            logger.debug(f"Parsed NameError: {error_info.name}")
            return error_info

        # AttributeError: 'X' object has no attribute 'Y'
        attr_match = re.search(
            r"AttributeError:\s*['\"](.+?)['\"]\s*object\s*has\s*no\s*attribute\s*['\"](.+?)['\"]",
            error_msg
        )
        if attr_match:
            error_info.type = "AttributeError"
            error_info.message = f"Missing attribute '{attr_match.group(2)}' on '{attr_match.group(1)}'"
            logger.debug(f"Parsed AttributeError: {attr_match.group(1)}.{attr_match.group(2)}")
            return error_info

        # TypeError: X() missing 1 required positional argument
        type_match = re.search(
            r"TypeError:\s*(.+)",
            error_msg
        )
        if type_match:
            error_info.type = "TypeError"
            error_info.message = type_match.group(1).strip()
            logger.debug(f"Parsed TypeError: {error_info.message}")
            return error_info

        # ValueError: ...
        value_match = re.search(
            r"ValueError:\s*(.+)",
            error_msg
        )
        if value_match:
            error_info.type = "ValueError"
            error_info.message = value_match.group(1).strip()
            logger.debug(f"Parsed ValueError: {error_info.message}")
            return error_info

        # IndentationError
        if "IndentationError" in error_msg:
            error_info.type = "IndentationError"
            error_info.message = error_msg
            logger.debug("Parsed IndentationError")
            return error_info

        # Default
        logger.debug(f"Unknown error type: {error_msg}")
        return error_info

    def generate_fix_prompt(self, error_info: ErrorInfo, code: str) -> str:
        """
        Generate a prompt for fixing the error.

        Args:
            error_info: Parsed error information
            code: The code with the error

        Returns:
            Fix prompt string
        """
        base_prompt = f"""Fix the following error in the tool code:

Error: {error_info.message}
Type: {error_info.type}
"""

        if error_info.line:
            base_prompt += f"Location: Line {error_info.line}"
            if error_info.column:
                base_prompt += f", Column {error_info.column}"

        base_prompt += f"""

Code with error:
```python
{code}
```

Provide the corrected code only. No explanations.
"""

        return base_prompt

    def regenerate(self, code: str, error_msg: str) -> str:
        """
        Regenerate code to fix an error.

        Args:
            code: The code with errors
            error_msg: The error message

        Returns:
            Fixed code, or original code if fix failed
        """
        error_info = self.parse_error(error_msg)
        fix_prompt = self.generate_fix_prompt(error_info, code)

        try:
            # Use LLM to generate fix
            llm = self.llm_client
            if llm is None:
                logger.warning("No LLM client available for code regeneration")
                return code

            response = llm.generate(fix_prompt, max_tokens=1000, temperature=0.1)

            # Extract code from response
            fixed_code = self._extract_code(response)

            if fixed_code:
                logger.info(f"Generated fix for {error_info.type}")
                return fixed_code
            else:
                logger.warning("Failed to extract code from LLM response")
                return code

        except Exception as e:
            logger.error(f"Error during code regeneration: {e}")
            return code

    def generate_with_retry(
        self,
        code: str,
        error_msg: str,
        max_retries: Optional[int] = None,
        on_success: Optional[callable] = None
    ) -> Dict[str, Any]:
        """
        Generate code with retry logic.

        Args:
            code: Initial code
            error_msg: Error message from validation
            max_retries: Override for max retries
            on_success: Callback when regeneration succeeds

        Returns:
            Dict with success status, code, attempts count
        """
        if max_retries is None:
            max_retries = self.max_retries

        current_code = code
        attempts = 0
        last_error = error_msg

        while attempts < max_retries:
            attempts += 1
            logger.info(f"Generation attempt {attempts}/{max_retries}")

            # Attempt to fix
            fixed_code = self.regenerate(current_code, last_error)

            if fixed_code == current_code:
                # No change made
                if attempts >= max_retries:
                    break
                continue

            # Validate the fixed code
            from src.tools.generator.validator import ToolValidator
            validator = ToolValidator()
            result = validator.validate_syntax(fixed_code)

            if result.valid:
                # Success!
                logger.info(f"Code regeneration successful on attempt {attempts}")

                if on_success:
                    on_success(fixed_code)

                return {
                    "success": True,
                    "code": fixed_code,
                    "attempts": attempts,
                    "original_code": code
                }

            # Still has errors, continue retrying
            last_error = result.errors[0] if result.errors else "Unknown validation error"
            current_code = fixed_code

        # Failed after all retries
        logger.error(f"Code regeneration failed after {max_retries} attempts")

        return {
            "success": False,
            "code": current_code,
            "attempts": attempts,
            "original_code": code,
            "error": last_error
        }

    def _extract_code(self, response: str) -> Optional[str]:
        """
        Extract Python code from LLM response.

        Args:
            response: LLM response string

        Returns:
            Extracted code, or None if extraction failed
        """
        # Check for code blocks
        code_block_match = re.search(
            r'```python?\n(.*?)```',
            response,
            re.DOTALL
        )

        if code_block_match:
            return code_block_match.group(1).strip()

        # Check for just code (no block)
        lines = response.strip().split('\n')
        if lines and 'class ' in lines[0]:
            return response.strip()

        return None

    def apply_common_fixes(self, code: str, error_info: ErrorInfo) -> str:
        """
        Apply common fixes without LLM for known patterns.

        Args:
            code: Code to fix
            error_info: Parsed error info

        Returns:
            Fixed code
        """
        lines = code.split('\n')

        if error_info.type == "SyntaxError":
            # Check for common syntax issues
            for i, line in enumerate(lines):
                # Fix missing closing brackets
                if line.count('(') > line.count(')'):
                    pass  # Let LLM handle this

        elif error_info.type == "NameError":
            # Add common imports or definitions
            if error_info.name == "Field":
                # Add Field import
                if "from pydantic import" not in code:
                    lines.insert(0, "from pydantic import Field")

        return '\n'.join(lines)
