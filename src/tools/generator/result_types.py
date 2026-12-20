"""
Validation Result

Simple dataclass for validation results.
"""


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
