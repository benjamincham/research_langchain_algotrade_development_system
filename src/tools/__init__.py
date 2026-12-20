"""
Tools Package

Provides tools for agent interactions with external systems:
- Core Tools: FinancialDataTool, NewsScraperTool
- Tool Registry: Manages tool registration and discovery
- Generator: Dynamic tool generation (Phase 4)
"""

from .tool_registry import BaseTool, ToolInputSchema, ToolRegistry

# Core tools
from .core_tools.financial_data_tool import FinancialDataTool, FinancialDataToolInput
from .core_tools.news_scraper_tool import NewsScraperTool, NewsScraperToolInput

# Generator (Phase 4)
from .generator import (
    ToolGenerator,
    ToolGenerationPrompts,
    ToolValidator,
    ValidationResult,
    CodeRegenerator,
    ErrorInfo,
    MetricToolGeneratorAgent,
    ToolGenerationResult
)

__all__ = [
    # Core
    "BaseTool",
    "ToolInputSchema",
    "ToolRegistry",
    "FinancialDataTool",
    "FinancialDataToolInput",
    "NewsScraperTool",
    "NewsScraperToolInput",
    # Generator
    "ToolGenerator",
    "ToolGenerationPrompts",
    "ToolValidator",
    "ValidationResult",
    "CodeRegenerator",
    "ErrorInfo",
    "MetricToolGeneratorAgent",
    "ToolGenerationResult"
]
