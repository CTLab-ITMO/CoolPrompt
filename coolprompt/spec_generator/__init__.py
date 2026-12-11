"""Synthetic-data specification and generation API."""

from .generator import SyntheticDataGenerator
from .models import (
    DiscardedExample,
    Example,
    GenerationContext,
    GenerationResult,
    TaskSpec,
    TaskSpecDraft,
)
from .prompt_builder import GenerationPromptBuilder
from .schemas import TaskExample, TaskExamples
from .spec_builder import SpecBuilder, generate_problem_description
from .validation import Deduplicator, ExampleValidator, ValidationPipeline

__all__ = [
    "Deduplicator",
    "DiscardedExample",
    "Example",
    "ExampleValidator",
    "GenerationContext",
    "GenerationPromptBuilder",
    "GenerationResult",
    "generate_problem_description",
    "SpecBuilder",
    "SyntheticDataGenerator",
    "TaskSpec",
    "TaskSpecDraft",
    "TaskExample",
    "TaskExamples",
    "ValidationPipeline",
]
