"""Validated models for synthetic-data generation."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from coolprompt.utils.enums import Task


class StrictModel(BaseModel):
    """Immutable model that rejects unknown fields."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
    )


class Example(StrictModel):
    """One generated or seed example."""

    input: str = Field(min_length=1)
    output: str


class TaskSpec(StrictModel):
    """Complete contract for generation and validation."""

    task: Task
    description: str = Field(min_length=1)
    input_format: str = Field(min_length=1)
    output_format: str = Field(min_length=1)
    requirements: tuple[str, ...] = ()
    labels: tuple[str, ...] | None = None
    language: str = Field(default="English", min_length=1)
    allow_empty_output: bool = False

    @field_validator("requirements", "labels")
    @classmethod
    def normalize_collections(
        cls, values: tuple[str, ...] | None
    ) -> tuple[str, ...] | None:
        if values is None:
            return None

        unique: dict[str, str] = {}

        for item in values:
            if value := item.strip():
                unique.setdefault(value.casefold(), value)

        return tuple(unique.values())

    @model_validator(mode="after")
    def validate_labels(self) -> "TaskSpec":
        if self.task == Task.CLASSIFICATION and not self.labels:
            raise ValueError("Classification tasks require at least one label.")

        if self.task != Task.CLASSIFICATION and self.labels is not None:
            raise ValueError("Labels are only valid for classification tasks.")

        return self


class TaskSpecDraft(BaseModel):
    """Optional overrides for an inferred TaskSpec."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    task: Task | None = None
    description: str | None = Field(default=None, min_length=1)
    input_format: str | None = Field(default=None, min_length=1)
    output_format: str | None = Field(default=None, min_length=1)
    requirements: tuple[str, ...] | None = None
    labels: tuple[str, ...] | None = None
    language: str | None = Field(default=None, min_length=1)
    allow_empty_output: bool | None = None

    @property
    def is_empty(self) -> bool:
        """Return whether no override fields were provided."""

        return not self.model_fields_set

    def overrides(self) -> dict[str, Any]:
        """Return explicitly provided override fields."""

        return self.model_dump(exclude_unset=True)


class GenerationContext(StrictModel):
    """Context shared across generation stages."""

    spec: TaskSpec
    dataset_name: str | None = None
    seed_examples: tuple[Example, ...] = ()


DiscardStatus = Literal["reject", "review"]
DiscardStage = Literal["format", "rules", "model", "duplicate"]


class DiscardedExample(StrictModel):
    """A generated pair left out of the dataset, with the check that left it out and why."""

    input: str
    output: str
    status: DiscardStatus
    """review: the model check gave no decision; the pair may be correct."""
    stage: DiscardStage
    reasons: tuple[str, ...] = ()


class GenerationResult(StrictModel):
    """Final generated dataset."""

    examples: tuple[Example, ...]
    context: GenerationContext
    discarded: tuple[DiscardedExample, ...] = ()
    """Pairs that failed a check during generation; surplus pairs are not listed."""

    @property
    def dataset(self) -> list[str]:
        """Return generated input values."""

        return [example.input for example in self.examples]

    @property
    def target(self) -> list[str]:
        """Return generated output values."""

        return [example.output for example in self.examples]
