"""Render synthetic-data generation prompts."""

from __future__ import annotations

import json
import random
from collections.abc import Mapping, Sequence
from typing import Any

from coolprompt.spec_generator.distribution import TaskDistribution
from coolprompt.spec_generator.models import Example, GenerationContext
from coolprompt.utils.prompt_templates.snippets_templates import (
    DISTRIBUTION_AWARE_GUIDANCE,
    SEED_FORM_GUIDANCE,
    TAGGED_GENERATION_OUTPUT_CONTRACT,
    TARGETED_GUIDANCE,
)
from coolprompt.utils.enums import Task
from coolprompt.utils.prompt_templates.spec_generator_templates import (
    SPEC_REGULAR_CLASSIFICATION_TEMPLATE,
    SPEC_REGULAR_GENERATION_TEMPLATE,
)

_REGULAR_TEMPLATES: Mapping[Task, str] = {
    Task.CLASSIFICATION: SPEC_REGULAR_CLASSIFICATION_TEMPLATE,
    Task.GENERATION: SPEC_REGULAR_GENERATION_TEMPLATE,
}

_RETURN_MARKER = "\nReturn only:"


def _bullets(items: Sequence[str]) -> str:
    """Render non-empty strings as a Markdown bullet list."""

    return "\n".join(f"- {item.strip()}" for item in items if item.strip()) or "None"


def _distribution_axes(distribution: TaskDistribution) -> str:
    """Render distribution axes and values for a generation prompt."""

    def render_value(value) -> str:
        """Render one axis value with its optional target proportion."""

        target = (
            f" (target≈{value.target_ratio:.1%})"
            if value.target_ratio is not None
            else ""
        )
        return f"  - {value.id}: {value.description}{target}"

    return (
        "\n".join(
            f"- {axis.name} ({axis.strategy.value}): {axis.description}\n"
            + "\n".join(render_value(value) for value in axis.values)
            for axis in distribution.axes
        )
        or "None"
    )


def _target_lines(targets: Sequence[dict[str, Any]]) -> str:
    """Render targeted generation quotas as readable instructions."""

    def render_target(target: dict[str, Any]) -> str:
        """Render one targeted or exploratory generation quota."""

        count = int(target.get("count", 0))
        constraints = target.get("constraints", [])

        if not constraints:
            return f"- {count} exploratory examples with broad variation"

        values = ", ".join(
            f"{item['axis']}={item['value_id']} ({item['description']})"
            for item in constraints
        )
        return f"- {count} examples targeting: {values}"

    return "\n".join(render_target(target) for target in targets) or "None"


def _avoid_lines(avoid: Sequence[dict[str, Any]]) -> str:
    """Render axis values that should not be overproduced."""

    return (
        "\n".join(
            f"- avoid overusing {item['axis']}={item['value_id']}: {item['description']}"
            for item in avoid
        )
        or "None"
    )


def _examples(examples: Sequence[Example], *, ids: bool = False) -> str:
    """Render examples as JSON; with ``ids``, number them S1, S2, ... for reference."""

    if not examples:
        return "None"

    return json.dumps(
        [
            {
                **({"id": f"S{index}"} if ids else {}),
                "input": example.input,
                "output": example.output,
            }
            for index, example in enumerate(examples, start=1)
        ],
        ensure_ascii=False,
        indent=2,
    )


def _form_anchors(pool: Sequence[int], count: int, rng: random.Random) -> list[int]:
    """``count`` seeds from ``pool``, each used once before any repeats."""

    anchors: list[int] = []
    while len(anchors) < count:
        cycle = list(pool)
        rng.shuffle(cycle)
        anchors.extend(cycle)
    return anchors[:count]


def _form_plan(seeds: Sequence[Example], count: int, rng: random.Random) -> str:
    """Assign each example to write a randomly drawn seed whose form it should follow."""

    if not seeds or count <= 0:
        return "None"
    forms = ", ".join(
        f"S{i + 1} ({len(seeds[i].input.split())} words)"
        for i in _form_anchors(range(len(seeds)), count, rng)
    )
    return f"- this batch: write its {count} example(s) in the forms of {forms}"


def _limited_examples(
    examples: Sequence[Example],
    limit: int,
    *,
    latest: bool = False,
) -> str:
    """Render a bounded prefix or suffix of an example sequence."""

    if limit <= 0:
        return "None"
    if latest and limit == 1:
        return _examples(examples[-1:])
    if len(examples) <= limit:
        selected = examples
    elif latest:
        recent = limit // 2
        older = examples[:-recent]
        count = limit - recent
        selected = [older[i * len(older) // count] for i in range(count)] + list(
            examples[-recent:]
        )
    else:
        selected = [examples[i * len(examples) // limit] for i in range(limit)]
    return _examples(selected)


def _insert_guidance(
    base: str,
    guidance: str,
    *,
    output_contract: str | None = None,
) -> str:
    """Insert guidance and optionally replace the final output contract."""

    if not guidance:
        return base

    guidance = guidance.strip()

    if output_contract is not None and _RETURN_MARKER in base:
        body, _ = base.split(_RETURN_MARKER, 1)
        return f"{body.rstrip()}\n\n{guidance}\n\n" f"{output_contract.strip()}\n"

    insert = f"\n\n{guidance}\n"

    return (
        base.replace(_RETURN_MARKER, insert + _RETURN_MARKER, 1)
        if _RETURN_MARKER in base
        else f"{base.rstrip()}{insert}"
    )


class GenerationPromptBuilder:
    """Build regular, distribution-aware, and targeted prompts."""

    def __init__(self, seed: int = 0) -> None:
        self._rng = random.Random(seed)

    def regular(self, context: GenerationContext, n: int) -> str:
        """Build a standard generation prompt for the requested batch size."""

        base = self._render(context, n)
        seeds = context.seed_examples
        if not seeds:
            return base
        plan = _form_plan(seeds, n, self._rng)
        return _insert_guidance(base, SEED_FORM_GUIDANCE.format(form_plan=plan))

    def distribution_aware(
        self,
        context: GenerationContext,
        n: int,
        distribution: TaskDistribution,
        *,
        accepted_examples: Sequence[Example] = (),
    ) -> str:
        """Build exploratory distribution-aware generation."""

        guidance = DISTRIBUTION_AWARE_GUIDANCE.format(
            axes=_distribution_axes(distribution),
            accepted_examples=_limited_examples(
                accepted_examples,
                10,
                latest=True,
            ),
        )

        return _insert_guidance(
            self._render(context, n),
            guidance,
            output_contract=TAGGED_GENERATION_OUTPUT_CONTRACT,
        )

    def targeted(
        self,
        context: GenerationContext,
        n: int,
        distribution: TaskDistribution,
        *,
        targets: Sequence[dict[str, Any]],
        avoid: Sequence[dict[str, Any]] = (),
        accepted_examples: Sequence[Example] = (),
    ) -> str:
        """Build coverage-gap-targeted generation."""
        guidance = TARGETED_GUIDANCE.format(
            axes=_distribution_axes(distribution),
            targets=_target_lines(targets),
            avoid=_avoid_lines(avoid),
            accepted_examples=_limited_examples(accepted_examples, 10, latest=True),
        )
        return _insert_guidance(
            self._render(context, n),
            guidance,
            output_contract=TAGGED_GENERATION_OUTPUT_CONTRACT,
        )

    def _render(self, context: GenerationContext, n: int) -> str:
        """Render the task-specific base template from a generation context."""

        if n < 1:
            raise ValueError(f"n must be at least 1, got {n}.")

        task = context.spec.task
        template = _REGULAR_TEMPLATES.get(task)

        if template is None:
            raise ValueError(f"Unsupported task: {task!r}.")

        return template.format(
            **self._args(context),
            reference_examples=_examples(context.seed_examples, ids=True),
            num_samples=n,
        )

    @staticmethod
    def _args(context: GenerationContext) -> dict[str, str]:
        """Convert TaskSpec fields into template-ready strings."""

        spec = context.spec
        return {
            "description": spec.description,
            "input_format": spec.input_format,
            "output_format": spec.output_format,
            "requirements": _bullets(
                (
                    *spec.requirements,
                    (
                        "Empty output is allowed when correct for the task."
                        if spec.allow_empty_output
                        else "Empty output is not allowed."
                    ),
                )
            ),
            "labels": _bullets(spec.labels or ()),
            "language": spec.language,
        }
