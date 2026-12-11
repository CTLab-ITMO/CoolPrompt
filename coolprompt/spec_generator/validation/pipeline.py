"""Validation orchestration for generated examples."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from coolprompt.spec_generator.models import (
    DiscardStage,
    DiscardStatus,
    DiscardedExample,
    Example,
    GenerationContext,
)
from coolprompt.spec_generator.validation.dataset_contract import rule_failures
from coolprompt.spec_generator.validation.dataset_validator import (
    DatasetValidator,
    derive_contract,
)
from coolprompt.spec_generator.validation.format import (
    Deduplicator,
    ExampleValidator,
    _normalize_text,
)
from coolprompt.utils.logging_config import logger

Producer = Callable[[int], list[Any]]


class ValidationPipeline:
    """Validate, deduplicate, and top up examples."""

    def __init__(
        self,
        validator: ExampleValidator,
        deduplicator: Deduplicator,
        *,
        max_topup_attempts: int = 10,
        dataset_validator: DatasetValidator | None = None,
        on_discard: Callable[[DiscardedExample], None] | None = None,
    ) -> None:
        """Set up the checks; ``on_discard`` gets each rejected pair, not surplus."""

        if max_topup_attempts < 1:
            raise ValueError("max_topup_attempts must be at least 1")

        self._dataset_validator = dataset_validator
        self._validator = validator
        self._deduplicator = deduplicator
        self._max_topup_attempts = max_topup_attempts
        self._on_discard = on_discard

    def _discard(
        self,
        example: Any,
        status: DiscardStatus,
        stage: DiscardStage,
        reasons: tuple[str, ...] | list[str] = (),
    ) -> None:
        if self._on_discard is None:
            return
        if isinstance(example, Example):
            example = example.model_dump()
        if not isinstance(example, dict):
            example = {"input": example}
        self._on_discard(
            DiscardedExample(
                input=str(example.get("input", "")),
                output=str(example.get("output", "")),
                status=status,
                stage=stage,
                reasons=tuple(reasons),
            )
        )

    def run(
        self,
        producer: Producer,
        context: GenerationContext,
        target_n: int,
        *,
        reset_deduplicator: bool = True,
        accept_candidate: Callable[[Example], bool] | None = None,
        on_accept: Callable[[Example], None] | None = None,
    ) -> list[Example]:
        """Produce, validate, deduplicate, and top up to the target size."""

        if target_n < 0:
            raise ValueError("target_n must be non-negative")
        if target_n == 0:
            return []

        if reset_deduplicator:
            self._deduplicator.reset()

        contract = (
            derive_contract(context.spec, context.seed_examples)
            if self._dataset_validator is not None
            else None
        )
        accepted: list[Example] = []

        for attempt in range(1, self._max_topup_attempts + 1):
            remaining = target_n - len(accepted)
            if remaining <= 0:
                break

            raw = producer(remaining)
            if not raw:
                logger.warning(
                    "Validation round %d/%d produced no examples.",
                    attempt,
                    self._max_topup_attempts,
                )
                continue

            valid, invalid = self._validator.validate(raw, context.spec)
            errors = self._validator.errors
            for i, item in enumerate(invalid):
                self._discard(item, "reject", "format", errors[i : i + 1])

            approved = None
            verdicts: dict[
                tuple[str, str], tuple[DiscardStatus, DiscardStage, tuple[str, ...]]
            ] = {}
            checker_failed = False
            if self._dataset_validator is not None and contract is not None:
                draft = self._deduplicator.copy()
                answers: dict[str, set[str]] = {}
                candidates = []
                for example in valid:
                    if broken := rule_failures(contract, example):
                        verdicts[(example.input, example.output)] = (
                            "reject",
                            "rules",
                            tuple(f"{name}: {why}" for name, why in broken),
                        )
                        continue
                    key, answer = _normalize_text(example.input), _normalize_text(
                        example.output
                    )
                    if key in answers:
                        if answer not in answers[key]:
                            answers[key].add(answer)
                            candidates.append(example)
                    elif len(answers) < remaining:
                        if draft.accept(example):
                            answers[key] = {answer}
                            candidates.append(example)
                        else:
                            verdicts[(example.input, example.output)] = (
                                "reject",
                                "duplicate",
                                ("repeats an accepted or earlier input",),
                            )
                result = self._dataset_validator.validate_batch(
                    context.spec, context.seed_examples, candidates, contract
                )
                approved = {(e.input, e.output) for e in result.accepted}
                for verdict in result.verdicts:
                    if verdict.status != "accept":
                        verdicts[(verdict.example.input, verdict.example.output)] = (
                            "review" if verdict.status == "review" else "reject",
                            "model",
                            verdict.reasons,
                        )
                calls = result.report["calls"]
                checker_failed = (
                    calls["stopped_after_failures"]
                    or 0 < calls["made"] == calls["failed"]
                )

            new: list[Example] = []

            for example in valid:
                if len(new) >= remaining:
                    break

                if accept_candidate is not None and not accept_candidate(example):
                    continue

                if (
                    approved is not None
                    and (example.input, example.output) not in approved
                ):
                    continue

                if not self._deduplicator.accept(example):
                    self._discard(
                        example, "reject", "duplicate", ("repeats an accepted input",)
                    )
                    continue

                new.append(example)

                if on_accept is not None:
                    on_accept(example)

            accepted.extend(new)
            for (input_, output), found in verdicts.items():
                self._discard(Example(input=input_, output=output), *found)

            logger.info(
                "Validation round %d/%d: raw=%d invalid=%d accepted=%d total=%d/%d",
                attempt,
                self._max_topup_attempts,
                len(raw),
                len(invalid),
                len(new),
                len(accepted),
                target_n,
            )

            if checker_failed:
                logger.warning(
                    "The dataset validator stopped after failed model calls; generation stops."
                )
                break

        if len(accepted) < target_n:
            logger.warning(
                "Validation stopped with %d/%d accepted examples.",
                len(accepted),
                target_n,
            )

        return accepted
