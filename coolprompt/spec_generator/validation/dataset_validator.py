"""Dataset validation: free rules, blind model answers, and a judge."""

from __future__ import annotations

import json
import random
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from operator import eq
from typing import Any, Literal

from coolprompt.spec_generator.models import Example, TaskSpec
from coolprompt.spec_generator.validation.dataset_contract import (
    AnswerContract,
    agree,
    as_example,
    derive_contract,
    rule_failures,
)
from coolprompt.spec_generator.validation.format import _normalize_text
from coolprompt.utils.prompt_templates.dataset_validation_templates import (
    ANSWER_JUDGE_TEMPLATE,
    BLIND_ANSWER_TEMPLATE,
)

__all__ = [
    "AnswerContract",
    "DatasetValidator",
    "ValidationResult",
    "Verdict",
    "derive_contract",
]

Status = Literal["accept", "reject", "review"]
_STATUS_OF_STATE: dict[str, Status] = {"rejected": "reject", "review": "review"}


@dataclass(frozen=True)
class Verdict:
    """Final status of one example with the reasons that led to it."""

    example: Example
    status: Status
    reasons: tuple[str, ...] = ()
    model_check: str = "not_checked"
    """agreed, judged_correct, rejected, review, or not_checked."""


@dataclass
class ValidationResult:
    """Verdicts in the input order and a report of what each step did."""

    verdicts: list[Verdict]
    report: dict

    @property
    def accepted(self) -> list[Example]:
        """Return the accepted examples."""

        return [v.example for v in self.verdicts if v.status == "accept"]

    @property
    def rejected(self) -> list[Example]:
        """Return the rejected examples."""

        return [v.example for v in self.verdicts if v.status == "reject"]

    @property
    def review(self) -> list[Example]:
        """Return the examples left for review."""

        return [v.example for v in self.verdicts if v.status == "review"]


@dataclass
class _Calls:
    """Model calls of one validation; three failed calls in a row stop the check."""

    made: int = 0
    failed: int = 0
    failed_in_row: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def stopped(self) -> bool:
        """Return whether repeated failures stopped the check."""

        return self.failed_in_row >= 3

    def record(self, error: str | None) -> None:
        """Count one call and its error, if any."""

        self.made += 1
        if error:
            self.failed += 1
            self.failed_in_row += 1
            self.errors.append(error)
        else:
            self.failed_in_row = 0


@dataclass
class DatasetValidator:
    """Validate generated examples with free rules and an optional model check."""

    model: Any | None = None
    batch_size: int = 5
    references: int = 6
    """Seeds shown to the model as solved examples."""
    seed: int = 0

    def validate(
        self,
        spec: TaskSpec,
        seeds: Sequence[Example | tuple[str, str]],
        examples: Sequence[Example | tuple[str, str]],
    ) -> ValidationResult:
        """Return one verdict per example and a report."""

        seeds = [as_example(s) for s in seeds]
        examples = [as_example(e) for e in examples]
        contract = derive_contract(spec, seeds)
        result = self.validate_batch(spec, seeds, examples, contract)
        seen: set[str] = set()
        for i, verdict in enumerate(result.verdicts):
            if verdict.status != "accept":
                continue
            key = _normalize_text(verdict.example.input)
            if key in seen:
                result.verdicts[i] = Verdict(
                    verdict.example,
                    "reject",
                    ("duplicate_input: already accepted",),
                    verdict.model_check,
                )
                failures = result.report["rule_failures"]
                failures["duplicate_input"] = failures.get("duplicate_input", 0) + 1
            seen.add(key)
        result.report["counts"] = dict(Counter(v.status for v in result.verdicts))
        return result

    def validate_batch(
        self,
        spec: TaskSpec,
        seeds: Sequence[Example],
        examples: Sequence[Example],
        contract: AnswerContract,
    ) -> ValidationResult:
        """Check examples in order; the caller owns the index of accepted inputs."""

        reasons = [rule_failures(contract, e) for e in examples]
        failures = Counter(name for found in reasons for name, _ in found)
        calls = _Calls()
        passed = [i for i, found in enumerate(reasons) if not found]
        representatives: dict[tuple[str, str], int] = {}
        source: dict[int, int] = {}
        for i in passed:
            example = examples[i]
            source[i] = representatives.setdefault((example.input, example.output), i)
        states, model_report = self._model_check(
            spec, seeds, contract, examples, list(representatives.values()), calls
        )

        def verdict(i: int, example: Example) -> Verdict:
            """Combine free-rule failures and the model state into a verdict."""

            if reasons[i]:
                return Verdict(
                    example,
                    "reject",
                    tuple(f"{name}: {why}" for name, why in reasons[i]),
                )
            state, note = states.get(source[i], ("not_checked", None))
            status = _STATUS_OF_STATE.get(state, "accept")
            return Verdict(example, status, (note,) if note else (), state)

        verdicts = [verdict(i, example) for i, example in enumerate(examples)]
        return ValidationResult(
            verdicts, _report(contract, verdicts, failures, model_report, calls)
        )

    def _model_check(
        self,
        spec: TaskSpec,
        seeds: Sequence[Example],
        contract: AnswerContract,
        examples: Sequence[Example],
        passed: list[int],
        calls: _Calls,
    ) -> tuple[dict[int, tuple[str, str | None]], dict]:
        """Answer blindly, then send disagreements and flagged inputs to the judge."""

        if self.model is None:
            return {}, {"skipped": "no model"}
        if contract.kind == "free_text":
            return {}, {"skipped": "free-text outputs get the free checks only"}

        task, references = _task_block(spec, contract), seeds[: self.references]
        blind = self._blind(task, references, [(i, examples[i]) for i in passed], calls)
        agreed = {
            i
            for i in blind
            if blind[i]["input_ok"]
            and agree(contract, blind[i]["output"], examples[i].output)
        }
        disputed = [
            (i, examples[i], blind[i]["output"])
            for i in passed
            if i in blind and i not in agreed
        ]
        states = {i: ("agreed", None) for i in agreed} | self._judge(
            task, references, contract, disputed, calls
        )
        states |= {
            i: ("review", "the model check gave no decision")
            for i in passed
            if i not in states
        }
        return states, {
            "candidates": len(passed),
            "outcomes": dict(Counter(state for state, _ in states.values())),
        }

    def _blind(
        self,
        task: str,
        references: Sequence[Example],
        items: list[tuple[int, Example]],
        calls: _Calls,
    ) -> dict[int, dict]:
        """Ask the model to answer inputs without the proposed outputs."""

        def prompt(batch: list[tuple[int, Example]]) -> str:
            """Render one batch of inputs."""

            rows = [{"id": str(i), "input": e.input} for i, e in batch]
            return BLIND_ANSWER_TEMPLATE.format(
                task=task,
                references=_render_examples(references),
                inputs=json.dumps(rows, ensure_ascii=False),
            )

        def read(item: dict) -> dict | None:
            """Parse one blind answer, or return None if it is malformed."""

            output = item.get("output")
            if type(output) not in (str, int, float):
                return None
            ok = item.get("input_ok", True)
            if isinstance(ok, str):
                ok = {"true": True, "false": False}.get(ok.strip().lower())
            if type(ok) is not bool:
                return None
            return {"output": str(output), "input_ok": ok}

        return self._run(items, prompt, read, calls)

    def _judge(
        self,
        task: str,
        references: Sequence[Example],
        contract: AnswerContract,
        disputed: list[tuple[int, Example, str]],
        calls: _Calls,
    ) -> dict[int, tuple[str, str | None]]:
        """Show both answers in random order; the judge names the right one by text."""

        rng = random.Random(self.seed)
        proposed_first = {i: rng.random() < 0.5 for i, _, _ in disputed}

        def prompt(batch: list[tuple[int, tuple[Example, str]]]) -> str:
            """Render one batch of answer pairs."""

            rows = []
            for i, (example, blind) in batch:
                a, b = (
                    (example.output, blind)
                    if proposed_first[i]
                    else (blind, example.output)
                )
                rows.append(
                    {"id": str(i), "input": example.input, "answer_a": a, "answer_b": b}
                )
            return ANSWER_JUDGE_TEMPLATE.format(
                task=task,
                references=_render_examples(references),
                items=json.dumps(rows, ensure_ascii=False),
            )

        raw = self._run(
            [(i, (e, b)) for i, e, b in disputed],
            prompt,
            _read_verdict,
            calls,
            same=lambda x, y: x[0] == y[0] and (x[0] != "one" or x[2] == y[2]),
        )
        examples = {i: (e.output, b) for i, e, b in disputed}
        states: dict[int, tuple[str, str | None]] = {}
        for i, (verdict, reason, answer) in raw.items():
            if verdict == "one":
                proposed, blind = (agree(contract, answer, x) for x in examples[i])
                verdict = "both" if proposed else "neither" if blind else "unsure"
                reason = (
                    reason
                    if proposed or blind
                    else f"the judge's answer {answer!r} matches neither answer"
                )
            if verdict == "both":
                states[i] = ("judged_correct", None)
            elif verdict == "unsure":
                states[i] = ("review", f"judge unsure: {reason}")
            else:
                why = (
                    "the input is not a proper input of the task"
                    if verdict == "bad_input"
                    else "wrong answer"
                )
                states[i] = ("rejected", f"{why}: {reason or verdict}")
        return states

    def _run(
        self,
        items: Sequence[tuple[int, Any]],
        build_prompt: Callable[[list[tuple[int, Any]]], str],
        read: Callable[[dict], Any],
        calls: _Calls,
        same: Callable[[Any, Any], bool] = eq,
    ) -> dict[int, Any]:
        """Send items in batches and retry unanswered items once."""

        results: dict[int, Any] = {}
        for _ in range(2):
            todo = [item for item in items if item[0] not in results]
            for start in range(0, len(todo), self.batch_size):
                if calls.stopped:
                    return results
                batch = todo[start : start + self.batch_size]
                answers = _answers_by_id(
                    self._invoke(build_prompt(batch), calls), read, same
                )
                values = {key: answers.get(str(key)) for key, _ in batch}
                results |= {
                    key: value for key, value in values.items() if value is not None
                }
        return results

    def _invoke(self, prompt: str, calls: _Calls) -> dict | None:
        """Call the model once and parse the reply; record failures and return None."""

        try:
            parsed = _json_of(self.model.invoke(prompt))
        except Exception as error:
            calls.record(f"{type(error).__name__}: {error}"[:200])
            return None
        calls.record(None)
        return parsed


def _report(
    contract: AnswerContract,
    verdicts: list[Verdict],
    failures: Counter,
    model_report: dict,
    calls: _Calls,
) -> dict:
    """Summarize the contract, verdicts, rule failures, and model calls."""

    return {
        "contract": contract.describe(),
        "counts": dict(Counter(v.status for v in verdicts)),
        "rule_failures": dict(failures),
        "model_check": model_report,
        "calls": {
            "made": calls.made,
            "failed": calls.failed,
            "errors": calls.errors[:5],
            "stopped_after_failures": calls.stopped,
        },
    }


def _task_block(spec: TaskSpec, contract: AnswerContract) -> str:
    """Render the task description shown to the checker model."""

    lines = [
        f"Task: {spec.description}",
        f"Input format: {spec.input_format}",
        f"Output format: {spec.output_format}",
    ]
    if spec.requirements:
        lines.append("Requirements:\n" + "\n".join(f"- {r}" for r in spec.requirements))
    if spec.labels:
        lines.append(f"Valid labels: {', '.join(spec.labels)}")
    if contract.fixed_outputs:
        lines.append(
            "Fixed outputs used by the real examples: "
            + ", ".join(
                json.dumps(v, ensure_ascii=False) for v in contract.fixed_outputs
            )
        )
    return "\n".join(lines)


def _read_verdict(item: dict) -> tuple[str, str, str] | None:
    """Parse one judge verdict, or return None if it is malformed."""

    verdict = str(item.get("verdict", "")).strip().lower()
    answer = str(item.get("correct_answer") or "").strip()
    if verdict not in ("one", "both", "neither", "bad_input", "unsure") or (
        verdict == "one" and not answer
    ):
        return None
    return verdict, str(item.get("reason", "")).strip(), answer


def _answers_by_id(
    parsed: Any,
    read: Callable[[dict], Any],
    same: Callable[[Any, Any], bool],
) -> dict[str, Any]:
    """Keep one unambiguous decision per id, allowing repeated replies."""

    results = parsed.get("results") if isinstance(parsed, dict) else None
    answers: dict[str, Any] = {}
    if isinstance(results, list):
        for row in results:
            if not isinstance(row, dict) or "id" not in row:
                continue
            key = str(row["id"])
            decision = read(row)
            if key in answers and (
                answers[key] is None
                or decision is None
                or not same(answers[key], decision)
            ):
                answers[key] = None
            else:
                answers[key] = decision
    return answers


def _render_examples(examples: Sequence[Example]) -> str:
    """Render reference examples as JSON lines."""

    return (
        "\n".join(
            json.dumps({"input": e.input, "output": e.output}, ensure_ascii=False)
            for e in examples
        )
        or "None"
    )


def _json_of(response: Any) -> dict:
    """Return the first JSON object in a model reply or plain text."""

    content = getattr(response, "content", response)
    if isinstance(content, list):
        content = "".join(
            p.get("text", "") if isinstance(p, dict) else str(p) for p in content
        )
    text = str(content)
    return json.JSONDecoder().raw_decode(text, text.index("{"))[0]
