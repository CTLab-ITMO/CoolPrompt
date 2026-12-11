"""Answer forms, free rules, and answer matching for generated examples."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Literal

from coolprompt.spec_generator.models import Example, TaskSpec
from coolprompt.utils.arithmetics import extract_number_from_text

_NUMBER = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
_FLOAT_ARTIFACT = re.compile(r"\.(?=\d{10,}$)\d*(?:0{5,}|9{5,})\d*$")

AnswerKind = Literal["label", "span", "number", "free_text", "unknown"]


@dataclass(frozen=True)
class Rule:
    """One free check: its name, its test, and why an example fails it."""

    name: str
    passes: Callable[[Example], bool] = field(repr=False, compare=False)
    why: str


@dataclass(frozen=True)
class AnswerContract:
    """Answer form and free rules derived from the TaskSpec and the seeds."""

    kind: AnswerKind
    fixed_outputs: tuple[str, ...]
    allow_empty: bool
    rules: tuple[Rule, ...]
    dropped_rules: tuple[str, ...] = ()

    def is_fixed(self, output: str) -> bool:
        """Return whether ``output`` is a fixed answer such as "unanswerable"."""

        value = _clean(output)
        return bool(value) and value in {_clean(v) for v in self.fixed_outputs}

    def describe(self) -> dict:
        """Return the contract as a plain dictionary for reports."""

        return {
            "kind": self.kind,
            "fixed_outputs": list(self.fixed_outputs),
            "allow_empty": self.allow_empty,
            "rules": [r.name for r in self.rules],
            "dropped_rules": list(self.dropped_rules),
        }


_NOT_A_COPY = Rule(
    "output_differs_from_input",
    lambda e: norm(e.output) != norm(e.input),
    "the output repeats the input",
)
_NO_FLOAT_ARTIFACT = Rule(
    "no_float_artifact",
    lambda e: not _FLOAT_ARTIFACT.search(e.output.strip()),
    "the number is a floating-point artifact",
)


def derive_contract(
    spec: TaskSpec, seeds: Sequence[Example | tuple[str, str]]
) -> AnswerContract:
    """Read the answer form and its free checks from the TaskSpec and the seeds."""

    seeds = [as_example(s) for s in seeds]
    allow_empty = spec.allow_empty_output or any(not s.output.strip() for s in seeds)
    kind: AnswerKind = "free_text"
    fixed, rules = (), ()
    if spec.labels:
        allowed = {norm(label) for label in spec.labels}
        kind, rules = "label", (
            Rule(
                "label_in_set",
                lambda e: norm(e.output) in allowed,
                "the label is not one of the task's labels",
            ),
        )
    else:
        answers = [s for s in seeds if _clean(s.output)]
        counts = Counter(_clean(s.output) for s in answers)
        recurring = {
            value
            for value, n in counts.items()
            if n >= max(2, math.ceil(0.15 * len(seeds)))
        }
        form: AnswerKind
        for form, rule in (
            (
                "span",
                Rule(
                    "answer_in_input",
                    _in_input,
                    "the answer does not occur in the input",
                ),
            ),
            (
                "number",
                Rule(
                    "answer_is_number",
                    lambda e: bool(_NUMBER.fullmatch(e.output.strip())),
                    "the answer is not a number",
                ),
            ),
        ):
            broken = [s for s in answers if not rule.passes(s)]
            odd = [s for s in broken if _clean(s.output) not in recurring]
            if odd or len(answers) - len(broken) < 5:
                if len(answers) - len(broken) >= len(odd):
                    kind = "unknown"
                continue
            kind, fixed, rules = (
                form,
                tuple(dict.fromkeys(s.output.strip() for s in broken)),
                (rule,),
            )
            if form == "number":
                rules += (_NO_FLOAT_ARTIFACT,)
            break
    contract = AnswerContract(kind, fixed, allow_empty, (*rules, _NOT_A_COPY))
    failing = {name for s in seeds for name, _ in rule_failures(contract, s)}
    return replace(
        contract,
        rules=tuple(r for r in contract.rules if r.name not in failing),
        dropped_rules=tuple(r.name for r in contract.rules if r.name in failing),
    )


def rule_failures(contract: AnswerContract, example: Example) -> list[tuple[str, str]]:
    """Return (rule name, why) for every free rule the example breaks."""

    if not example.output.strip():
        return [] if contract.allow_empty else [("empty_output", "the output is empty")]
    if contract.is_fixed(example.output):
        return []
    return [
        (rule.name, rule.why) for rule in contract.rules if not rule.passes(example)
    ]


def agree(contract: AnswerContract, first: str, second: str) -> bool:
    """Return whether two answers match under the task's answer form."""

    a, b = _clean(first), _clean(second)
    if (
        not (a and b)
        or contract.kind == "label"
        or contract.is_fixed(a)
        or contract.is_fixed(b)
    ):
        return a == b
    if contract.kind == "number":
        return extract_number_from_text(a) == extract_number_from_text(b)
    tokens = r"(?<!\w)[+-]?\d+(?:[.,]\d+)*|\w+"
    return re.findall(tokens, a) == re.findall(tokens, b)


def _in_input(example: Example) -> bool:
    """Return whether the answer occurs in the input as a whole word or number."""

    answer = _clean(example.output)
    sign_boundary = r"(?<!(?<!\w)[+-])" if answer[:1].isdigit() else ""
    pattern = (
        r"(?<!\w)(?<!\d[.,])" + sign_boundary + re.escape(answer) + r"(?!\w)(?![.,]\d)"
    )
    return bool(answer) and re.search(pattern, norm(example.input)) is not None


def norm(text: str) -> str:
    """Normalize Unicode form, minus signs, case, and spaces."""

    text = unicodedata.normalize("NFKC", str(text)).replace("\u2212", "-")
    return " ".join(text.casefold().split())


def _clean(text: str) -> str:
    """Apply ``norm`` and strip edge punctuation, keeping inner marks as in "3.5"."""

    return norm(text).strip(" \t\n.,;:!?\"'«»“”‘’()[]")


def as_example(item: Example | tuple[str, str]) -> Example:
    """Convert an ``(input, output)`` tuple to an ``Example``."""

    return item if isinstance(item, Example) else Example(input=item[0], output=item[1])
