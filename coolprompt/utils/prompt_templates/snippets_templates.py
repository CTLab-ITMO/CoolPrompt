"""Prompt guidance for distribution-aware synthetic data generation.

Defines shared quality, diversity, tagging, verification, coverage, and targeted
generation instructions, plus the tagged JSON output contract.
"""

from __future__ import annotations

TAGGED_GENERATION_OUTPUT_CONTRACT = (
    "Return only:\n"
    '{"examples": [{"input": "string", "output": "string", '
    '"axis_tags": {"axis_name": "value_id"}}]}\n'
)

_ROLE = """
Role:
You are a senior data engineer building high-quality supervised training data.
Every example must be correct, realistic, and suitable for model training.
"""

_ROLE_TARGETED = """
Role:
You are a senior data engineer building high-quality supervised training data.
Every example must be correct, realistic, and suitable for model training.
You are now closing specific gaps in the dataset's coverage.

Task axes (dimensions of variation):
<axes>
{axes}
</axes>
"""

_COVERAGE = """
Coverage:
Use the task axes below as dimensions of variation for this batch.

<axes>
{axes}
</axes>
"""

_TARGETS = """
Targets for this batch (counts apply to this request only).

<targets>
{targets}
</targets>

Each target describes one group of examples and may constrain several axes.
Generate exactly the requested number of examples for every target group, and
assign each generated example to one target group only. The sum of target
counts is the total number of examples to return.

Meet every target through the actual content and structure of the example, not
merely through its tags. For axes not constrained by the example's group,
report the values that the example actually exhibits.

Overrepresented values to deprioritize when compatible with the targets
(ignore if empty):
<avoid>
{avoid}
</avoid>
"""

_QUALITY = """
Quality:
- Write realistic examples with enough meaningful context to exercise the
  skills required by the task.
- Match the natural complexity implied by the task specification (reference
  examples, if any, are only a rough guide). Avoid toy-like minimal examples
  unless the task is inherently minimal, and avoid deliberately convoluted or
  adversarial ones.
- Satisfy axis values through the actual content of the example, not through
  simplified templates.
"""

SEED_FORM_GUIDANCE = """
Form of each example:
<form_plan>
{form_plan}
</form_plan>
(Ignore if None.)

Each listed seed example is the model of one example you write. Take from
the assigned seed its form and its difficulty, not its solution route.

Keep from the assigned seed:
- its form: about the same length in words; the same register, punctuation,
  and casing; the same kind of narrative and participants (for example,
  whether people are named and what role they play); the same kind of source
  and subject (real or invented, as in the seed); the same position of the
  deciding information in the input; the same degree of explicitness.
  Preserve how much the reference leaves implicit.
- its difficulty: as many pieces of information to connect and as many
  dependent steps to reach a justified output as the seed, not fewer. A step
  is a computation or inference the output needs; text that can be ignored
  adds none. When the plan states what a seed requires, match that work in
  amount and depth.

Use a different solution route, meaning how the output follows from the
input: for a calculation, the relations between quantities and the chain of
operations; for classification, the kind of cue that decides the label, at
the same degree of explicitness; for extraction or other outputs, which
evidence decides the output and how it is combined. Keeping the seed's route
in a new situation repeats the seed. A shorter or simpler route is not a
different route; it makes an easier example.

Choose routes that real examples of this task plausibly follow, whether or
not a seed shows them, and that satisfy the targets and axis values required
for this example. When the plan assigns the same seed to several examples,
give them different routes as far as the task naturally allows; never make
an input less realistic to obtain a new route.

Do not add explanations, polite closings, label-revealing details, or
remarks on what the input does or does not contain. The output must remain
justified under the task's annotation conventions.
"""

_DIVERSITY = """
Diversity:
<accepted_examples>
{accepted_examples}
</accepted_examples>
(Ignore if empty.)

While preserving all required axis values and targets, avoid semantic
repetition: do not reuse the scenario, topic, problem structure, or reasoning
pattern of accepted examples or of other examples in this batch.

Superficial changes such as different wording, entities, variable names,
numbers, or formatting do not make an example meaningfully different.
"""

_TAGS = """
Tags:
For every example, report axis_tags using only the exact axis names and value
ids listed above, exactly one value id per axis. Each tag must describe a
property actually observable in the generated input-output pair. For a
classification label axis, the tag must agree with the example's output.
"""

_VERIFICATION = """
Verification:
Before returning an example, independently derive the correct output from the
input alone (without looking at your intended output), then check that it
matches and is consistent with the task specification.

If the task involves calculations, verify every computation.

Discard examples that are inconsistent, ambiguous, under-specified, or whose
output is not clearly correct under the task specification, and generate
replacements.
"""

_COMMON = _QUALITY + _DIVERSITY + _TAGS + _VERIFICATION

DISTRIBUTION_AWARE_GUIDANCE = _ROLE + _COVERAGE + _COMMON
TARGETED_GUIDANCE = _ROLE_TARGETED + _TARGETS + _COMMON
