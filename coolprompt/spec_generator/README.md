# Spec Generator

`coolprompt.spec_generator` builds a validated task specification from a prompt
and generates synthetic input/output examples for classification and generation
tasks.

Generated examples are structurally validated, can optionally be checked for
correctness by a model, duplicate and near-duplicate inputs are filtered out,
and dataset diversity can be guided through task-specific coverage axes.

## Quick start

```python
from langchain_openai import ChatOpenAI

from coolprompt.spec_generator import SyntheticDataGenerator, TaskSpecDraft
from coolprompt.utils.enums import Task

model = ChatOpenAI(model="gpt-4o-mini")
generator = SyntheticDataGenerator(model=model)

result = generator.generate(
    prompt="Classify the emotion expressed in a social-media post.",
    draft=TaskSpecDraft(
        task=Task.CLASSIFICATION,
        labels=("anger", "joy", "optimism", "sadness"),
        output_format="Return exactly one lowercase label.",
    ),
    examples=[
        ("I finally got the job!", "joy"),
        ("I miss my friends.", "sadness"),
    ],
    detect_dataset=False,
    num_samples=40,
    strict_coverage=False,
)

print(result.context.spec)
print(result.examples[0])
print(result.dataset)
print(result.target)
```

`result` is a `GenerationResult` containing:

- `examples`: a tuple of generated `Example` objects;
- `dataset`: generated inputs as a list of strings;
- `target`: generated outputs as a list of strings;
- `context`: the resolved `GenerationContext`, including `context.spec`,
  `context.dataset_name`, and `context.seed_examples`;
- `discarded`: generated pairs left out by a check (see
  [Validation and deduplication](#validation-and-deduplication)).

Generated examples are returned in memory and are not saved automatically. To save
them as JSON:

```python
import json

with open("dataset.json", "w", encoding="utf-8") as f:
    json.dump([e.model_dump() for e in result.examples], f, ensure_ascii=False, indent=2)
```

## Parameters

### `draft`

`TaskSpecDraft` is an optional partial task specification that can provide any
subset of the fields and constraints described in
[Task specification](#task-specification).

The generator combines the draft with the prompt and available reference
context to build a complete `TaskSpec`.

### `examples`

`examples` accepts either `(input, output)` tuples or `Example` objects:

```python
examples = [
    ("I finally got the job!", "joy"),
    ("I miss my friends.", "sadness"),
]
```

Examples are normalized internally and stored in:

```python
result.context.seed_examples
```

They provide additional context for task-specification inference, distribution
inference, and generation. They are illustrative and are not treated as a
statistical sample for estimating real-world frequencies or target
proportions.

### `detect_dataset`

`False` by default.

When enabled, the generator may detect a supported reference dataset from the
prompt and use it as additional task context. If explicit examples are
provided, they take precedence over examples from the detected dataset.

The resolved dataset name is available as:

```python
result.context.dataset_name
```

### `num_samples`

`40` by default. It must be a positive integer. Large requests are split into
batches of up to `batch_size`; token usage also depends on example length and
on how many extra candidates are needed.

The generator returns exactly the requested number of examples or raises
`RuntimeError` if enough valid examples cannot be produced within the bounded
generation process.

### `batch_size`

`15` by default. It controls the maximum generation batch size and must be a
positive integer.

### `task_distribution`

An optional explicit `TaskDistribution`. If omitted while distribution support
is enabled, the generator infers a distribution from the prompt, resolved
`TaskSpec`, and reference examples. See
[Classification label coverage](#classification-label-coverage) for the
behavior of custom distributions in classification tasks.

### `use_task_distribution`

`None` by default: coverage axes are used if no seed examples are given, a
`task_distribution` is supplied, or `feedback_controlled` or `strict_coverage`
is `True`. Otherwise, each new example follows an assigned seed (see
[Seed forms](#seed-forms)).

When enabled, the generator uses either the supplied `task_distribution` or an
inferred distribution. When disabled, no distribution is used.

### `feedback_controlled`

`None` by default: follows `use_task_distribution`.

Enables the coverage-gap loop described in
[Distribution-aware generation](#distribution-aware-generation) and requires
`use_task_distribution=True`.

### `strict_coverage`

`False` by default.

If final coverage remains incomplete:

- `strict_coverage=False` logs the remaining gaps and returns the generated
  dataset;
- `strict_coverage=True` raises `RuntimeError`.

`strict_coverage=True` requires `feedback_controlled=True`. See
[Coverage checks](#coverage-checks) for the semantic limitations of tracked
coverage.

### Seed forms

When seed examples are given and no task distribution is used, the prompt
assigns one seed example to each example to write (`<form_plan>`). The writer
is instructed to keep that seed's form and difficulty but use a different
solution route.

## Task specification

The resolved `TaskSpec` is the generation contract supplied to the model. It
contains:

- task type;
- task description;
- input format;
- output format;
- requirements;
- classification labels;
- language;
- whether an empty output is allowed.

It is available as:

```python
result.context.spec
```

For classification tasks, at least one label is required. For other tasks,
labels must not be provided.

`input_format`, `output_format`, `requirements`, and language are only given to
the model in the prompt and are not checked.

Conceptually:

- `TaskSpec` defines the generation contract;
- `TaskDistribution` defines which dimensions of valid examples should be
  deliberately covered.

## Distribution-aware generation

Distribution-aware, feedback-controlled generation is on by default when no
seed examples are given (see [`use_task_distribution`](#use_task_distribution)).
Without an explicit distribution, the generator infers coverage axes from the
prompt, the resolved `TaskSpec`, and any seed examples.

During feedback-controlled generation, the generator:

1. tracks model-assigned axis tags for accepted examples;
2. identifies remaining coverage gaps;
3. targets under-covered values in later calls;
4. validates candidates as described in
   [Validation and deduplication](#validation-and-deduplication);
5. may oversample and then select exactly `num_samples` examples while
   preserving coverage as well as possible.

The active distribution and final coverage state are available as:

```python
generator.last_distribution
generator.last_generation_state
```

### Axis strategies

**`BALANCED`**

Targets equal final counts across all values of an axis. If `num_samples`
cannot be divided evenly, target counts differ by at most one.

For three values and ten requested examples, the quotas are `4`, `3`, and `3`.
Actual coverage can remain incomplete when the model does not produce enough
suitable examples.

**`TARGET_PROPORTIONS`**

Targets explicitly specified proportions. Every `AxisValue` must define
`target_ratio`.

The supplied ratios must sum to a value between `0.95` and `1.05`. They are
normalized internally to sum exactly to `1.0` before integer quotas are
allocated.

### Custom distribution

A `TaskDistribution` must contain between one and five uniquely named axes.
Each axis must contain at least two uniquely identified values.

Pass a custom distribution to `SyntheticDataGenerator.generate()` via
`task_distribution`:

```python
from coolprompt.spec_generator.distribution import (
    AxisStrategy,
    AxisValue,
    TaskAxis,
    TaskDistribution,
)

distribution = TaskDistribution(
    axes=(
        TaskAxis(
            name="difficulty",
            description="Difficulty of the generated example.",
            strategy=AxisStrategy.TARGET_PROPORTIONS,
            values=(
                AxisValue(
                    id="easy",
                    description="Straightforward examples.",
                    target_ratio=0.5,
                ),
                AxisValue(
                    id="medium",
                    description="Moderately difficult examples.",
                    target_ratio=0.3,
                ),
                AxisValue(
                    id="hard",
                    description="More difficult examples.",
                    target_ratio=0.2,
                ),
            ),
        ),
    ),
)

result = generator.generate(
    prompt="Generate question-answer pairs.",
    task_distribution=distribution,
    num_samples=40,
)
```

### Classification label coverage

When the generator infers a distribution for a classification task with at
least two labels, it adds a deterministic label axis derived from
`TaskSpec.labels`.

For that axis, the tag of each generated example is derived from its normalized
output. A model-provided label-axis tag is not trusted. For a one-label task,
no separate label axis is added.

A caller-supplied `task_distribution` is used unchanged. If label coverage is
required with a custom distribution, include a compatible label axis
explicitly or rely on the inferred distribution.

### Coverage checks

For non-label axes, the generation model assigns `axis_tags`. The generator:

- normalizes axis names;
- retains only axis/value pairs defined by `TaskDistribution`;
- rejects a candidate during feedback-controlled generation if any required
  distribution axis is missing after validation.

It does not independently verify semantic correctness. A structurally valid
but semantically incorrect model-assigned tag can therefore contribute to the
tracked coverage state. This limitation also applies when
`strict_coverage=True`.

## Validation and deduplication

Generated candidates are validated before acceptance. The deterministic
pipeline rejects examples with:

- invalid `input`/`output` structure;
- empty input;
- empty output when `allow_empty_output=False`;
- classification output outside the allowed label set;
- duplicate input;
- near-duplicate input.

Classification outputs are normalized to the canonical spelling from
`TaskSpec.labels`.

Near-duplicate detection uses normalized input text together with character
and word n-gram cosine similarity. It compares inputs, not outputs or complete
input/output pairs.

Rejected candidates do not count toward the requested sample size. Additional
candidates are requested within a bounded number of top-up attempts. During
feedback-controlled generation, previously accepted examples are also shown
to later generation calls to discourage repetition.

`result.discarded` lists the pairs rejected during generation, each with a
`status` (`reject`, or `review` if the model check could not decide), the
`stage` that rejected it (`format`, `duplicate`, and with a
[dataset validator](#dataset-validation) also `rules` or `model`), and the
`reasons`. Surplus candidates and candidates skipped for coverage targets are
not listed:

```python
from collections import Counter

print(Counter(d.stage for d in result.discarded))
review = [d for d in result.discarded if d.status == "review"]
```

## Dataset validation

`DatasetValidator` checks generated pairs with rules and, if a model is given,
with a model check. It is off by default; to check each candidate before it is
accepted, pass one to the generator:

```python
from coolprompt.spec_generator.validation.dataset_validator import DatasetValidator

generator = SyntheticDataGenerator(
    model=model,
    dataset_validator=DatasetValidator(model=model),
)
```

The validator infers the answer form (label, input span, number, or free text)
from `TaskSpec.labels` and the seed outputs. Each candidate then goes through
two steps:

1. **Rules** (no model calls): the output is non-empty unless empty outputs
   are allowed, differs from the input, and matches the form: a valid label,
   a span of the input, or a number. With too few seeds to determine the form,
   the form rule is skipped.
2. **Model check**: a model answers the input without seeing the proposed
   output. If the answers differ or the model flags the input, the pair goes
   to a judge. Free-text outputs skip this step.

Pairs left undecided by the model check are marked `review` and never
accepted. If the checker model keeps failing, validation stops rather than
accept unchecked pairs. Only as many distinct inputs as are still needed are
sent to the model.

To check an existing dataset:

```python
checked = DatasetValidator(model=model).validate(spec, seeds, pairs)
checked.accepted, checked.rejected, checked.review
```

Here `spec` is a `TaskSpec` (for example, `result.context.spec`), and `seeds`
and `pairs` are `(input, output)` tuples or `Example` objects. `validate()`
also rejects repeated inputs. Without a `model`, only the rules run.

## Arithmetic validation

`MathValidator` is an optional post-generation validator for arithmetic word
problems with a single numerical answer. It operates independently of
`SyntheticDataGenerator` and is not enabled automatically.

The validator uses a language model to independently reconstruct the
arithmetic solution from the problem statement. The model receives the problem
input without the original target answer and returns an arithmetic expression,
computed and requested units, and numerical constraints.

Python then:

1. Evaluates the expression using exact Fraction arithmetic.
2. Checks numerical constraints, including integrality, nonnegativity,
   and supported rounding operations.
3. Validates unit compatibility and performs conversions using pint.
4. Compares the independently calculated result with the original target.
5. Optionally requests verification from a second language model before
   applying corrections.

### Quick start

```python
from coolprompt.spec_generator.validation.math_validator import (
    Example as MathExample,
    create_math_validator,
)

validator = create_math_validator(
    model=model,
    batch_size=10,
)

validation = validator.validate(
    [
        MathExample(
            input="A box holds 6 rows of 4 pencils. How many pencils are in it?",
            output="24",
        )
    ]
)

validated_examples = [
    item.corrected or item.original
    for item in validation
    if item.status in {"accepted", "corrected"}
]
```

The comprehension above keeps accepted and corrected examples; rejected and
uncertain examples are excluded.

The validator returns one of four statuses:

* accepted: the independently calculated answer matches the original target.
* corrected: the original target differs from the verified calculation and
  has been replaced.
* rejected: the problem is mathematically invalid or violates a hard
  numerical constraint.
* uncertain: the result cannot be verified reliably because of ambiguous
  interpretation, incompatible units, invalid answer format, or disagreement
  between models.

### Independent cross-checking

An optional cross_check_model independently verifies proposed corrections.

```python
validator = create_math_validator(
    model=model,
    cross_check_model=second_model,
    batch_size=10,
    require_cross_check=True,
    audit_fraction=0.0,
)
```

With require_cross_check=True, corrections require agreement between both
models. If independent verification is unavailable or the models disagree,
the validator returns uncertain instead of applying the correction.

The audit_fraction parameter controls additional verification of examples
initially classified as accepted:

* 0.0 (default): no additional auditing of accepted examples; proposed
  corrections are cross-checked when a cross-check model is configured.
* 1.0: verify all proposed corrections and all accepted examples.
* Values between 0.0 and 1.0: additionally audit a fraction of accepted
  examples.

A nonzero audit_fraction requires a cross-check model and increases API
usage.

### Units and numerical constraints

The validator supports:

* Exact arithmetic with rational numbers.
* Restricted arithmetic expressions, including floor() and ceil().
* Unit normalization and compatible conversions.
* Currency and count-unit validation.
* Integer and nonnegative quantity constraints.

Unresolved unit ambiguities result in an uncertain status.

### Limitations

`MathValidator` verifies arithmetic consistency, numerical constraints, and
unit compatibility. It does not formally prove that the language model has
translated the natural-language problem into the correct mathematical
expression.

Consequently, even independently verified corrections may be incorrect when
multiple models share the same interpretation error.

The supported expression language is intentionally restricted to numerical
literals, basic arithmetic operations, parentheses, floor(), and ceil().

## Generate only a task description

Use `generate_problem_description` when only a concise task description is
needed:

```python
from coolprompt.spec_generator import generate_problem_description
from coolprompt.utils.enums import Task

description = generate_problem_description(
    model=model,
    prompt="Classify the emotion expressed in a social-media post.",
    task=Task.CLASSIFICATION,
    labels=("anger", "joy", "optimism", "sadness"),
    examples=[("I finally got the job!", "joy")],
)
```

`examples` are optional and accept the same tuple or `Example` forms. For
generation tasks, omit `labels`.

## Use synthetic data with HyPER

`HyPER` is a data-driven prompt optimizer that iteratively proposes prompt
improvements and evaluates them on training and validation examples. Generated
inputs and outputs can be passed to HyPER through `PromptTuner`:

```python
from coolprompt.assistant import PromptTuner

synthetic = generator.generate(
    prompt="Classify the emotion expressed in a social-media post.",
    draft=TaskSpecDraft(
        task=Task.CLASSIFICATION,
        labels=("anger", "joy", "optimism", "sadness"),
    ),
    detect_dataset=False,
    num_samples=40,
)

tuner = PromptTuner(
    target_model=model,
    system_model=model,
)

optimized_prompt = tuner.run(
    start_prompt="Classify the emotion expressed in a social-media post.",
    task="classification",
    dataset=synthetic.dataset,
    target=synthetic.target,
    problem_description=synthetic.context.spec.description,
    method="hyper",
    metric="accuracy",
    validation_size=0.25,
    n_iterations=2,
)
```

Validation on held-out synthetic examples measures performance on data from
the same synthetic-generation process. To evaluate transfer, use a separate
real test set that was not used for task-specification inference, synthetic
generation, prompt optimization, or model selection.
