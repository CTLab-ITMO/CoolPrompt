import pytest

from coolprompt.spec_generator import SyntheticDataGenerator
from coolprompt.spec_generator.models import (
    Example,
    GenerationContext,
    TaskSpec,
    TaskSpecDraft,
)
from coolprompt.spec_generator.prompt_builder import GenerationPromptBuilder
from coolprompt.spec_generator.spec_builder import SpecBuilder, SpecResponseError
from coolprompt.spec_generator.utils.retry import RetryConfig
from coolprompt.utils.enums import Task

_SPEC = TaskSpec(
    task=Task.GENERATION,
    description="Answer from the passage or say unanswerable.",
    input_format="Passage and question.",
    output_format="A span, or exactly unanswerable.",
)
_SEEDS = (
    Example(input="The dam opened in 1931. When did it open?", output="1931"),
    Example(input="The mill closed. Who owned the mill?", output="unanswerable"),
    Example(
        input="Ilse Hartmann designed it. Who designed it?", output="Ilse Hartmann"
    ),
    Example(input="Rye grows south. What grows north?", output="unanswerable"),
    Example(input="Barley grows here. What grows here?", output="Barley"),
)
_CONTEXT = GenerationContext(spec=_SPEC, seed_examples=_SEEDS)


def test_seeds_are_numbered_for_reference():
    prompt = GenerationPromptBuilder().regular(_CONTEXT, 2)
    assert '"id": "S1"' in prompt and '"id": "S5"' in prompt


def test_seed_forms_keep_form_and_difficulty_but_not_the_solution_route():
    text = " ".join(GenerationPromptBuilder().regular(_CONTEXT, 3).split())
    assert (
        "Take from the assigned seed its form and its difficulty, not its solution route"
        in text
    )
    assert (
        "same seed to several examples, give them different routes as far as the task naturally allows"
        in text
    )


def test_regular_generation_gets_a_form_for_each_example():
    prompt = GenerationPromptBuilder().regular(_CONTEXT, 3)
    plan = prompt.split("<form_plan>")[1].split("</form_plan>")[0]
    assert plan.count("words)") == 3
    assert "axis_tags" not in prompt


def test_form_plan_and_closing_rule_are_in_the_seeded_prompt():
    prompt = GenerationPromptBuilder().regular(_CONTEXT, 3)
    plan = prompt.split("<form_plan>")[1].split("</form_plan>")[0]
    assert plan.count("words)") == 3
    text = " ".join(prompt.split())
    assert (
        "as many dependent steps to reach a justified output as the seed, not fewer"
        in text
    )
    assert "A shorter or simpler route is not a different route" in text
    assert "the same kind of narrative and participants" in text
    assert "Do not add explanations, polite closings" in text
    assert "the same position of the deciding information in the input" in text
    assert "real or invented, as in the seed" in text
    assert "text that can be ignored adds none" in text
    assert "remarks on what the input does or does not contain" in text


def test_form_plan_states_the_input_length_of_each_assigned_seed():
    prompt = GenerationPromptBuilder().regular(_CONTEXT, 5)
    assert "S1 (9 words)" in prompt


class _NoLabelsSpecModel:
    def invoke(self, request):
        return {
            "task": "classification",
            "description": "Classify the card query.",
            "input_format": "A customer message.",
            "output_format": "One intent label.",
            "requirements": [],
            "labels": None,
            "language": "English",
        }


_NO_RETRY = RetryConfig(max_retries=0, min_wait_seconds=0, max_wait_seconds=0)


def test_classification_spec_without_labels_takes_repeated_seed_outputs():
    seeds = [
        Example(input="Where is my new card?", output="card_arrival"),
        Example(input="My card got stuck in the ATM.", output="card_swallowed"),
        Example(input="When will the card come?", output="card_arrival"),
    ]
    builder = SpecBuilder(_NoLabelsSpecModel(), retry_config=_NO_RETRY)
    context = builder.build("Classify the intent.", seeds)
    assert context.spec.labels == ("card_arrival", "card_swallowed")


def test_seed_outputs_that_never_repeat_are_not_taken_as_labels():
    model = _NoLabelsSpecModel()
    generator = SyntheticDataGenerator(
        model=model,
        task_spec_model=model,
        retry_config=RetryConfig(max_retries=1, min_wait_seconds=0, max_wait_seconds=0),
    )
    with pytest.raises(SpecResponseError, match="no seed output repeats"):
        generator.generate(
            prompt="Solve the problem.",
            examples=[("What is 2 plus 2?", "4"), ("What is 3 plus 5?", "8")],
        )


def test_a_draft_classification_takes_seed_outputs_that_never_repeat():
    seeds = [
        Example(input="Where is my new card?", output="card_arrival"),
        Example(input="My card got stuck in the ATM.", output="card_swallowed"),
    ]
    builder = SpecBuilder(_NoLabelsSpecModel(), retry_config=_NO_RETRY)
    context = builder.build(
        "Classify the intent.", seeds, TaskSpecDraft(task=Task.CLASSIFICATION)
    )
    assert context.spec.labels == ("card_arrival", "card_swallowed")
