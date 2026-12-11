"""Tests of the dataset validator: free checks, the model check, batching and failures."""

import json
import re

from coolprompt.spec_generator.models import Example, TaskSpec
from coolprompt.spec_generator.validation.dataset_contract import agree
from coolprompt.spec_generator.validation.dataset_validator import (
    DatasetValidator,
    derive_contract,
)
from coolprompt.utils.enums import Task

PEOPLE = [
    ("Ann", "Paris"),
    ("Bob", "Lima"),
    ("Cara", "Kyiv"),
    ("Dan", "Quito"),
    ("Eva", "Accra"),
    ("Finn", "Hanoi"),
    ("Gia", "Dakar"),
    ("Hal", "Perth"),
    ("Ida", "Tunis"),
    ("Jon", "Sofia"),
]
SPAN_SPEC = TaskSpec(
    task=Task.GENERATION,
    description="Answer the question from the text.",
    input_format="A sentence and a question.",
    output_format="A span of the text or unanswerable.",
)
SPAN_SEEDS = [
    Example(input=f"{n} lives in {c}. Where does {n} live?", output=c)
    for n, c in PEOPLE
] + [
    Example(input="Kim lives somewhere. Where does Lee live?", output="unanswerable"),
    Example(input="Max moved away. Where does Ned live?", output="unanswerable"),
]

LABEL_SPEC = TaskSpec(
    task=Task.CLASSIFICATION,
    description="Classify the sentiment.",
    input_format="A review.",
    output_format="One label.",
    labels=("positive", "negative"),
)
LABEL_SEEDS = [
    Example(input=f"review {i}", output="positive" if i % 2 else "negative")
    for i in range(10)
]

NUMBER_SPEC = TaskSpec(
    task=Task.GENERATION,
    description="Solve the problem.",
    input_format="A word problem.",
    output_format="A bare numerical answer.",
)
NUMBER_SEEDS = [
    Example(input=f"What is {i} plus {i}?", output=str(2 * i)) for i in range(1, 11)
]

FREE_SPEC = TaskSpec(
    task=Task.GENERATION,
    description="Summarize the text.",
    input_format="A short text.",
    output_format="One sentence.",
)
FREE_SEEDS = [
    Example(
        input=f"Long story number {i} about a town and its river.",
        output=f"A town story {i}.",
    )
    for i in range(10)
]


def _rows(prompt: str, start: str, end: str) -> list[dict]:
    return json.loads(prompt.split(start, 1)[1].split(end, 1)[0].strip())


def span_truth(text: str) -> str:
    found = re.search(r"(\w+) lives in (\w+)\. Where does (\w+) live\?", text)
    return (
        found.group(2) if found and found.group(1) == found.group(3) else "unanswerable"
    )


class FakeModel:
    """Answers like the real model in shape; behaviour is set per test."""

    def __init__(self, blind=None, judge=None, fail_first: int = 0):
        self.blind = blind or (lambda text: {"output": span_truth(text)})
        self.judge = judge or (lambda row: {"verdict": "unsure", "reason": "?"})
        self.fail_first = fail_first
        self.prompts: list[str] = []

    def invoke(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if len(self.prompts) <= self.fail_first:
            return "not json"
        if prompt.startswith("Two answers"):
            rows = _rows(prompt, "Items:\n", "\n\nFor each item")
            return json.dumps(
                {"results": [{"id": r["id"], **self.judge(r)} for r in rows]}
            )
        rows = _rows(prompt, "Inputs:\n", "\n\nWrite each output")
        return json.dumps(
            {"results": [{"id": r["id"], **self.blind(r["input"])} for r in rows]}
        )

    def calls(self, kind: str) -> list[str]:
        start = {"blind": "Answer each input", "judge": "Two answers"}[kind]
        return [p for p in self.prompts if p.startswith(start)]


def judge_by_truth(row: dict) -> dict:
    truth = span_truth(row["input"])
    if truth in (row["answer_a"], row["answer_b"]):
        return {
            "verdict": "one",
            "correct_answer": truth,
            "reason": f"the text says {truth}",
        }
    return {"verdict": "neither", "reason": f"the text says {truth}"}


def test_contract_reads_the_answer_form():
    span = derive_contract(SPAN_SPEC, SPAN_SEEDS)
    assert span.kind == "span" and span.fixed_outputs == ("unanswerable",)
    assert derive_contract(LABEL_SPEC, LABEL_SEEDS).kind == "label"
    assert derive_contract(NUMBER_SPEC, NUMBER_SEEDS).kind == "number"
    assert derive_contract(FREE_SPEC, FREE_SEEDS).kind == "free_text"


def test_too_few_seeds_give_no_form_rule_but_an_unknown_form():
    contract = derive_contract(SPAN_SPEC, SPAN_SEEDS[:4])
    assert contract.kind == "unknown"
    assert "answer_in_input" not in [r.name for r in contract.rules]
    assert derive_contract(SPAN_SPEC, []).kind == "unknown"
    assert derive_contract(FREE_SPEC, FREE_SEEDS[:3]).kind == "free_text"


def test_a_recurring_answer_is_fixed_only_if_it_breaks_the_form():
    seeds = NUMBER_SEEDS + [
        Example(input=f"What is {i} minus {i - 5}?", output="5") for i in range(6, 9)
    ]
    contract = derive_contract(NUMBER_SPEC, seeds)
    assert contract.kind == "number" and contract.fixed_outputs == ()


def test_span_answers_compare_word_by_word():
    contract = derive_contract(SPAN_SPEC, SPAN_SEEDS)
    assert agree(contract, "Oslo.", "oslo") and agree(
        contract, "unanswerable", "Unanswerable"
    )
    assert not agree(contract, "3.5", "35") and not agree(
        contract, "Rome", "Rome Italy"
    )
    assert agree(contract, "-10", "\u221210") and agree(
        contract, "COVID-19", "COVID 19"
    )
    assert not agree(contract, "10", "-10")


def test_a_rule_that_a_seed_breaks_is_dropped():
    seeds = LABEL_SEEDS + [Example(input="review x", output="neutral")]
    contract = derive_contract(LABEL_SPEC, seeds)
    assert "label_in_set" in contract.dropped_rules


def statuses(spec, seeds, pairs) -> list[str]:
    result = DatasetValidator().validate(spec, seeds, pairs)
    return [v.status for v in result.verdicts]


def test_span_check_ignores_case_and_edge_punctuation_only():
    pairs = [
        ("Mia lives in Oslo. Where does Mia live?", "Oslo."),
        ("Mia lives in Oslo. Where does Mia live?", "oslo"),
        ("Tom lives in Bern. Where does Tom live?", "Zurich"),
        ("Ugo lives far. Where does Vic live?", "Unanswerable."),
    ]
    assert statuses(SPAN_SPEC, SPAN_SEEDS, pairs) == [
        "accept",
        "reject",
        "reject",
        "accept",
    ]


def test_span_must_be_a_whole_word_or_number():
    pairs = [
        ("Room 17 is open. Which room is open?", "7"),
        ("The price is 7.5 dollars. What is the price?", "7"),
        ("The price is 7. What is the price?", "7"),
        ("It costs 1,000 coins. How much does it cost?", "1"),
        ("It costs 1,000 coins. What does it cost?", "1,000"),
        ("It is \u221210 today. What is the temperature?", "10"),
        ("It is \u221210 today. What is the temperature?", "-10"),
        ("Built 1990-1995. When was it finished?", "1995"),
    ]
    assert statuses(SPAN_SPEC, SPAN_SEEDS, pairs) == [
        "reject",
        "reject",
        "accept",
        "reject",
        "accept",
        "reject",
        "accept",
        "accept",
    ]


def test_number_check_accepts_decimals_and_rejects_non_numbers():
    pairs = [
        ("What is half of 15?", "7.5"),
        ("What is 1,000 plus 1,000?", "2,000"),
        ("When did she finish?", "11:15"),
        ("How many?", "about five"),
    ]
    assert statuses(NUMBER_SPEC, NUMBER_SEEDS, pairs) == [
        "accept",
        "accept",
        "reject",
        "reject",
    ]


def test_number_check_rejects_floating_point_artifacts():
    pairs = [
        ("What is 25.6 times 0.8?", "20.480000000000004"),
        ("What is 14 minus 0.4?", "13.599999999999994"),
        ("What is 0.5 times 0.0000002?", "0.0000001"),
        ("What is 2.5 times 2?", "5.000"),
    ]
    assert statuses(NUMBER_SPEC, NUMBER_SEEDS, pairs) == [
        "reject",
        "reject",
        "accept",
        "accept",
    ]


def test_labels_outside_the_set_are_rejected():
    pairs = [("good stuff", "Positive"), ("meh", "neutral")]
    assert statuses(LABEL_SPEC, LABEL_SEEDS, pairs) == ["accept", "reject"]


def test_checks_for_any_task():
    pairs = [
        ("The same text twice.", "The same text twice."),
        ("A story about a fox.", ""),
        ("A story about a fox and a hen.", "A fox story."),
        ("A story about an owl.", "An owl story."),
    ]
    result = DatasetValidator().validate(FREE_SPEC, FREE_SEEDS, pairs)
    assert [v.status for v in result.verdicts] == ["reject"] * 2 + ["accept"] * 2
    assert set(result.report["rule_failures"]) == {
        "output_differs_from_input",
        "empty_output",
    }


def test_duplicate_inputs_keep_the_first_copy():
    pairs = [
        ("Mia lives in Oslo. Where does Mia live?", "Oslo"),
        ("mia lives in oslo. where does mia live?", "Oslo"),
    ]
    assert statuses(SPAN_SPEC, SPAN_SEEDS, pairs) == ["accept", "reject"]


def test_real_seeds_pass_their_own_checks():
    for spec, seeds in (
        (SPAN_SPEC, SPAN_SEEDS),
        (LABEL_SPEC, LABEL_SEEDS),
        (NUMBER_SPEC, NUMBER_SEEDS),
        (FREE_SPEC, FREE_SEEDS),
    ):
        assert set(statuses(spec, seeds, seeds)) == {"accept"}


NEW = [
    (
        "Mia lives in Oslo. Where does Mia live?",
        "Oslo",
    ),
    ("Leo lives in Rome. Where does Leo live?", "Leo"),
    ("Ray lives in Riga. Where does Ray live?", "Riga"),
    ("Sam moved. Where does Tia live?", "unanswerable"),
]


def test_blind_answer_agrees_or_the_judge_decides():
    model = FakeModel(judge=judge_by_truth)
    result = DatasetValidator(model=model).validate(SPAN_SPEC, SPAN_SEEDS, NEW)
    assert [v.status for v in result.verdicts] == [
        "accept",
        "reject",
        "accept",
        "accept",
    ]
    assert [v.model_check for v in result.verdicts] == [
        "agreed",
        "rejected",
        "agreed",
        "agreed",
    ]


def test_blind_calls_never_show_the_proposed_answer():
    model = FakeModel(judge=judge_by_truth)
    DatasetValidator(model=model).validate(
        SPAN_SPEC, SPAN_SEEDS, [("Leo lives in Rome. Where does Leo live?", "Leo")]
    )
    blind_inputs = [p.split("Inputs:\n", 1)[1] for p in model.calls("blind")]
    assert blind_inputs and all(
        '"output"' not in text.split("\n\n")[0] for text in blind_inputs
    )


def test_judge_names_the_correct_answer_by_text_not_by_letter():
    model = FakeModel(judge=judge_by_truth)
    pairs = [
        (f"Leo{i} lives in Rome. Where does Leo{i} live?", f"Leo{i}") for i in range(6)
    ]
    result = DatasetValidator(model=model).validate(SPAN_SPEC, SPAN_SEEDS, pairs)
    assert {v.status for v in result.verdicts} == {"reject"}


def test_judge_answer_matching_neither_goes_to_review():
    model = FakeModel(
        blind=lambda text: {"output": "Milan"},
        judge=lambda row: {"verdict": "one", "correct_answer": "Turin", "reason": ""},
    )
    result = DatasetValidator(model=model).validate(
        SPAN_SPEC, SPAN_SEEDS, [("Leo lives in Rome. Where does Leo live?", "Rome")]
    )
    assert (
        result.verdicts[0].status == "review"
        and "matches neither" in result.verdicts[0].reasons[0]
    )


def test_a_judge_that_names_no_correct_answer_is_asked_once_more_then_review():
    model = FakeModel(
        blind=lambda text: {"output": "Milan"},
        judge=lambda row: {"verdict": "one", "reason": ""},
    )
    result = DatasetValidator(model=model).validate(
        SPAN_SPEC, SPAN_SEEDS, [("Leo lives in Rome. Where does Leo live?", "Rome")]
    )
    assert len(model.calls("judge")) == 2
    assert result.verdicts[0].status == "review"


def test_judge_may_accept_both_answers():
    model = FakeModel(
        blind=lambda text: {"output": "Milan"},
        judge=lambda row: {"verdict": "both", "reason": ""},
    )
    result = DatasetValidator(model=model).validate(
        SPAN_SPEC, SPAN_SEEDS, [("Leo lives in Rome. Where does Leo live?", "Rome")]
    )
    assert (
        result.verdicts[0].status == "accept"
        and result.verdicts[0].model_check == "judged_correct"
    )


def test_unsure_goes_to_review_without_a_recheck():
    model = FakeModel()
    result = DatasetValidator(model=model).validate(SPAN_SPEC, SPAN_SEEDS, [NEW[1]])
    assert result.verdicts[0].status == "review"
    assert len(model.calls("judge")) == 1


def test_a_bad_input_goes_to_the_judge_and_is_rejected():
    def blind(text):
        if "Zed" in text:
            return {
                "output": "unanswerable",
                "input_ok": False,
                "problem": "not a question",
            }
        return {"output": span_truth(text)}

    model = FakeModel(
        blind=blind,
        judge=lambda row: {"verdict": "bad_input", "reason": "not a question"},
    )
    result = DatasetValidator(model=model).validate(
        SPAN_SPEC, SPAN_SEEDS, [("Zed. Zed. Zed.", "unanswerable")]
    )
    assert result.verdicts[0].status == "reject"
    assert "not a proper input" in result.verdicts[0].reasons[0]


def test_five_examples_per_call():
    pairs = [
        (f"P{i} lives in Town{i}. Where does P{i} live?", f"Town{i}") for i in range(12)
    ]
    model = FakeModel()
    DatasetValidator(model=model, batch_size=5).validate(SPAN_SPEC, SPAN_SEEDS, pairs)
    sizes = [
        len(_rows(p, "Inputs:\n", "\n\nWrite each output"))
        for p in model.calls("blind")
    ]
    assert max(sizes) == 5 and sum(sizes) == 12


def test_a_failed_call_is_resent_once_and_reported():
    model = FakeModel(judge=judge_by_truth, fail_first=1)
    result = DatasetValidator(model=model).validate(SPAN_SPEC, SPAN_SEEDS, NEW)
    assert result.report["calls"]["failed"] == 1 and result.report["calls"]["errors"]
    assert [v.status for v in result.verdicts] == [
        "accept",
        "reject",
        "accept",
        "accept",
    ]


def test_no_model_decision_goes_to_review():
    model = FakeModel(fail_first=100)
    result = DatasetValidator(model=model).validate(SPAN_SPEC, SPAN_SEEDS, NEW)
    assert result.report["calls"]["failed"] == 2
    assert {v.status for v in result.verdicts} == {"review"}
    assert "no decision" in result.verdicts[0].reasons[0]


def test_three_failed_calls_in_a_row_stop_the_check():
    pairs = [
        (f"P{i} lives in Town{i}. Where does P{i} live?", f"Town{i}") for i in range(20)
    ]
    model = FakeModel(fail_first=100)
    result = DatasetValidator(model=model).validate(SPAN_SPEC, SPAN_SEEDS, pairs)
    assert (
        len(model.prompts) == 3
        and result.report["calls"]["stopped_after_failures"] is True
    )
    assert {v.status for v in result.verdicts} == {"review"}


def test_without_a_model_examples_are_accepted_unchecked():
    result = DatasetValidator().validate(SPAN_SPEC, SPAN_SEEDS, NEW[:1])
    assert (
        result.verdicts[0].status == "accept"
        and result.verdicts[0].model_check == "not_checked"
    )


def test_an_unknown_form_still_gets_the_model_check():
    model = FakeModel(judge=judge_by_truth)
    result = DatasetValidator(model=model).validate(SPAN_SPEC, SPAN_SEEDS[:4], NEW)
    assert result.report["contract"]["kind"] == "unknown"
    assert model.calls("blind") and "skipped" not in result.report["model_check"]
    assert [v.status for v in result.verdicts] == [
        "accept",
        "reject",
        "accept",
        "accept",
    ]


def test_free_text_gets_the_free_checks_only():
    model = FakeModel()
    pairs = [
        ("Long story about a lake and a boat.", "A lake story."),
        ("Long story about rain in a town.", "It never rains in the town."),
    ]
    result = DatasetValidator(model=model).validate(FREE_SPEC, FREE_SEEDS, pairs)
    assert [v.status for v in result.verdicts] == [
        "accept",
        "accept",
    ] and model.prompts == []
    assert "skipped" in result.report["model_check"]


def test_shared_input_rejected_answer_does_not_hide_correct_answer():
    question = "Mia lives in Oslo. Where does Mia live?"
    pairs = [(question, "Mia"), (question, "Oslo")]
    validator = DatasetValidator(model=FakeModel(judge=judge_by_truth))
    assert [
        v.status for v in validator.validate(SPAN_SPEC, SPAN_SEEDS, pairs).verdicts
    ] == ["reject", "accept"]


def test_pipeline_batches_answers_and_checks_topups_against_committed_inputs():
    from coolprompt.spec_generator.models import GenerationContext
    from coolprompt.spec_generator.validation.format import (
        Deduplicator,
        ExampleValidator,
    )
    from coolprompt.spec_generator.validation.pipeline import ValidationPipeline

    first = Example(input="Mia lives in Oslo. Where does Mia live?", output="Oslo")
    second = Example(
        input="No location is specified for the visitor.", output="unanswerable"
    )
    model = FakeModel(judge=judge_by_truth)
    batches = iter(
        [[first.model_copy(update={"output": "Mia"}), first, first], [first, second]]
    )
    pipeline = ValidationPipeline(
        ExampleValidator(), Deduplicator(), dataset_validator=DatasetValidator(model)
    )
    context = GenerationContext(spec=SPAN_SPEC, seed_examples=tuple(SPAN_SEEDS))
    assert pipeline.run(lambda _: next(batches), context, 2) == [first, second]
    prompts = model.calls("blind")
    assert [len(_rows(p, "Inputs:\n", "\n\nWrite each output")) for p in prompts] == [
        2,
        1,
    ]


def _pipeline(model):
    from coolprompt.spec_generator.models import GenerationContext
    from coolprompt.spec_generator.validation.format import (
        Deduplicator,
        ExampleValidator,
    )
    from coolprompt.spec_generator.validation.pipeline import ValidationPipeline

    pipeline = ValidationPipeline(
        ExampleValidator(), Deduplicator(), dataset_validator=DatasetValidator(model)
    )
    return pipeline, GenerationContext(spec=SPAN_SPEC, seed_examples=tuple(SPAN_SEEDS))


def test_pipeline_stops_when_the_checker_model_fails():
    pipeline, context = _pipeline(FakeModel(fail_first=100))
    rounds = []

    def producer(n):
        rounds.append(n)
        return [
            Example(
                input=f"P{len(rounds)} lives in Rome. Where does P{len(rounds)} live?",
                output="Rome",
            )
        ]

    assert pipeline.run(producer, context, 3) == [] and len(rounds) == 1


def test_pipeline_checks_only_as_many_pairs_as_are_missing():
    model = FakeModel(judge=judge_by_truth)
    pipeline, context = _pipeline(model)
    batch = [
        Example(
            input=f"P{i} lives in Town{i}. Where does P{i} live?", output=f"Town{i}"
        )
        for i in range(8)
    ]
    broken = Example(input="Leo lives in Rome. Where does Leo live?", output="Paris")
    accepted = pipeline.run(lambda _: [broken, *batch], context, 3)
    assert accepted == batch[:3]
    assert (
        sum(
            len(_rows(p, "Inputs:\n", "\n\nWrite each output"))
            for p in model.calls("blind")
        )
        == 3
    )


def test_pipeline_pays_for_one_pair_per_input_within_a_batch():
    model = FakeModel(judge=judge_by_truth)
    pipeline, context = _pipeline(model)
    batch = [
        Example(input="Ann lives in Oslo. Where does Ann live?", output="Oslo"),
        Example(input="Ann lives in Oslo. Where does Ann live?", output="Ann"),
        Example(input="ann lives in  Oslo.  Where does Ann live?", output="Oslo"),
        Example(input="Ann lives in Oslo! Where does Ann live?", output="Oslo"),
        Example(input="Bob lives in Lima. Where does Bob live?", output="Lima"),
    ]
    assert pipeline.run(lambda _: batch, context, 4) == [batch[0], batch[4]]
    blind = [
        len(_rows(p, "Inputs:\n", "\n\nWrite each output"))
        for p in model.calls("blind")
    ]
    assert blind == [3]


def test_a_copy_of_the_deduplicator_does_not_commit_to_it():
    from coolprompt.spec_generator.validation.format import Deduplicator

    index = Deduplicator()
    index.accept(Example(input="Ann lives in Oslo.", output="Oslo"))
    draft = index.copy()
    assert draft.accept(Example(input="Bob lives in Lima.", output="Lima"))
    assert not draft.accept(Example(input="Ann lives in Oslo.", output="x"))
    assert index.accept(Example(input="Bob lives in Lima.", output="Lima"))


def test_pipeline_reports_every_pair_it_leaves_out():
    from coolprompt.spec_generator.models import GenerationContext
    from coolprompt.spec_generator.validation.format import (
        Deduplicator,
        ExampleValidator,
    )
    from coolprompt.spec_generator.validation.pipeline import ValidationPipeline

    def judge(row):
        if "Zed" in row["input"]:
            return {"verdict": "unsure", "reason": "cannot tell"}
        return judge_by_truth(row)

    discarded = []
    pipeline = ValidationPipeline(
        ExampleValidator(),
        Deduplicator(),
        dataset_validator=DatasetValidator(FakeModel(judge=judge)),
        on_discard=discarded.append,
    )
    context = GenerationContext(spec=SPAN_SPEC, seed_examples=tuple(SPAN_SEEDS))
    batch = [
        Example(input="Mia lives in Oslo. Where does Mia live?", output="Oslo"),
        Example(input="Leo lives in Rome. Where does Leo live?", output="Leo"),
        Example(input="Ray lives in Riga. Where does Ray live?", output="Paris"),
        {"input": "Sam lives in Kyiv. Where does Sam live?", "output": ""},
        Example(input="Mia lives in Oslo! Where does Mia live?", output="Oslo"),
        Example(input="Zed lives in Baku. Where does Zed live?", output="Zed"),
    ]
    rounds = iter([batch])
    accepted = pipeline.run(lambda _: next(rounds, []), context, 5)

    assert accepted == [batch[0]]
    found = {d.input.split(" lives")[0]: (d.status, d.stage) for d in discarded}
    assert found == {
        "Leo": ("reject", "model"),
        "Ray": ("reject", "rules"),
        "Sam": ("reject", "format"),
        "Mia": ("reject", "duplicate"),
        "Zed": ("review", "model"),
    }
    assert all(d.reasons for d in discarded)


def test_signed_span_and_unknown_answer_cost():
    model = FakeModel(
        blind=lambda _: {"output": "-10"},
        judge=lambda _: {"verdict": "one", "correct_answer": "-10"},
    )
    pair = [("Temperature: -10", "10")]
    validator = DatasetValidator(model)
    assert validator.validate(SPAN_SPEC, SPAN_SEEDS, pair).rejected
    assert model.prompts == []
    assert validator.validate(SPAN_SPEC, SPAN_SEEDS[:2], pair).rejected
    assert len(model.calls("blind")) == len(model.calls("judge")) == 1


def test_only_conflicting_or_malformed_replies_are_retried():
    class Model:
        def __init__(self):
            self.groups = []

        def invoke(self, prompt):
            ids = [r["id"] for r in _rows(prompt, "Inputs:\n", "\n\nWrite each output")]
            self.groups.append(ids)
            rows = [{"id": i, "output": "positive"} for i in ids]
            if len(self.groups) == 1:
                rows[2]["input_ok"] = "maybe"
                rows[3]["input_ok"] = 0
                rows.extend(
                    [
                        dict(rows[0], input_ok=True),
                        dict(rows[1], output="negative"),
                        rows[1],
                    ]
                )
            return json.dumps({"results": rows})

    model = Model()
    pairs = [(f"sample {i}", "positive") for i in range(5)]
    assert (
        len(DatasetValidator(model).validate(LABEL_SPEC, LABEL_SEEDS, pairs).accepted)
        == 5
    )
    assert model.groups == [["0", "1", "2", "3", "4"], ["1", "2", "3"]]
