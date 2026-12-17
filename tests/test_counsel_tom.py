"""Gold-script prompts never reveal the answer key, later turns, or counterfactuals."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import eval_dialtom_tom as exam


def _question(dimension: str, correct: str, tag: str, text: str) -> exam.Question:
    return exam.Question(
        dimension=dimension,
        options={"A": f"{text} A", "B": f"{text} B", "C": f"{text} C", "D": f"{text} D"},
        correct=correct,
        tag=tag,
    )


def _sample() -> exam.DialogueQuiz:
    questions = tuple(
        _question(dimension, "Z", tag, f"OPTION_{dimension}")
        for dimension, tag in zip(
            exam.DIMENSIONS,
            ("probed", "prospective", "untagged", "probed", "prospective", "untagged"),
        )
    )
    return exam.DialogueQuiz(
        dataset="esc",
        dialogue_id="d900",
        task="Emotional Support Conversation",
        topic="anxiety over job crisis",
        client_role="seeker",
        supporter_role="supporter",
        label_utt_id="u2",
        prefix=(
            exam.Turn("u0", "seeker", "PREFIX_ONE unique opening"),
            exam.Turn("u1", "supporter", "PREFIX_TWO supporter reply"),
            exam.Turn("u2", "seeker", "PREFIX_LABELED the labeled client turn"),
        ),
        hidden_turns=(
            exam.Turn("u3", "supporter", "FUTURE_TURN after the label"),
            exam.Turn("u4", "seeker", "CONTINUATION_TURN after the dialogue"),
        ),
        counterfactual_texts=("COUNTERFACTUAL_SENTENCE that must stay hidden",),
        questions=questions,
    )


class FakeClient:
    def __init__(self) -> None:
        self.model = "fake-model"
        self.seen: list[tuple[str, str]] = []

    def complete(self, messages, *, kind, dialogue, mode):
        self.seen.append((kind, exam.message_text(messages)))
        if kind == "belief":
            return json.dumps({field: "noted" for field in exam.BELIEF_FIELDS})
        if kind == "coach":
            return "The seeker is torn between pay and health."
        if mode == "cot":
            return json.dumps({
                "reasoning": {dimension: "because of the dialogue" for dimension in exam.DIMENSIONS},
                "answers": {dimension: "A" for dimension in exam.DIMENSIONS},
            })
        return json.dumps({dimension: "A" for dimension in exam.DIMENSIONS})


def _assert_hidden(prompt: str) -> None:
    assert "FUTURE_TURN after the label" not in prompt
    assert "CONTINUATION_TURN after the dialogue" not in prompt
    assert "COUNTERFACTUAL_SENTENCE that must stay hidden" not in prompt
    assert "Z" not in prompt


def test_static_prompts_stop_at_the_labeled_turn_and_hide_the_answer_key() -> None:
    dialogue = _sample()
    prompts = {
        "basic": exam.quiz_messages(dialogue, "basic"),
        "cot": exam.quiz_messages(dialogue, "cot"),
        "coach": exam.coach_messages(dialogue),
        "belief": [exam.belief_messages(dialogue, exam.empty_belief(), index) for index in range(len(dialogue.prefix))],
    }
    quiz = exam.message_text(prompts["basic"])
    assert "PREFIX_LABELED the labeled client turn" in quiz
    assert "OPTION_belief A" in quiz
    assert "Do not explain" in quiz
    assert "The reasoning key" not in quiz
    cot = exam.message_text(prompts["cot"])
    assert "The reasoning key" in cot
    coach = exam.message_text(prompts["coach"])
    assert "OPTION_belief A" not in coach
    assert "theory-of-mind coach" in coach
    for index, messages in enumerate(prompts["belief"]):
        text = exam.message_text(messages)
        assert "OPTION_belief" not in text
        assert dialogue.prefix[index].text in text
        for later in dialogue.prefix[index + 1 :]:
            assert later.text not in text
        assert exam.find_leaks(dialogue, text, dialogue.prefix[: index + 1], include_options=False) == []
    for messages in (prompts["basic"], prompts["cot"], prompts["coach"]):
        _assert_hidden(exam.message_text(messages))
    assert exam.find_leaks(dialogue, quiz, dialogue.prefix, include_options=True) == []


def test_run_dialogue_updates_belief_once_per_visible_turn() -> None:
    dialogue = _sample()
    client = FakeClient()
    record = exam.run_dialogue(client, dialogue, "tom_belief")
    kinds = [kind for kind, _prompt in client.seen]
    assert kinds == ["belief", "belief", "belief", "quiz"]
    for kind, prompt in client.seen:
        _assert_hidden(prompt)
        if kind == "belief":
            assert "OPTION_belief" not in prompt
    assert "OPTION_belief A" in client.seen[-1][1]
    assert record["calls"] == 4
    assert record["belief_state"]["trust_in_supporter"] == "noted"
    assert record["correct"] == 0
    assert all(item["predicted"] == "A" and item["gold"] == "Z" and item["correct"] is False for item in record["questions"])

    coach = FakeClient()
    coached = exam.run_dialogue(coach, dialogue, "tom_coach")
    assert [kind for kind, _prompt in coach.seen] == ["coach", "quiz"]
    assert "The seeker is torn between pay and health." in coach.seen[1][1]
    assert coached["coach_note"].startswith("The seeker")
    for _kind, prompt in coach.seen:
        _assert_hidden(prompt)


def test_parse_answers_accepts_fenced_cot_json_and_rejects_bad_letters() -> None:
    questions = _sample().questions
    fenced = "```json\n" + json.dumps({"answers": {dimension: "B" for dimension in exam.DIMENSIONS}}) + "\n```"
    parsed = exam.parse_answers(fenced, questions)
    assert parsed["belief"] == "B"
    prose = 'Here is the result {"belief": "(C)", "desires": "D.", "intentions": "Option A", "emotions": "", "knowledge": "Q", "trust": "A"}'
    loose = exam.parse_answers(prose, questions)
    assert loose["belief"] == "C"
    assert loose["desires"] == "D"
    assert loose["intentions"] == ""
    assert loose["emotions"] == ""
    assert loose["knowledge"] == ""
    assert loose["trust"] == "A"
    scored = exam.score_questions(questions, loose)
    by_dimension = {item["dimension"]: item for item in scored}
    assert by_dimension["trust"]["correct"] is False
    assert by_dimension["belief"]["correct"] is False
    rejected = exam.parse_answers(json.dumps({dimension: "Z" for dimension in exam.DIMENSIONS}), questions)
    assert all(letter == "" for letter in rejected.values())
    assert all(item["correct"] is False for item in exam.score_questions(questions, rejected))
    matched = exam.Question("belief", {"A": "a", "B": "b", "C": "c", "D": "d"}, "B", "probed")
    assert exam.score_questions([matched], {"belief": "B"})[0]["correct"] is True
    assert exam.score_questions([matched], {"belief": "Q"})[0]["correct"] is False


def test_belief_parser_keeps_the_previous_state_when_json_is_missing() -> None:
    previous = exam.empty_belief()
    updated, ok = exam.parse_belief_state("not json", previous)
    assert ok is False
    assert updated == previous
    payload = {field: f"new {field}" for field in exam.BELIEF_FIELDS}
    payload["emotion"] = "   "
    updated, ok = exam.parse_belief_state(json.dumps(payload), previous)
    assert ok is False
    assert updated["belief"] == "new belief"
    assert updated["emotion"] == "Unknown so far."


def test_tag_priority_and_prefix_truncation() -> None:
    tom = {
        "about": "supporter",
        "counterfactuals": {"belief": {"belief": "COUNTERFACTUAL_ONLY"}},
    }
    for dimension in exam.DIMENSIONS:
        tom[dimension] = {"options": {"A": "a", "B": "b", "C": "c", "D": "d"}, "correct": "B"}
    raw = {
        "dialogue_id": "d007",
        "participants": ["seeker", "supporter"],
        "utterances": [
            {"utt_id": "u0", "speaker": "seeker", "text": "opening"},
            {"utt_id": "u1", "speaker": "seeker", "text": "labeled turn", "tom": tom},
            {"utt_id": "u2", "speaker": "supporter", "text": "after label"},
        ],
        "continuation": [{"utt_id": "u3", "speaker": "seeker", "text": "continued later"}],
        "meta": {
            "task": "Emotional Support Conversation",
            "topic": "on anxiety over job crisis",
            "probed_states": ["Belief", "Emotions"],
            "prospective_probed_states": ["Belief", "Trust"],
        },
    }
    dialogue = exam.parse_dialogue(raw, "esc")
    assert [turn.text for turn in dialogue.prefix] == ["opening", "labeled turn"]
    assert [turn.text for turn in dialogue.hidden_turns] == ["after label", "continued later"]
    assert dialogue.topic == "anxiety over job crisis"
    tags = {question.dimension: question.tag for question in dialogue.questions}
    assert tags["belief"] == "probed"
    assert tags["emotions"] == "probed"
    assert tags["trust"] == "prospective"
    assert tags["desires"] == "untagged"
    quiz = exam.message_text(exam.quiz_messages(dialogue, "basic"))
    assert "labeled turn" in quiz
    assert "supporter: after label" not in quiz
    assert "seeker: continued later" not in quiz
    assert "COUNTERFACTUAL_ONLY" not in quiz
    assert exam.find_leaks(dialogue, quiz, dialogue.prefix, include_options=True) == []


def test_real_dialogues_hide_future_turns_and_counterfactuals() -> None:
    for dataset, path in exam.DATASETS.items():
        dialogues = exam.load_dialogues(path, dataset)
        assert dialogues
        for dialogue in dialogues:
            assert len(dialogue.questions) == 6
            assert dialogue.prefix[-1].speaker.lower() in exam.CLIENT_ROLES
            cases = [
                (exam.quiz_messages(dialogue, "basic"), dialogue.prefix, True),
                (exam.quiz_messages(dialogue, "cot"), dialogue.prefix, True),
                (exam.coach_messages(dialogue), dialogue.prefix, False),
            ]
            for index in range(len(dialogue.prefix)):
                cases.append((
                    exam.belief_messages(dialogue, exam.empty_belief(), index),
                    dialogue.prefix[: index + 1],
                    False,
                ))
            for messages, visible, include_options in cases:
                assert exam.find_leaks(dialogue, exam.message_text(messages), visible, include_options) == []


def test_first_esc_dialogue_stops_before_the_following_supporter_turn() -> None:
    dialogue = next(item for item in exam.load_dialogues(exam.DATASETS["esc"], "esc") if item.dialogue_id == "d001")
    quiz = exam.message_text(exam.quiz_messages(dialogue, "basic"))
    assert "Probably not. I was with the same company" in quiz
    assert "supporter: Is it possible to reframe how you look at your clients' dire financial situations?" not in quiz
    assert "seeker: I could try. It mostly gets to me at the end of the day" not in quiz
    assert "completely stress-free and has no impact on my mental health" not in quiz
    tags = {question.dimension: question.tag for question in dialogue.questions}
    assert tags["emotions"] == "probed"
    assert tags["belief"] == "prospective"
    assert tags["desires"] == "untagged"


def _record(mode: str, dataset: str, questions: list[dict]) -> dict:
    return {
        "complete": True,
        "prompt_version": exam.PROMPT_VERSION,
        "mode": mode,
        "dataset": dataset,
        "model": "nvidia/test",
        "dialogue_id": f"{dataset}-{mode}",
        "questions": questions,
    }


def _scored(dimension: str, tag: str, correct: bool) -> dict:
    return {
        "dimension": dimension,
        "tag": tag,
        "gold": "A",
        "predicted": "A" if correct else "B",
        "correct": correct,
    }


def test_summary_breaks_down_mode_dataset_dimension_and_tag(tmp_path: Path) -> None:
    records = [
        _record("basic", "esc", [
            _scored("belief", "probed", True),
            _scored("desires", "prospective", False),
            _scored("intentions", "untagged", True),
            _scored("emotions", "probed", True),
            _scored("knowledge", "prospective", False),
            _scored("trust", "untagged", True),
        ]),
        _record("basic", "mi", [
            _scored("belief", "probed", False),
            _scored("desires", "prospective", False),
            _scored("intentions", "untagged", False),
            _scored("emotions", "probed", True),
            _scored("knowledge", "prospective", True),
            _scored("trust", "untagged", False),
        ]),
    ]
    summary = exam.write_summary(tmp_path, records, "nvidia/test")
    basic = summary["by_mode"]["basic"]
    assert basic["correct"] == 6 and basic["total"] == 12 and basic["accuracy"] == 0.5
    assert basic["by_dataset"]["esc"]["correct"] == 4
    assert basic["by_dataset"]["mi"]["correct"] == 2
    assert basic["by_dimension"]["belief"] == {"correct": 1, "total": 2, "accuracy": 0.5}
    assert basic["by_tag"]["probed"]["correct"] == 3
    assert basic["by_tag"]["prospective"]["correct"] == 1
    assert basic["by_tag"]["untagged"]["correct"] == 2
    assert summary["chance"] == 0.25

    with (tmp_path / "summary.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    mode_row = next(row for row in rows if row["level"] == "mode" and row["mode"] == "basic")
    assert mode_row["correct"] == "6" and mode_row["accuracy"] == "0.500000"
    detail = next(
        row for row in rows
        if row["level"] == "question" and row["dataset"] == "esc" and row["dimension"] == "belief" and row["tag"] == "probed"
    )
    assert detail["correct"] == "1" and detail["total"] == "1"
    assert (tmp_path / "summary.json").is_file()


def test_resume_accepts_only_a_matching_completed_file(tmp_path: Path) -> None:
    dialogue = _sample()
    path = exam.result_path(tmp_path, dialogue, "basic")
    record = exam.run_dialogue(FakeClient(), dialogue, "basic")
    exam.write_json(path, record)
    saved = exam.read_json(path)
    assert exam.is_complete_record(saved, "fake-model", "basic", "esc", "d900")
    assert exam.is_complete_record(saved, "other-model", "basic", "esc", "d900") is False
    saved["prompt_version"] = exam.PROMPT_VERSION + 1
    assert exam.is_complete_record(saved, "fake-model", "basic", "esc", "d900") is False
    found = exam.collect_records(tmp_path, "fake-model")
    assert len(found) == 1
    assert exam.collect_records(tmp_path, "other-model") == []
