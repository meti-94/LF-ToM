"""ToMATO prompts answer one question and hide later turns, personality, and the reply."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import eval_dialtom_tom as dialtom
import eval_tomato_next_uttrance as reply
import eval_tomato_tom as tomato


def _item() -> tomato.TomatoQuestion:
    return tomato.TomatoQuestion(
        dataset="fb",
        dialogue_id="tomato_9000",
        utt_id="u2",
        listener="Liam Johnson",
        speaker="Ethan Johnson",
        about="Liam Johnson",
        order=2,
        false_belief=True,
        dimension="emotions",
        question_text="How does Ethan Johnson think that Liam feels?",
        options={
            "A": "GOLD_EMOTION_STATEMENT",
            "B": "WRONG_EMOTION_OPTION",
            "C": "OTHER_EMOTION_OPTION",
            "D": "LAST_EMOTION_OPTION",
        },
        correct="A",
        prefix=(
            dialtom.Turn("u0", "Liam Johnson", "PREFIX_OPENING unique"),
            dialtom.Turn("u1", "Ethan Johnson", "PREFIX_MIDDLE unique"),
            dialtom.Turn("u2", "Ethan Johnson", "PREFIX_LABELED the labeled turn"),
        ),
        hidden_turns=(
            dialtom.Turn("u3", "Liam Johnson", "GOLD_NEXT_UTTERANCE that must stay hidden"),
            dialtom.Turn("u4", "Ethan Johnson", "LATER_HIDDEN_TURN"),
        ),
        gold_reply=dialtom.Turn("u3", "Liam Johnson", "GOLD_NEXT_UTTERANCE that must stay hidden"),
        counterfactual_texts=("BIG_FIVE_SECRET personality note",),
    )


class FakeClient:
    def __init__(self) -> None:
        self.model = "fake-model"
        self.seen: list[tuple[str, str]] = []

    def complete(self, messages, *, kind, dialogue, mode):
        self.seen.append((kind, dialtom.message_text(messages)))
        if kind == "belief":
            return json.dumps({field: "noted" for field in tomato.BELIEF_FIELDS})
        if kind == "coach":
            return "Ethan is pleased with the trip."
        if mode == "cot":
            return json.dumps({"reasoning": "the last turn sounds pleased", "answer": "A"})
        return json.dumps({"answer": "A"})


def _assert_hidden(prompt: str) -> None:
    assert "GOLD_NEXT_UTTERANCE that must stay hidden" not in prompt
    assert "LATER_HIDDEN_TURN" not in prompt
    assert "BIG_FIVE_SECRET personality note" not in prompt
    assert "false_belief" not in prompt


def test_quiz_prompts_show_the_question_and_hide_the_future() -> None:
    item = _item()
    assert item.item_id == "tomato_9000__u2"
    for mode in tomato.MODES:
        messages = tomato.quiz_messages(item, mode, "PRIVATE_NOTE")
        text = dialtom.message_text(messages)
        _assert_hidden(text)
        assert item.question_text in text
        assert "GOLD_EMOTION_STATEMENT" in text
        assert "You are Liam Johnson." in text
        dialtom.ensure_safe(item, messages, item.prefix, include_options=True)
    coach = dialtom.message_text(tomato.coach_messages(item))
    _assert_hidden(coach)
    assert "GOLD_EMOTION_STATEMENT" not in coach
    assert item.question_text not in coach
    belief = dialtom.message_text(tomato.belief_messages(item, tomato.empty_belief(), 0))
    _assert_hidden(belief)
    assert "PREFIX_MIDDLE unique" not in belief
    assert "PREFIX_LABELED the labeled turn" not in belief
    assert "PREFIX_OPENING unique" in belief


def test_run_question_scores_the_letter_without_leaking() -> None:
    item = _item()
    client = FakeClient()
    for mode in tomato.MODES:
        client.seen.clear()
        record = tomato.run_question(client, item, mode)
        assert record["benchmark"] == "tomato"
        assert record["correct"] == 1
        assert record["total"] == 1
        assert record["has_gold_reply"] is True
        assert record["questions"][0]["dimension"] == "emotions"
        assert record["questions"][0]["false_belief"] is True
        for _kind, prompt in client.seen:
            _assert_hidden(prompt)
        if mode == "tom_belief":
            assert record["calls"] == len(item.prefix) + 1
            assert "belief" in record["belief_state"]


def test_reply_prompts_show_the_gold_statement_only() -> None:
    item = _item()
    markers = {
        "basic": "Known mental state",
        "cot": "Scratchpad",
        "tom_coach": "Coach note",
        "tom_belief": '"emotion"',
    }
    for mode, marker in markers.items():
        messages = reply.reply_messages(item, mode)
        text = dialtom.message_text(messages)
        reply.ensure_reply_prompt(item, messages)
        assert marker in text
        assert "GOLD_EMOTION_STATEMENT" in text
        assert item.question_text in text
        assert "WRONG_EMOTION_OPTION" not in text
        assert "OTHER_EMOTION_OPTION" not in text
        assert "LAST_EMOTION_OPTION" not in text
        _assert_hidden(text)
        assert "Next utterance by Liam Johnson:" in text


def test_no_reply_when_the_dialogue_ends() -> None:
    item = _item()
    ended = tomato.TomatoQuestion(
        dataset=item.dataset,
        dialogue_id=item.dialogue_id,
        utt_id="u5",
        listener=item.listener,
        speaker=item.speaker,
        about=item.about,
        order=item.order,
        false_belief=item.false_belief,
        dimension=item.dimension,
        question_text=item.question_text,
        options=item.options,
        correct=item.correct,
        prefix=item.prefix,
        hidden_turns=(),
        gold_reply=None,
    )
    assert tomato.run_question(FakeClient(), ended, "basic")["has_gold_reply"] is False
    try:
        reply.reply_messages(ended, "basic")
    except ValueError as error:
        assert "no following utterance" in str(error)
    else:
        raise AssertionError("reply_messages should refuse a turn with no next line")


def test_summary_keeps_one_question_and_the_reply_scores(tmp_path: Path) -> None:
    item = _item()
    record = tomato.run_question(FakeClient(), item, "basic")
    record["reply"] = reply.build_reply_record(item, "GOLD_NEXT_UTTERANCE that must stay hidden", Equal())
    summary = reply.write_combined_summary(tmp_path, [record], "fake-model")
    assert summary["benchmark"] == "tomato"
    assert summary["questions"] == 1
    assert summary["by_mode"]["basic"]["accuracy"] == 1
    assert summary["by_mode"]["basic"]["by_dataset"]["fb"]["total"] == 1
    assert summary["by_mode"]["basic"]["by_false_belief"]["true"]["correct"] == 1
    assert summary["by_mode"]["basic"]["reply"]["lexical_f1"] == 1
    assert summary["by_mode"]["basic"]["reply"]["semantic_cosine"] == 1


class Equal:
    def pair_cosine(self, gold: str, predicted: str) -> float:
        return 1.0 if gold == predicted else 0.0


def test_real_tomato_files_match_the_expected_shape() -> None:
    counts = {"fb": 806, "first": 2676, "second": 2725}
    missing_reply = {"fb": 84, "first": 0, "second": 482}
    loaded = {name: tomato.load_items(tomato.DATASETS[name], name) for name in tomato.DATASETS}
    for name, items in loaded.items():
        assert len(items) == counts[name]
        assert sum(item.gold_reply is None for item in items) == missing_reply[name]
        assert len({item.item_id for item in items}) == len(items)
    assert all(item.order == 2 and item.false_belief and item.speaker != item.about for item in loaded["fb"])
    assert all(item.order == 1 and not item.false_belief and item.speaker == item.about for item in loaded["first"])
    assert all(item.order == 2 and item.speaker != item.about for item in loaded["second"])
    assert sum(item.false_belief for item in loaded["second"]) == 806

    for items in loaded.values():
        for item in items:
            assert item.listener != item.speaker
            assert len(item.options) == 4
            assert item.correct in item.options
            prefix_text = dialtom.transcript(item.prefix)
            for mode in ("basic", "cot"):
                messages = tomato.quiz_messages(item, mode)
                text = dialtom.message_text(messages)
                dialtom.ensure_safe(item, messages, item.prefix, include_options=True)
                assert item.question_text in text
                for option in item.options.values():
                    assert option in text
                for secret in item.counterfactual_texts:
                    if secret not in prefix_text:
                        assert secret not in text
                assert "false_belief" not in text
                if item.gold_reply is not None:
                    line = dialtom.format_turn(item.gold_reply)
                    if line not in prefix_text.splitlines():
                        assert line not in text.splitlines()
            coach = tomato.coach_messages(item)
            dialtom.ensure_safe(item, coach, item.prefix, include_options=False)
            coach_text = dialtom.message_text(coach)
            if item.question_text not in prefix_text:
                assert item.question_text not in coach_text
            for secret in item.counterfactual_texts:
                if secret not in prefix_text:
                    assert secret not in coach_text
            if item.gold_reply is None:
                continue
            for mode in tomato.MODES:
                messages = reply.reply_messages(item, mode)
                reply.ensure_reply_prompt(item, messages)
                text = dialtom.message_text(messages)
                if mode == "tom_belief":
                    payload = tomato.extract_json_object(text)
                    assert payload is not None
                    assert payload[tomato.field_for(item.dimension)] == item.options[item.correct]
                else:
                    assert item.options[item.correct] in text
                line = dialtom.format_turn(item.gold_reply)
                if line not in prefix_text.splitlines():
                    assert line not in text.splitlines()


def test_limit_keeps_every_question_in_the_first_dialogue() -> None:
    selected = tomato.load_selected(["fb"], 1)
    items = selected["fb"]
    assert {item.dialogue_id for item in items} == {items[0].dialogue_id}
    full = tomato.load_items(tomato.DATASETS["fb"], "fb")
    expected = [item for item in full if item.dialogue_id == items[0].dialogue_id]
    assert [item.item_id for item in items] == [item.item_id for item in expected]
    assert len({item.dialogue_id for item in full}) > 1
