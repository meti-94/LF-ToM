"""The next-utterance prompt shows the six gold states and hides the gold reply."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import eval_dialtom_next_uttrance as reply
import eval_dialtom_tom as exam


def _dialogue() -> exam.DialogueQuiz:
    questions = []
    for dimension in exam.DIMENSIONS:
        questions.append(exam.Question(
            dimension=dimension,
            options={
                "A": f"GOLD_{dimension}_STATEMENT",
                "B": f"WRONG_{dimension}_OPTION",
                "C": f"OTHER_{dimension}_OPTION",
                "D": f"LAST_{dimension}_OPTION",
            },
            correct="A",
            tag="probed",
        ))
    return exam.DialogueQuiz(
        dataset="esc",
        dialogue_id="d900",
        task="Emotional Support Conversation",
        topic="anxiety over job crisis",
        client_role="seeker",
        supporter_role="supporter",
        label_utt_id="u1",
        prefix=(
            exam.Turn("u0", "seeker", "PREFIX_CLIENT_TURN"),
            exam.Turn("u1", "seeker", "PREFIX_LABELED_TURN"),
        ),
        hidden_turns=(
            exam.Turn("u2", "supporter", "GOLD_SUPPORTER_REPLY that must stay hidden"),
            exam.Turn("u3", "seeker", "LATER_HIDDEN_TURN"),
        ),
        counterfactual_texts=("COUNTERFACTUAL_REPLY_SECRET",),
        questions=tuple(questions),
    )


class EqualEmbedder:
    def pair_cosine(self, gold: str, predicted: str) -> float:
        return 1.0 if gold == predicted else 0.0


def test_each_method_shows_gold_states_and_hides_the_reply() -> None:
    dialogue = _dialogue()
    assert reply.gold_reply(dialogue).text.startswith("GOLD_SUPPORTER_REPLY")
    markers = {
        "basic": "Known mental state",
        "cot": "Scratchpad",
        "tom_coach": "Coach note",
        "tom_belief": "trust_in_supporter",
    }
    for mode, marker in markers.items():
        messages = reply.reply_messages(dialogue, mode)
        text = exam.message_text(messages)
        assert marker in text
        for dimension in exam.DIMENSIONS:
            assert f"GOLD_{dimension}_STATEMENT" in text
            assert f"WRONG_{dimension}_OPTION" not in text
        assert "GOLD_SUPPORTER_REPLY that must stay hidden" not in text
        assert "LATER_HIDDEN_TURN" not in text
        assert "COUNTERFACTUAL_REPLY_SECRET" not in text
        assert exam.find_leaks(dialogue, text, dialogue.prefix, include_options=True) == []
        exam.ensure_safe(dialogue, messages, dialogue.prefix, include_options=True)


def test_real_dialogues_hide_the_gold_reply() -> None:
    for dataset, path in exam.DATASETS.items():
        for dialogue in exam.load_dialogues(path, dataset):
            target = reply.gold_reply(dialogue)
            statements = reply.gold_statements(dialogue)
            for mode in exam.MODES:
                text = exam.message_text(reply.reply_messages(dialogue, mode))
                visible = {exam.format_turn(turn) for turn in dialogue.prefix}
                reply_line = exam.format_turn(target)
                prompt_lines = {part.strip() for part in text.splitlines() if part.strip()}
                if reply_line not in visible:
                    assert reply_line not in prompt_lines
                if mode == "tom_belief":
                    start = text.index("Belief state:\n") + len("Belief state:\n")
                    payload = json.loads(text[start:].split("\n\nNext utterance", 1)[0])
                    assert payload["belief"] == statements["belief"]
                    assert payload["desire"] == statements["desires"]
                    assert payload["intention"] == statements["intentions"]
                    assert payload["emotion"] == statements["emotions"]
                    assert payload["knowledge"] == statements["knowledge"]
                    assert payload["trust_in_supporter"] == statements["trust"]
                else:
                    for statement in statements.values():
                        assert statement in text
                assert exam.find_leaks(dialogue, text, dialogue.prefix, include_options=True) == []


def test_lexical_overlap_of_identical_and_disjoint_text() -> None:
    same = reply.lexical_scores("I can help you with that", "I can help you with that")
    assert same["f1"] == 1.0
    assert same["rouge_l"] == 1.0
    different = reply.lexical_scores("alpha beta", "gamma delta")
    assert different["f1"] == 0.0
    assert different["rouge_l"] == 0.0
    partial = reply.lexical_scores("alpha beta", "alpha gamma")
    assert partial["precision"] == 0.5
    assert partial["recall"] == 0.5
    assert partial["f1"] == 0.5


def test_reply_record_and_summary_keep_six_dimensions(tmp_path: Path) -> None:
    dialogue = _dialogue()
    scored = reply.build_reply_record(dialogue, "supporter: GOLD_SUPPORTER_REPLY that must stay hidden", EqualEmbedder())
    assert scored["predicted"] == "GOLD_SUPPORTER_REPLY that must stay hidden"
    assert scored["semantic"]["cosine"] == 1.0
    questions = [
        {"dimension": dimension, "tag": "probed", "gold": "A", "predicted": "A", "correct": True}
        for dimension in exam.DIMENSIONS
    ]
    record = {
        "complete": True,
        "prompt_version": exam.PROMPT_VERSION,
        "mode": "basic",
        "dataset": "esc",
        "model": "nvidia/test",
        "dialogue_id": "d900",
        "questions": questions,
        "reply": scored,
    }
    summary = reply.write_combined_summary(tmp_path, [record], "nvidia/test")
    basic = summary["by_mode"]["basic"]
    assert set(basic["by_dimension"]) == set(exam.DIMENSIONS)
    assert basic["correct"] == 6
    assert basic["reply"]["lexical_f1"] == 1.0
    assert basic["reply"]["semantic_cosine"] == 1.0
    saved = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert saved["by_mode"]["basic"]["by_dimension"]["belief"]["correct"] == 1
    assert reply.reply_is_complete(record)
    record["reply"]["version"] = reply.REPLY_VERSION + 1
    assert reply.reply_is_complete(record) is False
