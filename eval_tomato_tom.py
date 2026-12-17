#!/usr/bin/env python3
"""ToMATO: score mental-state questions on fb, first, and second.

Each labeled turn has one multiple-choice question. The model reads the
dialogue as the addressee (the person who hears that turn) and answers the
question. Later turns, the answer key, personality notes, and the false-belief
flag are not shown.

fb is second-order false belief, first is first-order, and second is
second-order. DialTom (ESC, MI, PFG) is eval_dialtom_tom.py.

From the repository root:

  uv run --no-dev --env-file .env --with openai python eval_tomato_tom.py --datasets fb --modes basic --limit 1

A full run is thousands of questions. --limit counts dialogues, and each
dialogue has several labeled turns. Pass the same --model you used for DialTom
if you want the numbers to be comparable.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import eval_dialtom_tom as dialtom


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
PROMPT_VERSION = 1
CHANCE = 0.25
BENCHMARK = "tomato"

DIMENSIONS = ("belief", "desires", "intentions", "emotions", "knowledge")
BELIEF_FIELDS = ("belief", "desire", "intention", "emotion", "knowledge")
FIELD_FOR = {
    "belief": "belief",
    "desires": "desire",
    "intentions": "intention",
    "emotions": "emotion",
    "knowledge": "knowledge",
}
FIELD_LABEL = {
    "belief": "Belief",
    "desires": "Desire",
    "intentions": "Intention",
    "emotions": "Emotion",
    "knowledge": "Knowledge",
}
MODES = dialtom.MODES
DATASETS = {
    "fb": DATA_DIR / "tomato_fb_tom.json",
    "first": DATA_DIR / "tomato_first_tom.json",
    "second": DATA_DIR / "tomato_second_tom.json",
}

BASIC_RULE = (
    "Choose one option. "
    'Return only a JSON object {"answer": "A"} whose value is a single option letter. '
    "Do not explain the choice."
)
COT_RULE = (
    "Think through the question. "
    'Return only one JSON object with keys "reasoning" and "answer". '
    "reasoning is one short paragraph. answer is a single option letter. "
    "Do not write anything outside the JSON object."
)


@dataclass
class _Logged:
    dataset: str
    dialogue_id: str


@dataclass
class TomatoQuestion:
    dataset: str
    dialogue_id: str
    utt_id: str
    listener: str
    speaker: str
    about: str
    order: int
    false_belief: bool
    dimension: str
    question_text: str
    options: dict[str, str]
    correct: str
    prefix: tuple[dialtom.Turn, ...]
    hidden_turns: tuple[dialtom.Turn, ...]
    gold_reply: dialtom.Turn | None
    counterfactual_texts: tuple[str, ...] = ()

    @property
    def item_id(self) -> str:
        return f"{self.dialogue_id}__{self.utt_id}"

    @property
    def questions(self) -> tuple[dialtom.Question, ...]:
        tag = "false-belief" if self.false_belief else "true-belief"
        return (dialtom.Question(self.dimension, self.options, self.correct, tag),)


def field_for(dimension: str) -> str:
    return FIELD_FOR.get(dimension, dimension)


def _sort_key(item: TomatoQuestion) -> tuple[int, str, int, str]:
    dialogue_digits = "".join(character for character in item.dialogue_id if character.isdigit())
    utt_digits = "".join(character for character in item.utt_id if character.isdigit())
    return (
        int(dialogue_digits) if dialogue_digits else 0,
        item.dialogue_id,
        int(utt_digits) if utt_digits else 0,
        item.utt_id,
    )


def _question_block(tom: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    found: list[tuple[str, dict[str, Any]]] = []
    for key, value in tom.items():
        if key in {"about", "holder", "order"}:
            continue
        if isinstance(value, dict) and isinstance(value.get("options"), dict):
            found.append((str(key), value))
    if len(found) != 1:
        raise ValueError(f"expected one theory-of-mind question, found {len(found)}.")
    return found[0]


def _listener(utterance: dict[str, Any], speaker: str, participants: list[str]) -> str:
    raw = utterance.get("addressee")
    if isinstance(raw, str):
        names = [raw.strip()]
    elif isinstance(raw, list):
        names = [str(name).strip() for name in raw if str(name).strip()]
    else:
        names = []
    listener = next((name for name in names if name and name != speaker), "")
    if not listener:
        others = [name for name in participants if name != speaker]
        if len(others) == 1:
            listener = others[0]
    if not listener or listener == speaker:
        raise ValueError(f"could not find the addressee of {speaker}.")
    return listener


def _withheld(block: dict[str, Any]) -> tuple[str, ...]:
    """Personality text stays out of the prompt. It is not an answer choice."""
    meta = block.get("meta") if isinstance(block.get("meta"), dict) else {}
    personality = meta.get("big_five")
    if isinstance(personality, str) and personality.strip():
        return (personality.strip(),)
    return ()


def parse_dialogue(item: Any, dataset: str) -> list[TomatoQuestion]:
    if not isinstance(item, dict):
        raise ValueError(f"{dataset} contains a dialogue that is not an object.")
    dialogue_id = str(item.get("dialogue_id") or "").strip()
    if not dialogue_id:
        raise ValueError(f"{dataset} contains a dialogue without dialogue_id.")
    participants = [str(name).strip() for name in (item.get("participants") or []) if str(name).strip()]
    if len(participants) != 2:
        raise ValueError(f"{dataset} {dialogue_id} needs two participants.")
    utterances = item.get("utterances") or []
    if not isinstance(utterances, list) or not utterances:
        raise ValueError(f"{dataset} {dialogue_id} has no utterance list.")
    continuation = item.get("continuation") or []
    if not isinstance(continuation, list):
        continuation = []

    questions: list[TomatoQuestion] = []
    for index, utterance in enumerate(utterances):
        if not isinstance(utterance, dict) or not isinstance(utterance.get("tom"), dict):
            continue
        tom = utterance["tom"]
        try:
            dimension, block = _question_block(tom)
        except ValueError as error:
            raise ValueError(f"{dataset} {dialogue_id} turn {index}: {error}") from None
        speaker = str(utterance.get("speaker") or "").strip()
        holder = str(tom.get("holder") or "").strip()
        if not speaker or speaker != holder:
            raise ValueError(f"{dataset} {dialogue_id} turn {index} holder is not the speaker.")
        listener = _listener(utterance, speaker, participants)
        question_text = str(block.get("question") or "").strip()
        if not question_text:
            raise ValueError(f"{dataset} {dialogue_id} turn {index} has no question text.")
        options = {
            str(letter).strip().upper(): str(text)
            for letter, text in block["options"].items()
        }
        correct = str(block.get("correct") or "").strip().upper()
        if correct not in options:
            raise ValueError(f"{dataset} {dialogue_id} turn {index} answer is outside its options.")
        meta = block.get("meta") if isinstance(block.get("meta"), dict) else {}
        order_value = tom.get("order", meta.get("order"))
        try:
            order = int(order_value)
        except (TypeError, ValueError):
            raise ValueError(f"{dataset} {dialogue_id} turn {index} has no order.") from None
        false_belief = bool(meta.get("false_belief"))
        prefix = tuple(dialtom._turn(raw) for raw in utterances[: index + 1])
        hidden = tuple(dialtom._turn(raw) for raw in utterances[index + 1 :] + continuation)
        gold_reply = None
        if index + 1 < len(utterances):
            gold_reply = hidden[0]
            if gold_reply.speaker != listener:
                raise ValueError(
                    f"{dataset} {dialogue_id} turn {index} next speaker is {gold_reply.speaker}, not {listener}."
                )
        utt_id = str(utterance.get("utt_id") or f"u{index}")
        questions.append(TomatoQuestion(
            dataset=dataset,
            dialogue_id=dialogue_id,
            utt_id=utt_id,
            listener=listener,
            speaker=speaker,
            about=str(tom.get("about") or "").strip(),
            order=order,
            false_belief=false_belief,
            dimension=dimension,
            question_text=question_text,
            options=options,
            correct=correct,
            prefix=prefix,
            hidden_turns=hidden,
            gold_reply=gold_reply,
            counterfactual_texts=_withheld(block),
        ))
    return questions


def load_items(path: Path, dataset: str) -> list[TomatoQuestion]:
    with path.open(encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, list):
        raise ValueError(f"{path.name} is not a list of dialogues.")
    items: list[TomatoQuestion] = []
    seen: set[str] = set()
    for dialogue in raw:
        for question in parse_dialogue(dialogue, dataset):
            if question.item_id in seen:
                raise ValueError(f"{dataset} repeats {question.item_id}.")
            seen.add(question.item_id)
            items.append(question)
    items.sort(key=_sort_key)
    return items


def _first_dialogues(items: list[TomatoQuestion], limit: int) -> list[TomatoQuestion]:
    kept: list[TomatoQuestion] = []
    seen: list[str] = []
    for item in items:
        if item.dialogue_id not in seen:
            if len(seen) >= limit:
                continue
            seen.append(item.dialogue_id)
        kept.append(item)
    return kept


def load_selected(datasets: list[str], limit: int) -> dict[str, list[TomatoQuestion]]:
    selected = {}
    for dataset in datasets:
        path = DATASETS[dataset]
        if not path.is_file():
            raise ValueError(f"Missing {dataset} file: {path}")
        items = load_items(path, dataset)
        if limit:
            items = _first_dialogues(items, limit)
        selected[dataset] = items
    return selected


def role_card(item: TomatoQuestion, *, answering: bool) -> str:
    text = (
        f"You are {item.listener}. "
        f"The other person is {item.speaker}. "
        "You are inside this conversation and know only the turns shown to you."
    )
    if answering:
        text += f" Answer the question about {item.speaker}'s mental state at the current moment."
    return text


def format_options(item: TomatoQuestion) -> str:
    lines = [item.question_text]
    for letter in sorted(item.options):
        lines.append(f"{letter}. {item.options[letter]}")
    return "\n".join(lines)


def quiz_messages(item: TomatoQuestion, mode: str, private_context: str = "") -> list[dict[str, str]]:
    rule = COT_RULE if mode == "cot" else BASIC_RULE
    parts = [
        "Conversation so far:",
        dialtom.transcript(item.prefix),
        "",
        "Question:",
        format_options(item),
    ]
    if private_context.strip():
        parts.extend([
            "",
            "Private note for you only. It was not spoken in the conversation:",
            private_context.strip(),
        ])
    return [
        {"role": "system", "content": role_card(item, answering=True) + "\n\n" + rule},
        {"role": "user", "content": "\n".join(parts)},
    ]


def coach_messages(item: TomatoQuestion) -> list[dict[str, str]]:
    system = (
        f"You are a theory-of-mind coach for {item.listener}. "
        f"Describe {item.speaker}'s current belief, desire, intention, emotion, and knowledge. "
        "Use only the conversation. Write at most 150 words in short bullets. "
        "Do not choose option letters."
    )
    user = "Conversation so far:\n" + dialtom.transcript(item.prefix)
    return [
        {"role": "system", "content": system + "\n\n" + role_card(item, answering=False)},
        {"role": "user", "content": user},
    ]


def empty_belief() -> dict[str, str]:
    return {field: "Unknown so far." for field in BELIEF_FIELDS}


def belief_messages(item: TomatoQuestion, state: dict[str, str], turn_index: int) -> list[dict[str, str]]:
    turn = item.prefix[turn_index]
    system = (
        f"You maintain {item.listener}'s running model of {item.speaker}. "
        "Update it after the new utterance. Each field is one short sentence. "
        "If a field is unchanged, keep the previous sentence. "
        "Return only a JSON object with keys belief, desire, intention, emotion, and knowledge."
    )
    user = (
        "Current model:\n"
        + json.dumps(state, ensure_ascii=False)
        + "\n\nNew utterance:\n"
        + dialtom.format_turn(turn)
    )
    return [
        {"role": "system", "content": system + "\n\n" + role_card(item, answering=False)},
        {"role": "user", "content": user},
    ]


def render_belief(state: dict[str, str], item: TomatoQuestion) -> str:
    labels = (
        ("belief", "Belief"),
        ("desire", "Desire"),
        ("intention", "Intention"),
        ("emotion", "Emotion"),
        ("knowledge", "Knowledge"),
    )
    lines = [f"Current model of {item.speaker}:"]
    for field, label in labels:
        lines.append(f"{label}: {state.get(field) or 'Unknown so far.'}")
    return "\n".join(lines)


def extract_json_object(text: str) -> dict[str, Any] | None:
    decoder = json.JSONDecoder()
    pieces = [text.strip()]
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.S | re.I)
    if fenced:
        pieces.insert(0, fenced.group(1).strip())
    for piece in pieces:
        try:
            value = json.loads(piece)
        except json.JSONDecodeError:
            value = None
        if isinstance(value, dict):
            return value
        for index, character in enumerate(piece):
            if character != "{":
                continue
            try:
                value, _end = decoder.raw_decode(piece[index:])
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                return value
    return None


def parse_answer(text: str, item: TomatoQuestion) -> str:
    payload = extract_json_object(text) or {}
    allowed = set(item.options)
    candidates = [payload.get("answer"), payload.get(item.dimension)]
    answers = payload.get("answers")
    if isinstance(answers, dict):
        candidates.append(answers.get("answer"))
        candidates.append(answers.get(item.dimension))
    for raw in candidates:
        letter = dialtom.normalize_letter(raw, allowed)
        if letter:
            return letter
    return ""


def parse_belief_state(text: str, previous: dict[str, str]) -> tuple[dict[str, str], bool]:
    payload = extract_json_object(text)
    updated = dict(previous)
    if not isinstance(payload, dict):
        return updated, False
    ok = True
    for field in BELIEF_FIELDS:
        value = payload.get(field)
        if isinstance(value, str) and value.strip():
            updated[field] = " ".join(value.split())
        else:
            ok = False
    return updated, ok


def score_question(item: TomatoQuestion, predicted: str) -> dict[str, Any]:
    return {
        "dimension": item.dimension,
        "question": item.question_text,
        "order": item.order,
        "false_belief": item.false_belief,
        "gold": item.correct,
        "predicted": predicted,
        "correct": bool(predicted) and predicted == item.correct,
    }


def planned_calls(item: TomatoQuestion, mode: str) -> int:
    if mode in ("basic", "cot"):
        return 1
    if mode == "tom_coach":
        return 2
    if mode == "tom_belief":
        return len(item.prefix) + 1
    raise ValueError(f"Unknown mode: {mode}")


def run_question(client: Any, item: TomatoQuestion, mode: str) -> dict[str, Any]:
    if mode not in MODES:
        raise ValueError(f"Unknown mode: {mode}")
    logged = _Logged(item.dataset, item.item_id)
    calls = 0
    coach_note = None
    belief_state = None
    belief_failures = 0
    private = ""
    if mode == "tom_coach":
        messages = coach_messages(item)
        dialtom.ensure_safe(item, messages, item.prefix, include_options=False)
        coach_note = client.complete(messages, kind="coach", dialogue=logged, mode=mode)
        calls += 1
        private = coach_note.strip()
    elif mode == "tom_belief":
        state = empty_belief()
        for index in range(len(item.prefix)):
            messages = belief_messages(item, state, index)
            dialtom.ensure_safe(item, messages, item.prefix[: index + 1], include_options=False)
            raw_state = client.complete(messages, kind="belief", dialogue=logged, mode=mode)
            calls += 1
            state, ok = parse_belief_state(raw_state, state)
            if not ok:
                belief_failures += 1
        belief_state = state
        private = render_belief(state, item)

    messages = quiz_messages(item, mode, private)
    dialtom.ensure_safe(item, messages, item.prefix, include_options=True)
    raw_answer = client.complete(messages, kind="quiz", dialogue=logged, mode=mode)
    calls += 1
    scored = score_question(item, parse_answer(raw_answer, item))
    return {
        "complete": True,
        "benchmark": BENCHMARK,
        "prompt_version": PROMPT_VERSION,
        "dataset": item.dataset,
        "dialogue_id": item.dialogue_id,
        "utt_id": item.utt_id,
        "item_id": item.item_id,
        "mode": mode,
        "model": client.model,
        "endpoint": dialtom.NVIDIA_BASE_URL,
        "listener": item.listener,
        "speaker": item.speaker,
        "about": item.about,
        "order": item.order,
        "false_belief": item.false_belief,
        "dimension": item.dimension,
        "has_gold_reply": item.gold_reply is not None,
        "prefix_turns": len(item.prefix),
        "calls": calls,
        "belief_parse_failures": belief_failures,
        "coach_note": coach_note,
        "belief_state": belief_state,
        "questions": [scored],
        "correct": int(scored["correct"]),
        "total": 1,
        "raw_answer": raw_answer,
    }


def result_path(out_dir: Path, item: TomatoQuestion, mode: str) -> Path:
    return out_dir / mode / item.dataset / f"{item.item_id}.json"


def is_complete_record(record: Any, model: str, mode: str, dataset: str, item_id: str) -> bool:
    if not isinstance(record, dict) or record.get("complete") is not True:
        return False
    questions = record.get("questions")
    if not isinstance(questions, list) or len(questions) != 1 or not isinstance(questions[0], dict):
        return False
    return (
        "correct" in questions[0]
        and record.get("prompt_version") == PROMPT_VERSION
        and record.get("benchmark") == BENCHMARK
        and record.get("model") == model
        and record.get("mode") == mode
        and record.get("dataset") == dataset
        and record.get("item_id") == item_id
    )


def collect_records(out_dir: Path, model: str) -> list[dict[str, Any]]:
    if not out_dir.is_dir():
        return []
    records = []
    for path in sorted(out_dir.glob("*/*/*.json")):
        if path.name.endswith(".error.json"):
            continue
        record = dialtom.read_json(path)
        mode, dataset = path.parts[-3], path.parts[-2]
        if is_complete_record(record, model, mode, dataset, path.stem):
            records.append(record)
    return records


def explode_questions(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for record in records:
        for question in record.get("questions") or []:
            if not isinstance(question, dict):
                continue
            rows.append({
                "mode": str(record.get("mode") or ""),
                "dataset": str(record.get("dataset") or ""),
                "dimension": str(question.get("dimension") or ""),
                "order": str(question.get("order") if question.get("order") is not None else ""),
                "false_belief": "true" if question.get("false_belief") else "false",
                "correct": bool(question.get("correct")),
            })
    return rows


def build_summary(records: list[dict[str, Any]], model: str) -> dict[str, Any]:
    rows = explode_questions(records)
    by_mode: dict[str, Any] = {}
    for mode in dialtom._ordered((row["mode"] for row in rows), MODES):
        mode_rows = [row for row in rows if row["mode"] == mode]
        by_mode[mode] = {
            **dialtom.tally(row["correct"] for row in mode_rows),
            "by_dataset": {
                dataset: dialtom.tally(row["correct"] for row in mode_rows if row["dataset"] == dataset)
                for dataset in dialtom._ordered((row["dataset"] for row in mode_rows), tuple(DATASETS))
            },
            "by_dimension": {
                dimension: dialtom.tally(row["correct"] for row in mode_rows if row["dimension"] == dimension)
                for dimension in dialtom._ordered((row["dimension"] for row in mode_rows), DIMENSIONS)
            },
            "by_order": {
                order: dialtom.tally(row["correct"] for row in mode_rows if row["order"] == order)
                for order in dialtom._ordered((row["order"] for row in mode_rows), ("1", "2"))
            },
            "by_false_belief": {
                flag: dialtom.tally(row["correct"] for row in mode_rows if row["false_belief"] == flag)
                for flag in dialtom._ordered((row["false_belief"] for row in mode_rows), ("true", "false"))
            },
        }
    return {
        "benchmark": BENCHMARK,
        "model": model,
        "endpoint": dialtom.NVIDIA_BASE_URL,
        "prompt_version": PROMPT_VERSION,
        "chance": CHANCE,
        "questions": len(rows),
        "by_mode": by_mode,
    }


def summary_csv_rows(records: list[dict[str, Any]]) -> list[dict[str, str]]:
    rows = explode_questions(records)
    emitted: list[dict[str, str]] = []

    def emit(level: str, mode: str, dataset: str, dimension: str, order: str, false_belief: str, subset: list[dict[str, Any]]) -> None:
        block = dialtom.tally(item["correct"] for item in subset)
        accuracy = "" if block["accuracy"] is None else f"{block['accuracy']:.6f}"
        emitted.append({
            "level": level,
            "mode": mode,
            "dataset": dataset,
            "dimension": dimension,
            "order": order,
            "false_belief": false_belief,
            "correct": str(block["correct"]),
            "total": str(block["total"]),
            "accuracy": accuracy,
        })

    for mode in dialtom._ordered((row["mode"] for row in rows), MODES):
        mode_rows = [row for row in rows if row["mode"] == mode]
        emit("mode", mode, "", "", "", "", mode_rows)
        for dataset in dialtom._ordered((row["dataset"] for row in mode_rows), tuple(DATASETS)):
            emit("dataset", mode, dataset, "", "", "", [row for row in mode_rows if row["dataset"] == dataset])
        for dimension in dialtom._ordered((row["dimension"] for row in mode_rows), DIMENSIONS):
            emit("dimension", mode, "", dimension, "", "", [row for row in mode_rows if row["dimension"] == dimension])
        for order in dialtom._ordered((row["order"] for row in mode_rows), ("1", "2")):
            emit("order", mode, "", "", order, "", [row for row in mode_rows if row["order"] == order])
        for flag in dialtom._ordered((row["false_belief"] for row in mode_rows), ("true", "false")):
            emit("false_belief", mode, "", "", "", flag, [row for row in mode_rows if row["false_belief"] == flag])
    return emitted


def write_summary(out_dir: Path, records: list[dict[str, Any]], model: str) -> dict[str, Any]:
    summary = build_summary(records, model)
    dialtom.write_json(out_dir / "summary.json", summary)
    csv_path = out_dir / "summary.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = csv_path.with_suffix(csv_path.suffix + ".tmp")
    fieldnames = [
        "level", "mode", "dataset", "dimension", "order", "false_belief",
        "correct", "total", "accuracy",
    ]
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_csv_rows(records))
    temporary.replace(csv_path)
    return summary


def format_summary(summary: dict[str, Any]) -> str:
    lines = ["mode        accuracy  correct/total"]
    for mode, block in summary["by_mode"].items():
        accuracy = "n/a" if block["accuracy"] is None else f"{block['accuracy']:.3f}"
        lines.append(f"{mode:<11} {accuracy:>8}  {block['correct']}/{block['total']}")
        for dataset, subset in block["by_dataset"].items():
            subset_accuracy = "n/a" if subset["accuracy"] is None else f"{subset['accuracy']:.3f}"
            lines.append(f"  {dataset:<9} {subset_accuracy:>8}  {subset['correct']}/{subset['total']}")
    if len(lines) == 1:
        lines.append("(no completed questions)")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="ToMATO (fb, first, second): score mental-state questions on gold dialogues.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--datasets", default="fb,first,second", help="Comma-separated subset: fb, first, second")
    parser.add_argument("--modes", default="basic,cot,tom_coach,tom_belief", help="Comma-separated agent modes")
    parser.add_argument("--limit", type=int, default=0, help="Maximum dialogues per dataset. 0 means all. Every labeled turn in those dialogues is scored.")
    parser.add_argument("--resume", action="store_true", help="Skip questions that already have a completed result for this model")
    parser.add_argument("--model", default=dialtom.NVIDIA_MODEL, help="Model name on the NVIDIA integrate endpoint")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--thinking", action="store_true", help="Enable model reasoning. Off by default for short JSON answers.")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "tomato")
    args = parser.parse_args(argv)
    try:
        datasets = dialtom._split_names(args.datasets, DATASETS, "datasets")
        modes = dialtom._split_names(args.modes, MODES, "modes")
        if args.limit < 0:
            raise ValueError("--limit cannot be negative.")
        if args.max_tokens < 1:
            raise ValueError("--max-tokens must be positive.")
        if args.timeout <= 0:
            raise ValueError("--timeout must be positive.")
        selected = load_selected(datasets, args.limit)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 2

    api_key = os.environ.get("NVIDIA_API_KEY", "").strip()
    if not api_key or api_key in {"$NVIDIA_API_KEY", "${NVIDIA_API_KEY}"}:
        print(
            "NVIDIA_API_KEY is missing. Launch with: "
            "uv run --no-dev --env-file .env --with openai python eval_tomato_tom.py",
            file=sys.stderr,
        )
        return 2

    out_dir = args.out_dir.expanduser().resolve()
    pending: list[tuple[str, TomatoQuestion]] = []
    skipped = 0
    for mode in modes:
        for dataset in datasets:
            for item in selected[dataset]:
                path = result_path(out_dir, item, mode)
                existing = dialtom.read_json(path) if args.resume and path.is_file() else None
                if existing is not None and is_complete_record(existing, args.model, mode, dataset, item.item_id):
                    skipped += 1
                else:
                    pending.append((mode, item))

    planned = sum(planned_calls(item, mode) for mode, item in pending)
    counts = ", ".join(
        f"{dataset} {len({item.dialogue_id for item in selected[dataset]})} dialogues / {len(selected[dataset])} questions"
        for dataset in datasets
    )
    with_reply = sum(item.gold_reply is not None for dataset in datasets for item in selected[dataset])
    question_total = sum(len(selected[dataset]) for dataset in datasets)
    print(f"Model: {args.model}", flush=True)
    print(f"ToMATO: {counts}", flush=True)
    print(f"Questions with a following utterance: {with_reply}/{question_total}.", flush=True)
    print(f"Pending calls: {planned}. Resume skips: {skipped}.", flush=True)
    if not pending:
        summary = write_summary(out_dir, collect_records(out_dir, args.model), args.model)
        print(format_summary(summary), flush=True)
        print(f"Wrote {out_dir / 'summary.json'}", flush=True)
        return 0

    client = dialtom.NvidiaClient(
        api_key,
        log_path=out_dir / "calls.jsonl",
        model=args.model,
        max_tokens=args.max_tokens,
        timeout=args.timeout,
        thinking=args.thinking,
    )
    failures = 0
    try:
        for mode, item in pending:
            path = result_path(out_dir, item, mode)
            try:
                record = run_question(client, item, mode)
            except Exception as error:
                failures += 1
                message = dialtom.redact(f"{type(error).__name__}: {error}", api_key)
                dialtom.write_json(path.with_name(path.stem + ".error.json"), {
                    "complete": False,
                    "benchmark": BENCHMARK,
                    "dataset": item.dataset,
                    "dialogue_id": item.dialogue_id,
                    "utt_id": item.utt_id,
                    "item_id": item.item_id,
                    "mode": mode,
                    "model": args.model,
                    "error": message,
                })
                print(f"{item.dataset} {item.item_id} {mode} failed: {message}", file=sys.stderr, flush=True)
                continue
            dialtom.write_json(path, record)
            error_file = path.with_name(path.stem + ".error.json")
            if error_file.is_file():
                error_file.unlink()
            print(
                f"{item.dataset} {item.item_id} {mode} {record['correct']}/{record['total']}",
                flush=True,
            )
    finally:
        client.close()

    summary = write_summary(out_dir, collect_records(out_dir, args.model), args.model)
    print(format_summary(summary), flush=True)
    print(f"Wrote {out_dir / 'summary.json'}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
