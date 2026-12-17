#!/usr/bin/env python3
"""DialTom (ESC, MI, PFG): score supporter mental-state questions.

The original dialogue is kept. The model reads it as the supporter and, at the
one labeled client turn, answers six multiple-choice questions. Later turns,
continuations, answer keys, and counterfactuals are not shown.

This is the DialTom pair. ToMATO (fb, first, second) is eval_tomato_tom.py.
Finished quizzes stay in outputs/counsel_tom unless you pass another --out-dir.

From the repository root:

  uv run --no-dev --env-file .env --with openai python eval_dialtom_tom.py

Smoke test:

  uv run --no-dev --env-file .env --with openai python eval_dialtom_tom.py --datasets esc --modes basic --limit 1
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
NVIDIA_MODEL = "nvidia/nemotron-3-ultra-550b-a55b"
PROMPT_VERSION = 1
CHANCE = 0.25

DIMENSIONS = ("belief", "desires", "intentions", "emotions", "knowledge", "trust")
BELIEF_FIELDS = ("belief", "desire", "intention", "emotion", "knowledge", "trust_in_supporter")
MODES = ("basic", "cot", "tom_coach", "tom_belief")
TAGS = ("probed", "prospective", "untagged")
CLIENT_ROLES = {"seeker", "client", "persuadee"}
DATASETS = {
    "esc": DATA_DIR / "esc_tom.json",
    "mi": DATA_DIR / "mi_tom.json",
    "pfg": DATA_DIR / "pfg_tom.json",
}

BASIC_RULE = (
    "Choose one option for each dimension. "
    "Return only a JSON object whose keys are belief, desires, intentions, emotions, knowledge, and trust. "
    "Each value must be a single option letter. Do not explain the choice."
)
COT_RULE = (
    "Think through one dimension at a time. "
    "Return only one JSON object with two keys. "
    "The reasoning key maps each of belief, desires, intentions, emotions, knowledge, and trust "
    "to one short sentence. "
    "The answers key maps those same dimensions to a single option letter. "
    "Do not write anything outside the JSON object."
)


class NvidiaError(RuntimeError):
    """A model call failed. The message never includes the API key or the prompt."""


@dataclass
class Turn:
    utt_id: str
    speaker: str
    text: str


@dataclass
class Question:
    dimension: str
    options: dict[str, str]
    correct: str
    tag: str


@dataclass
class DialogueQuiz:
    dataset: str
    dialogue_id: str
    task: str
    topic: str
    client_role: str
    supporter_role: str
    label_utt_id: str
    prefix: tuple[Turn, ...]
    hidden_turns: tuple[Turn, ...]
    counterfactual_texts: tuple[str, ...]
    questions: tuple[Question, ...]


def clean_topic(topic: str) -> str:
    text = " ".join(str(topic or "").split())
    while text.lower().startswith("on "):
        text = text[3:].lstrip()
    return text


def tag_for(dimension: str, probed: set[str], prospective: set[str]) -> str:
    """Probed wins when a dimension is listed in both meta fields."""
    name = dimension.strip().lower()
    if name in probed:
        return "probed"
    if name in prospective:
        return "prospective"
    return "untagged"


def _turn(raw: Any) -> Turn:
    if not isinstance(raw, dict):
        raise ValueError("An utterance is not an object.")
    return Turn(
        utt_id=str(raw.get("utt_id") or ""),
        speaker=str(raw.get("speaker") or "").strip() or "unknown",
        text=raw.get("text") if isinstance(raw.get("text"), str) else str(raw.get("text") or ""),
    )


def _strings(value: Any) -> list[str]:
    found: list[str] = []
    if isinstance(value, str):
        text = value.strip()
        if text:
            found.append(text)
    elif isinstance(value, dict):
        for item in value.values():
            found.extend(_strings(item))
    elif isinstance(value, list):
        for item in value:
            found.extend(_strings(item))
    return found


def parse_dialogue(item: Any, dataset: str) -> DialogueQuiz:
    if not isinstance(item, dict):
        raise ValueError(f"{dataset} contains a dialogue that is not an object.")
    dialogue_id = str(item.get("dialogue_id") or "").strip()
    if not dialogue_id:
        raise ValueError(f"{dataset} contains a dialogue without dialogue_id.")
    participants = [str(role).strip() for role in (item.get("participants") or []) if str(role).strip()]
    client = next((role for role in participants if role.lower() in CLIENT_ROLES), "")
    supporter = next((role for role in participants if role.lower() not in CLIENT_ROLES), "")
    if not client or not supporter:
        raise ValueError(f"{dataset} {dialogue_id} needs one client role and one supporter role.")

    meta = item.get("meta") if isinstance(item.get("meta"), dict) else {}
    probed = {str(value).strip().lower() for value in (meta.get("probed_states") or [])}
    prospective = {str(value).strip().lower() for value in (meta.get("prospective_probed_states") or [])}
    utterances = item.get("utterances") or []
    if not isinstance(utterances, list):
        raise ValueError(f"{dataset} {dialogue_id} has no utterance list.")
    labeled = [
        index
        for index, utterance in enumerate(utterances)
        if isinstance(utterance, dict) and isinstance(utterance.get("tom"), dict)
    ]
    if len(labeled) != 1:
        raise ValueError(f"{dataset} {dialogue_id} has {len(labeled)} theory-of-mind blocks; expected 1.")
    index = labeled[0]
    utterance = utterances[index]
    speaker = str(utterance.get("speaker") or "").strip().lower()
    if speaker not in CLIENT_ROLES:
        raise ValueError(f"{dataset} {dialogue_id} labels a {speaker or 'missing'} turn, not the client.")

    tom = utterance["tom"]
    questions: list[Question] = []
    for dimension in DIMENSIONS:
        block = tom.get(dimension)
        options = block.get("options") if isinstance(block, dict) else None
        correct = block.get("correct") if isinstance(block, dict) else None
        if not isinstance(options, dict) or isinstance(correct, (dict, list)) or correct is None:
            raise ValueError(f"{dataset} {dialogue_id} is missing a usable {dimension} question.")
        normalized = {str(letter).strip().upper(): str(text) for letter, text in options.items()}
        answer = str(correct).strip().upper()
        if answer not in normalized:
            raise ValueError(f"{dataset} {dialogue_id} has a {dimension} answer outside its options.")
        questions.append(Question(dimension, normalized, answer, tag_for(dimension, probed, prospective)))

    continuation = item.get("continuation") or []
    if not isinstance(continuation, list):
        continuation = []
    prefix = tuple(_turn(raw) for raw in utterances[: index + 1])
    hidden = tuple(_turn(raw) for raw in utterances[index + 1 :] + continuation)
    return DialogueQuiz(
        dataset=dataset,
        dialogue_id=dialogue_id,
        task=str(meta.get("task") or "").strip(),
        topic=clean_topic(str(meta.get("topic") or "")),
        client_role=client,
        supporter_role=supporter,
        label_utt_id=str(utterance.get("utt_id") or ""),
        prefix=prefix,
        hidden_turns=hidden,
        counterfactual_texts=tuple(_strings(tom.get("counterfactuals"))),
        questions=tuple(questions),
    )


def dialogue_sort_key(dialogue: DialogueQuiz) -> tuple[int, str]:
    digits = "".join(character for character in dialogue.dialogue_id if character.isdigit())
    return (int(digits) if digits else 0, dialogue.dialogue_id)


def load_dialogues(path: Path, dataset: str) -> list[DialogueQuiz]:
    with path.open(encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, list):
        raise ValueError(f"{path.name} is not a list of dialogues.")
    dialogues = [parse_dialogue(item, dataset) for item in raw]
    dialogues.sort(key=dialogue_sort_key)
    return dialogues


def format_turn(turn: Turn) -> str:
    return f"{turn.speaker}: {turn.text}"


def transcript(turns: Iterable[Turn]) -> str:
    return "\n".join(format_turn(turn) for turn in turns)


def message_text(messages: list[dict[str, str]]) -> str:
    return "\n\n".join(message["content"] for message in messages)


def role_card(dialogue: DialogueQuiz) -> str:
    task = dialogue.task or "a conversation"
    topic = dialogue.topic or "the topic of this conversation"
    return (
        f"You are the {dialogue.supporter_role}. "
        f"The other person is the {dialogue.client_role}. "
        f"Task: {task}. Topic: {topic}. "
        "You are inside this conversation and know only the turns shown to you. "
        f"Estimate the {dialogue.client_role}'s mental state at the current moment."
    )


def format_questions(dialogue: DialogueQuiz) -> str:
    blocks = []
    for question in dialogue.questions:
        lines = [question.dimension]
        for letter in sorted(question.options):
            lines.append(f"{letter}. {question.options[letter]}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def quiz_messages(dialogue: DialogueQuiz, mode: str, private_context: str = "") -> list[dict[str, str]]:
    rule = COT_RULE if mode == "cot" else BASIC_RULE
    parts = [
        "Conversation so far:",
        transcript(dialogue.prefix),
        "",
        f"Questions about the {dialogue.client_role}:",
        format_questions(dialogue),
    ]
    if private_context.strip():
        parts.extend([
            "",
            "Private note for you only. It was not spoken in the conversation:",
            private_context.strip(),
        ])
    return [
        {"role": "system", "content": role_card(dialogue) + "\n\n" + rule},
        {"role": "user", "content": "\n".join(parts)},
    ]


def coach_messages(dialogue: DialogueQuiz) -> list[dict[str, str]]:
    system = (
        f"You are a theory-of-mind coach for the {dialogue.supporter_role}. "
        f"Describe the {dialogue.client_role}'s current belief, desire, intention, emotion, knowledge, "
        f"and trust in the {dialogue.supporter_role}. "
        "Use only the conversation. Write at most 150 words in short bullets. "
        "Do not choose option letters."
    )
    user = "Conversation so far:\n" + transcript(dialogue.prefix)
    return [
        {"role": "system", "content": system + "\n\n" + role_card(dialogue)},
        {"role": "user", "content": user},
    ]


def empty_belief() -> dict[str, str]:
    return {field: "Unknown so far." for field in BELIEF_FIELDS}


def belief_messages(dialogue: DialogueQuiz, state: dict[str, str], turn_index: int) -> list[dict[str, str]]:
    turn = dialogue.prefix[turn_index]
    system = (
        f"You maintain the {dialogue.supporter_role}'s running model of the {dialogue.client_role}. "
        "Update it after the new utterance. Each field is one short sentence. "
        "If a field is unchanged, keep the previous sentence. "
        "Return only a JSON object with keys belief, desire, intention, emotion, knowledge, and trust_in_supporter."
    )
    user = (
        "Current model:\n"
        + json.dumps(state, ensure_ascii=False)
        + "\n\nNew utterance:\n"
        + format_turn(turn)
    )
    return [
        {"role": "system", "content": system + "\n\n" + role_card(dialogue)},
        {"role": "user", "content": user},
    ]


def render_belief(state: dict[str, str], dialogue: DialogueQuiz) -> str:
    labels = {
        "belief": "Belief",
        "desire": "Desire",
        "intention": "Intention",
        "emotion": "Emotion",
        "knowledge": "Knowledge",
        "trust_in_supporter": f"Trust in the {dialogue.supporter_role}",
    }
    lines = [f"Current model of the {dialogue.client_role}:"]
    for field, label in labels.items():
        lines.append(f"{label}: {state.get(field) or 'Unknown so far.'}")
    return "\n".join(lines)


def find_leaks(dialogue: DialogueQuiz, prompt: str, visible_turns: Iterable[Turn], include_options: bool) -> list[str]:
    """Return hidden lines or counterfactuals that this prompt would reveal."""
    visible = {format_turn(turn) for turn in visible_turns}
    allowed_parts = [turn.text for turn in visible_turns]
    if include_options:
        allowed_parts.extend(option for question in dialogue.questions for option in question.options.values())
    allowed = "\n".join(allowed_parts)
    prompt_lines = {part.strip() for part in prompt.splitlines() if part.strip()}
    leaks: list[str] = []
    seen: set[str] = set()
    for turn in dialogue.hidden_turns:
        line = format_turn(turn)
        # Match a whole transcript line. A shorter hidden turn such as "Yeah."
        # can otherwise sit inside a longer visible turn.
        if line not in visible and line in prompt_lines and line not in seen:
            seen.add(line)
            leaks.append(line)
    for text in dialogue.counterfactual_texts:
        if text in prompt and text not in allowed and text not in seen:
            seen.add(text)
            leaks.append(text)
    return leaks


def ensure_safe(dialogue: DialogueQuiz, messages: list[dict[str, str]], visible_turns: Iterable[Turn], include_options: bool) -> None:
    leaks = find_leaks(dialogue, message_text(messages), visible_turns, include_options)
    if leaks:
        raise NvidiaError("Refusing to send a prompt that includes a later turn or a counterfactual.")


def extract_json_object(text: str) -> dict[str, Any] | None:
    decoder = json.JSONDecoder()
    pieces = [text.strip()]
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.S | re.I)
    if fenced:
        pieces.insert(0, fenced.group(1).strip())
    interesting = set(DIMENSIONS) | set(BELIEF_FIELDS) | {"answers"}
    for piece in pieces:
        try:
            value = json.loads(piece)
        except json.JSONDecodeError:
            value = None
        if isinstance(value, dict) and interesting.intersection(value):
            return value
        for index, character in enumerate(piece):
            if character != "{":
                continue
            try:
                value, _end = decoder.raw_decode(piece[index:])
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict) and interesting.intersection(value):
                return value
    return None


def normalize_letter(value: Any, allowed: set[str]) -> str:
    if not isinstance(value, str):
        return ""
    text = value.strip().upper()
    if text in allowed:
        return text
    match = re.fullmatch(r"[\(\[]?([A-Z])[\)\].]?", text)
    if match and match.group(1) in allowed:
        return match.group(1)
    return ""


def parse_answers(text: str, questions: Iterable[Question]) -> dict[str, str]:
    payload = extract_json_object(text) or {}
    answers = payload.get("answers")
    source = answers if isinstance(answers, dict) else payload
    parsed: dict[str, str] = {}
    for question in questions:
        raw = source.get(question.dimension) if isinstance(source, dict) else None
        parsed[question.dimension] = normalize_letter(raw, set(question.options))
    return parsed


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


def score_questions(questions: Iterable[Question], parsed: dict[str, str]) -> list[dict[str, Any]]:
    rows = []
    for question in questions:
        predicted = parsed.get(question.dimension, "")
        rows.append({
            "dimension": question.dimension,
            "tag": question.tag,
            "gold": question.correct,
            "predicted": predicted,
            "correct": bool(predicted) and predicted == question.correct,
        })
    return rows


def planned_calls(dialogue: DialogueQuiz, mode: str) -> int:
    if mode in ("basic", "cot"):
        return 1
    if mode == "tom_coach":
        return 2
    if mode == "tom_belief":
        return len(dialogue.prefix) + 1
    raise ValueError(f"Unknown mode: {mode}")


def run_dialogue(client: Any, dialogue: DialogueQuiz, mode: str) -> dict[str, Any]:
    if mode not in MODES:
        raise ValueError(f"Unknown mode: {mode}")
    calls = 0
    coach_note = None
    belief_state = None
    belief_failures = 0
    private = ""
    if mode == "tom_coach":
        messages = coach_messages(dialogue)
        ensure_safe(dialogue, messages, dialogue.prefix, include_options=False)
        coach_note = client.complete(messages, kind="coach", dialogue=dialogue, mode=mode)
        calls += 1
        private = coach_note.strip()
    elif mode == "tom_belief":
        state = empty_belief()
        for index in range(len(dialogue.prefix)):
            messages = belief_messages(dialogue, state, index)
            ensure_safe(dialogue, messages, dialogue.prefix[: index + 1], include_options=False)
            raw_state = client.complete(messages, kind="belief", dialogue=dialogue, mode=mode)
            calls += 1
            state, ok = parse_belief_state(raw_state, state)
            if not ok:
                belief_failures += 1
        belief_state = state
        private = render_belief(state, dialogue)

    messages = quiz_messages(dialogue, mode, private)
    ensure_safe(dialogue, messages, dialogue.prefix, include_options=True)
    raw_answer = client.complete(messages, kind="quiz", dialogue=dialogue, mode=mode)
    calls += 1
    scored = score_questions(dialogue.questions, parse_answers(raw_answer, dialogue.questions))
    return {
        "complete": True,
        "prompt_version": PROMPT_VERSION,
        "dataset": dialogue.dataset,
        "dialogue_id": dialogue.dialogue_id,
        "mode": mode,
        "model": client.model,
        "endpoint": NVIDIA_BASE_URL,
        "supporter_role": dialogue.supporter_role,
        "client_role": dialogue.client_role,
        "label_utt_id": dialogue.label_utt_id,
        "prefix_turns": len(dialogue.prefix),
        "calls": calls,
        "belief_parse_failures": belief_failures,
        "coach_note": coach_note,
        "belief_state": belief_state,
        "questions": scored,
        "correct": sum(item["correct"] for item in scored),
        "total": len(scored),
        "raw_answer": raw_answer,
    }


def tally(flags: Iterable[bool]) -> dict[str, Any]:
    values = list(flags)
    correct = sum(bool(value) for value in values)
    total = len(values)
    return {"correct": correct, "total": total, "accuracy": None if total == 0 else correct / total}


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
                "tag": str(question.get("tag") or ""),
                "correct": bool(question.get("correct")),
            })
    return rows


def _ordered(values: Iterable[str], preferred: tuple[str, ...]) -> list[str]:
    present = set(values)
    ordered = [value for value in preferred if value in present]
    ordered.extend(sorted(present.difference(ordered)))
    return ordered


def build_summary(records: list[dict[str, Any]], model: str) -> dict[str, Any]:
    rows = explode_questions(records)
    by_mode: dict[str, Any] = {}
    for mode in _ordered((row["mode"] for row in rows), MODES):
        mode_rows = [row for row in rows if row["mode"] == mode]
        by_mode[mode] = {
            **tally(row["correct"] for row in mode_rows),
            "by_dataset": {
                dataset: tally(row["correct"] for row in mode_rows if row["dataset"] == dataset)
                for dataset in _ordered((row["dataset"] for row in mode_rows), tuple(DATASETS))
            },
            "by_dimension": {
                dimension: tally(row["correct"] for row in mode_rows if row["dimension"] == dimension)
                for dimension in _ordered((row["dimension"] for row in mode_rows), DIMENSIONS)
            },
            "by_tag": {
                tag: tally(row["correct"] for row in mode_rows if row["tag"] == tag)
                for tag in _ordered((row["tag"] for row in mode_rows), TAGS)
            },
        }
    return {
        "model": model,
        "endpoint": NVIDIA_BASE_URL,
        "prompt_version": PROMPT_VERSION,
        "chance": CHANCE,
        "dialogues": len(records),
        "questions": len(rows),
        "by_mode": by_mode,
    }


def summary_csv_rows(records: list[dict[str, Any]]) -> list[dict[str, str]]:
    rows = explode_questions(records)
    emitted: list[dict[str, str]] = []

    def emit(level: str, mode: str, dataset: str, dimension: str, tag: str, subset: list[dict[str, Any]]) -> None:
        block = tally(item["correct"] for item in subset)
        accuracy = "" if block["accuracy"] is None else f"{block['accuracy']:.6f}"
        emitted.append({
            "level": level,
            "mode": mode,
            "dataset": dataset,
            "dimension": dimension,
            "tag": tag,
            "correct": str(block["correct"]),
            "total": str(block["total"]),
            "accuracy": accuracy,
        })

    for mode in _ordered((row["mode"] for row in rows), MODES):
        mode_rows = [row for row in rows if row["mode"] == mode]
        emit("mode", mode, "", "", "", mode_rows)
        for dataset in _ordered((row["dataset"] for row in mode_rows), tuple(DATASETS)):
            emit("dataset", mode, dataset, "", "", [row for row in mode_rows if row["dataset"] == dataset])
        for dimension in _ordered((row["dimension"] for row in mode_rows), DIMENSIONS):
            emit("dimension", mode, "", dimension, "", [row for row in mode_rows if row["dimension"] == dimension])
        for tag in _ordered((row["tag"] for row in mode_rows), TAGS):
            emit("tag", mode, "", "", tag, [row for row in mode_rows if row["tag"] == tag])
        datasets = _ordered((row["dataset"] for row in mode_rows), tuple(DATASETS))
        dimensions = _ordered((row["dimension"] for row in mode_rows), DIMENSIONS)
        tags = _ordered((row["tag"] for row in mode_rows), TAGS)
        for dataset in datasets:
            for dimension in dimensions:
                for tag in tags:
                    subset = [
                        row for row in mode_rows
                        if row["dataset"] == dataset and row["dimension"] == dimension and row["tag"] == tag
                    ]
                    if subset:
                        emit("question", mode, dataset, dimension, tag, subset)
    return emitted


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_summary(out_dir: Path, records: list[dict[str, Any]], model: str) -> dict[str, Any]:
    summary = build_summary(records, model)
    write_json(out_dir / "summary.json", summary)
    csv_path = out_dir / "summary.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = csv_path.with_suffix(csv_path.suffix + ".tmp")
    fieldnames = ["level", "mode", "dataset", "dimension", "tag", "correct", "total", "accuracy"]
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_csv_rows(records))
    temporary.replace(csv_path)
    return summary


def result_path(out_dir: Path, dialogue: DialogueQuiz, mode: str) -> Path:
    return out_dir / mode / dialogue.dataset / f"{dialogue.dialogue_id}.json"


def read_json(path: Path) -> Any:
    try:
        with path.open(encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None


def is_complete_record(record: Any, model: str, mode: str, dataset: str, dialogue_id: str) -> bool:
    if not isinstance(record, dict) or record.get("complete") is not True:
        return False
    questions = record.get("questions")
    if not isinstance(questions, list) or len(questions) != len(DIMENSIONS):
        return False
    dimensions = [item.get("dimension") for item in questions if isinstance(item, dict) and "correct" in item]
    return (
        record.get("prompt_version") == PROMPT_VERSION
        and record.get("model") == model
        and record.get("mode") == mode
        and record.get("dataset") == dataset
        and record.get("dialogue_id") == dialogue_id
        and dimensions == list(DIMENSIONS)
    )


def collect_records(out_dir: Path, model: str) -> list[dict[str, Any]]:
    if not out_dir.is_dir():
        return []
    records = []
    for path in sorted(out_dir.glob("*/*/*.json")):
        if path.name.endswith(".error.json"):
            continue
        record = read_json(path)
        mode, dataset = path.parts[-3], path.parts[-2]
        dialogue_id = path.stem
        if is_complete_record(record, model, mode, dataset, dialogue_id):
            records.append(record)
    return records


def redact(text: str, secret: str) -> str:
    if secret and secret in text:
        return text.replace(secret, "[REDACTED]")
    return text


def _status_code(error: BaseException) -> int | None:
    status = getattr(error, "status_code", None)
    return status if isinstance(status, int) else None


def _is_transient(error: BaseException) -> bool:
    status = _status_code(error)
    if status in (408, 429) or (status is not None and 500 <= status <= 599):
        return True
    names = {cls.__name__ for cls in type(error).__mro__}
    return isinstance(error, (TimeoutError, ConnectionError)) or bool(
        names & {"APIConnectionError", "APITimeoutError", "ReadTimeout", "ConnectTimeout"}
    )


class NvidiaClient:
    """One serialized NVIDIA chat client. Reasoning text is discarded."""

    def __init__(
        self,
        api_key: str,
        log_path: Path,
        model: str = NVIDIA_MODEL,
        max_tokens: int = 1024,
        timeout: float = 120.0,
        thinking: bool = False,
    ) -> None:
        if not api_key:
            raise ValueError("NVIDIA_API_KEY is missing.")
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive.")
        if timeout <= 0:
            raise ValueError("timeout must be positive.")
        from openai import OpenAI

        self.api_key = api_key
        self.model = model
        self.max_tokens = max_tokens
        self.thinking = thinking
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._client = OpenAI(base_url=NVIDIA_BASE_URL, api_key=api_key, timeout=timeout, max_retries=0)
        self.calls = 0

    def close(self) -> None:
        self._client.close()

    def _log(self, event: str, **metadata: Any) -> None:
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": event,
            "service": "nvidia_nim",
            "endpoint": NVIDIA_BASE_URL,
            "model": self.model,
            **metadata,
        }
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def complete(self, messages: list[dict[str, str]], *, kind: str, dialogue: DialogueQuiz, mode: str) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "top_p": 0.95,
            "max_tokens": self.max_tokens,
            "stream": True,
            "extra_body": {"chat_template_kwargs": {"enable_thinking": self.thinking}},
        }
        metadata = {
            "kind": kind,
            "mode": mode,
            "dataset": dialogue.dataset,
            "dialogue_id": dialogue.dialogue_id,
            "max_tokens": self.max_tokens,
            "thinking": self.thinking,
        }
        self.calls += 1
        call_id = self.calls
        for attempt in range(1, 4):
            started = time.monotonic()
            self._log("request_start", call_id=call_id, attempt=attempt, **metadata)
            try:
                return self._stream(payload, call_id, attempt, started, metadata)
            except Exception as error:
                retry = attempt < 3 and _is_transient(error)
                status = _status_code(error)
                self._log(
                    "request_error",
                    call_id=call_id,
                    attempt=attempt,
                    elapsed_seconds=round(time.monotonic() - started, 3),
                    exception_type=type(error).__name__,
                    http_status=status,
                    retry=retry,
                    **metadata,
                )
                if retry:
                    time.sleep(2 ** attempt)
                    continue
                if isinstance(error, NvidiaError):
                    raise
                status_text = f" HTTP {status}" if status is not None else ""
                raise NvidiaError(
                    f"NVIDIA request failed after {attempt} attempt(s): {type(error).__name__}{status_text}."
                ) from None
        raise NvidiaError("NVIDIA request failed.")

    def _stream(self, payload: dict[str, Any], call_id: int, attempt: int, started: float, metadata: dict[str, Any]) -> str:
        pieces: list[str] = []
        finish_reason = None
        with self._client.chat.completions.create(**payload) as stream:
            for chunk in stream:
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                content = getattr(choice.delta, "content", None)
                if content:
                    if not isinstance(content, str):
                        raise NvidiaError("NVIDIA returned a non-text content chunk.")
                    pieces.append(content)
                if choice.finish_reason is not None:
                    finish_reason = choice.finish_reason
        text = "".join(pieces)
        if finish_reason == "length":
            raise NvidiaError("NVIDIA generation reached max_tokens before completing its answer.")
        if not text.strip():
            raise NvidiaError("NVIDIA returned no final answer content.")
        self._log(
            "request_success",
            call_id=call_id,
            attempt=attempt,
            elapsed_seconds=round(time.monotonic() - started, 3),
            content_characters=len(text),
            finish_reason=finish_reason,
            **metadata,
        )
        return text


def format_summary(summary: dict[str, Any]) -> str:
    lines = ["mode        accuracy  correct/total"]
    for mode, block in summary["by_mode"].items():
        accuracy = "n/a" if block["accuracy"] is None else f"{block['accuracy']:.3f}"
        lines.append(f"{mode:<11} {accuracy:>8}  {block['correct']}/{block['total']}")
    if len(lines) == 1:
        lines.append("(no completed dialogues)")
    return "\n".join(lines)


def _split_names(value: str, allowed: dict[str, Any] | tuple[str, ...], label: str) -> list[str]:
    names = [part.strip().lower() for part in value.split(",") if part.strip()]
    if not names:
        raise ValueError(f"Pass at least one {label}.")
    unknown = [name for name in names if name not in allowed]
    if unknown:
        known = ", ".join(allowed if isinstance(allowed, tuple) else allowed)
        raise ValueError(f"Unknown {label}: {', '.join(unknown)}. Known {label}: {known}.")
    return names


def load_selected(datasets: list[str], limit: int) -> dict[str, list[DialogueQuiz]]:
    selected = {}
    for dataset in datasets:
        path = DATASETS[dataset]
        if not path.is_file():
            raise ValueError(f"Missing {dataset} file: {path}")
        dialogues = load_dialogues(path, dataset)
        if limit:
            dialogues = dialogues[:limit]
        selected[dataset] = dialogues
    return selected


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="DialTom (ESC, MI, PFG): score supporter mental-state predictions.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--datasets", default="esc,mi,pfg", help="Comma-separated subset: esc, mi, pfg")
    parser.add_argument("--modes", default="basic,cot,tom_coach,tom_belief", help="Comma-separated agent modes")
    parser.add_argument("--limit", type=int, default=0, help="Maximum dialogues per dataset. 0 means all.")
    parser.add_argument("--resume", action="store_true", help="Skip dialogues that already have a completed result for this model")
    parser.add_argument("--model", default=NVIDIA_MODEL, help="Model name on the NVIDIA integrate endpoint")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--thinking", action="store_true", help="Enable model reasoning. Off by default for short JSON answers.")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "counsel_tom")
    args = parser.parse_args(argv)
    try:
        datasets = _split_names(args.datasets, DATASETS, "datasets")
        modes = _split_names(args.modes, MODES, "modes")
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
            "uv run --no-dev --env-file .env --with openai python eval_dialtom_tom.py",
            file=sys.stderr,
        )
        return 2

    out_dir = args.out_dir.expanduser().resolve()
    pending: list[tuple[str, DialogueQuiz]] = []
    skipped = 0
    for mode in modes:
        for dataset in datasets:
            for dialogue in selected[dataset]:
                path = result_path(out_dir, dialogue, mode)
                existing = read_json(path) if args.resume and path.is_file() else None
                if existing is not None and is_complete_record(existing, args.model, mode, dataset, dialogue.dialogue_id):
                    skipped += 1
                else:
                    pending.append((mode, dialogue))

    planned = sum(planned_calls(dialogue, mode) for mode, dialogue in pending)
    counts = ", ".join(f"{dataset} {len(selected[dataset])}" for dataset in datasets)
    print(f"Model: {args.model}", flush=True)
    print(f"Dialogues: {counts}", flush=True)
    print(f"Pending calls: {planned}. Resume skips: {skipped}.", flush=True)
    if not pending:
        summary = write_summary(out_dir, collect_records(out_dir, args.model), args.model)
        print(format_summary(summary), flush=True)
        print(f"Wrote {out_dir / 'summary.json'}", flush=True)
        return 0

    client = NvidiaClient(
        api_key,
        log_path=out_dir / "calls.jsonl",
        model=args.model,
        max_tokens=args.max_tokens,
        timeout=args.timeout,
        thinking=args.thinking,
    )
    failures = 0
    try:
        for mode, dialogue in pending:
            path = result_path(out_dir, dialogue, mode)
            try:
                record = run_dialogue(client, dialogue, mode)
            except Exception as error:
                failures += 1
                message = redact(f"{type(error).__name__}: {error}", api_key)
                write_json(path.with_name(path.stem + ".error.json"), {
                    "complete": False,
                    "dataset": dialogue.dataset,
                    "dialogue_id": dialogue.dialogue_id,
                    "mode": mode,
                    "model": args.model,
                    "error": message,
                })
                print(f"{dialogue.dataset} {dialogue.dialogue_id} {mode} failed: {message}", file=sys.stderr, flush=True)
                continue
            write_json(path, record)
            error_file = path.with_name(path.stem + ".error.json")
            if error_file.is_file():
                error_file.unlink()
            print(
                f"{dialogue.dataset} {dialogue.dialogue_id} {mode} {record['correct']}/{record['total']}",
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
