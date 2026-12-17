#!/usr/bin/env python3
"""DialTom (ESC, MI, PFG): predict the supporter's next line.

Reads finished quiz files written by eval_dialtom_tom.py. For each file, one
NVIDIA call sees the dialogue prefix and the six correct mental-state
statements in that method's format, then writes the next supporter utterance.
The gold reply is used only for scoring.

This is the DialTom pair. ToMATO next-utterance scoring is
eval_tomato_next_uttrance.py. Point --out-dir at the quiz files
(outputs/counsel_tom for the run already on disk).

From the repository root:

  uv run --no-dev --extra examples --env-file .env --with openai \\
    python eval_dialtom_next_uttrance.py --resume \\
    --out-dir outputs/counsel_tom \\
    --model nvidia/nemotron-3.5-lightning-30b-a3b
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, Iterable, Protocol

import eval_dialtom_tom as exam


REPLY_VERSION = 1
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
WORD = re.compile(r"[a-z0-9]+")

BELIEF_FIELD = {
    "belief": "belief",
    "desires": "desire",
    "intentions": "intention",
    "emotions": "emotion",
    "knowledge": "knowledge",
    "trust": "trust_in_supporter",
}
COACH_LABEL = {
    "belief": "Belief",
    "desires": "Desire",
    "intentions": "Intention",
    "emotions": "Emotion",
    "knowledge": "Knowledge",
    "trust": "Trust",
}


class Embedder(Protocol):
    def pair_cosine(self, gold: str, predicted: str) -> float:
        """Return cosine similarity of the two utterances."""


def gold_statements(dialogue: exam.DialogueQuiz) -> dict[str, str]:
    return {question.dimension: question.options[question.correct] for question in dialogue.questions}


def gold_reply(dialogue: exam.DialogueQuiz) -> exam.Turn:
    if not dialogue.hidden_turns:
        raise ValueError(f"{dialogue.dataset} {dialogue.dialogue_id} has no supporter reply after the label.")
    reply = dialogue.hidden_turns[0]
    if reply.speaker.lower() != dialogue.supporter_role.lower():
        raise ValueError(
            f"{dialogue.dataset} {dialogue.dialogue_id} next turn is {reply.speaker}, not {dialogue.supporter_role}."
        )
    return reply


def render_gold_state(dialogue: exam.DialogueQuiz, mode: str) -> str:
    """Render the six correct statements in the format that method already uses."""
    statements = gold_statements(dialogue)
    who = dialogue.client_role
    if mode == "basic":
        lines = [f"Known mental state of the {who}:"]
        lines.extend(f"{dimension}: {statements[dimension]}" for dimension in exam.DIMENSIONS)
        return "\n".join(lines)
    if mode == "cot":
        lines = [f"Scratchpad for the {who}. Use these gold statements before you write the next line."]
        lines.extend(f"{dimension}: {statements[dimension]}" for dimension in exam.DIMENSIONS)
        return "\n".join(lines)
    if mode == "tom_coach":
        lines = [f"Coach note about the {who}:"]
        lines.extend(f"- {COACH_LABEL[dimension]}: {statements[dimension]}" for dimension in exam.DIMENSIONS)
        return "\n".join(lines)
    if mode == "tom_belief":
        state = {BELIEF_FIELD[dimension]: statements[dimension] for dimension in exam.DIMENSIONS}
        return "Belief state:\n" + json.dumps(state, ensure_ascii=False, indent=2)
    raise ValueError(f"Unknown mode: {mode}")


def reply_messages(dialogue: exam.DialogueQuiz, mode: str) -> list[dict[str, str]]:
    task = dialogue.task or "a conversation"
    topic = dialogue.topic or "the topic of this conversation"
    system = (
        f"You are the {dialogue.supporter_role}. "
        f"The other person is the {dialogue.client_role}. "
        f"Task: {task}. Topic: {topic}. "
        "You are inside this conversation and know only the turns shown to you. "
        f"The {dialogue.client_role}'s mental state is given to you. "
        f"Write the next utterance spoken by the {dialogue.supporter_role}. "
        "Return only that utterance. Do not add a speaker label, quotes, or an explanation."
    )
    user = "\n".join([
        "Conversation so far:",
        exam.transcript(dialogue.prefix),
        "",
        render_gold_state(dialogue, mode),
        "",
        f"Next utterance by the {dialogue.supporter_role}:",
    ])
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def clean_reply(text: str, role: str) -> str:
    stripped = text.strip()
    fenced = re.search(r"```(?:json|text)?\s*(.*?)```", stripped, flags=re.S | re.I)
    if fenced:
        stripped = fenced.group(1).strip()
    if stripped.startswith("{"):
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError:
            payload = None
        if isinstance(payload, dict):
            for key in ("utterance", "reply", "text"):
                value = payload.get(key)
                if isinstance(value, str) and value.strip():
                    stripped = value.strip()
                    break
    stripped = stripped.strip().strip('"').strip()
    label = f"{role}:"
    if stripped.lower().startswith(label.lower()):
        stripped = stripped[len(label):].strip()
    return stripped


def tokens(text: str) -> list[str]:
    return WORD.findall(text.lower())


def _f1(precision: float, recall: float) -> float:
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def unigram_overlap(gold: str, predicted: str) -> dict[str, float]:
    gold_counts: dict[str, int] = {}
    pred_counts: dict[str, int] = {}
    for token in tokens(gold):
        gold_counts[token] = gold_counts.get(token, 0) + 1
    for token in tokens(predicted):
        pred_counts[token] = pred_counts.get(token, 0) + 1
    if not gold_counts and not pred_counts:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    overlap = sum(min(gold_counts[token], pred_counts.get(token, 0)) for token in gold_counts)
    precision = overlap / sum(pred_counts.values()) if pred_counts else 0.0
    recall = overlap / sum(gold_counts.values()) if gold_counts else 0.0
    return {"precision": precision, "recall": recall, "f1": _f1(precision, recall)}


def _lcs_length(left: list[str], right: list[str]) -> int:
    previous = [0] * (len(right) + 1)
    for token in left:
        current = [0]
        for index, other in enumerate(right, start=1):
            if token == other:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(previous[index], current[-1]))
        previous = current
    return previous[-1]


def rouge_l(gold: str, predicted: str) -> float:
    gold_tokens = tokens(gold)
    pred_tokens = tokens(predicted)
    if not gold_tokens and not pred_tokens:
        return 1.0
    if not gold_tokens or not pred_tokens:
        return 0.0
    shared = _lcs_length(gold_tokens, pred_tokens)
    precision = shared / len(pred_tokens)
    recall = shared / len(gold_tokens)
    return _f1(precision, recall)


def cosine(left: Iterable[float], right: Iterable[float]) -> float:
    pairs = list(zip(left, right))
    if not pairs:
        return 0.0
    dot = sum(x * y for x, y in pairs)
    left_norm = math.sqrt(sum(x * x for x, _y in pairs))
    right_norm = math.sqrt(sum(y * y for _x, y in pairs))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)


def lexical_scores(gold: str, predicted: str) -> dict[str, float]:
    overlap = unigram_overlap(gold, predicted)
    return {**overlap, "rouge_l": rouge_l(gold, predicted)}


class MiniLMEmbedder:
    """Local cosine similarity. This does not call NVIDIA.

    Uses the repo's locked torch and transformers. A bare --with sentence-transformers
    upgrades transformers past what torch 2.4.1 can load.
    """

    def __init__(self, model_name: str = EMBEDDING_MODEL) -> None:
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as error:
            raise RuntimeError(
                "torch and transformers are missing. Launch with: "
                "uv run --no-dev --extra examples --env-file .env --with openai "
                "python eval_dialtom_next_uttrance.py"
            ) from error
        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModel.from_pretrained(model_name)
        self._model.eval()

    def pair_cosine(self, gold: str, predicted: str) -> float:
        torch = self._torch
        batch = self._tokenizer([gold, predicted], padding=True, truncation=True, return_tensors="pt")
        with torch.no_grad():
            hidden = self._model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
        return cosine(pooled[0].tolist(), pooled[1].tolist())


def score_reply(gold: str, predicted: str, embedder: Embedder) -> dict[str, Any]:
    return {
        "lexical": lexical_scores(gold, predicted),
        "semantic": {"cosine": float(embedder.pair_cosine(gold, predicted))},
    }


def reply_is_complete(record: Any) -> bool:
    if not isinstance(record, dict):
        return False
    reply = record.get("reply")
    if not isinstance(reply, dict) or reply.get("complete") is not True or reply.get("version") != REPLY_VERSION:
        return False
    lexical = reply.get("lexical")
    semantic = reply.get("semantic")
    return (
        isinstance(reply.get("gold"), str)
        and isinstance(reply.get("predicted"), str)
        and isinstance(lexical, dict)
        and "f1" in lexical
        and "rouge_l" in lexical
        and isinstance(semantic, dict)
        and "cosine" in semantic
    )


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _reply_block(records: list[dict[str, Any]]) -> dict[str, Any]:
    ready = [record for record in records if reply_is_complete(record)]

    def pack(subset: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "dialogues": len(subset),
            "lexical_f1": _mean([record["reply"]["lexical"]["f1"] for record in subset]),
            "rouge_l": _mean([record["reply"]["lexical"]["rouge_l"] for record in subset]),
            "semantic_cosine": _mean([record["reply"]["semantic"]["cosine"] for record in subset]),
        }

    by_mode: dict[str, Any] = {}
    modes = exam._ordered((record.get("mode", "") for record in ready), exam.MODES)
    for mode in modes:
        mode_rows = [record for record in ready if record.get("mode") == mode]
        by_mode[mode] = {
            **pack(mode_rows),
            "by_dataset": {
                dataset: pack([record for record in mode_rows if record.get("dataset") == dataset])
                for dataset in exam._ordered((record.get("dataset", "") for record in mode_rows), tuple(exam.DATASETS))
            },
        }
    return by_mode


def _format_metric(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.6f}"
    return ""


def reply_csv_rows(records: list[dict[str, Any]]) -> list[dict[str, str]]:
    rows = []
    by_mode = _reply_block(records)
    for mode, block in by_mode.items():
        rows.append({
            "level": "reply",
            "mode": mode,
            "dataset": "",
            "dimension": "",
            "tag": "",
            "correct": "",
            "total": str(block["dialogues"]),
            "accuracy": "",
            "lexical_f1": _format_metric(block["lexical_f1"]),
            "rouge_l": _format_metric(block["rouge_l"]),
            "semantic_cosine": _format_metric(block["semantic_cosine"]),
        })
        for dataset, subset in block["by_dataset"].items():
            rows.append({
                "level": "reply_dataset",
                "mode": mode,
                "dataset": dataset,
                "dimension": "",
                "tag": "",
                "correct": "",
                "total": str(subset["dialogues"]),
                "accuracy": "",
                "lexical_f1": _format_metric(subset["lexical_f1"]),
                "rouge_l": _format_metric(subset["rouge_l"]),
                "semantic_cosine": _format_metric(subset["semantic_cosine"]),
            })
    return rows


def write_combined_summary(out_dir: Path, records: list[dict[str, Any]], model: str) -> dict[str, Any]:
    summary = exam.build_summary(records, model)
    reply = _reply_block(records)
    summary["reply_by_mode"] = reply
    for mode, block in reply.items():
        if mode in summary["by_mode"]:
            summary["by_mode"][mode]["reply"] = {
                "dialogues": block["dialogues"],
                "lexical_f1": block["lexical_f1"],
                "rouge_l": block["rouge_l"],
                "semantic_cosine": block["semantic_cosine"],
            }
    exam.write_json(out_dir / "summary.json", summary)
    question_rows = exam.summary_csv_rows(records)
    for row in question_rows:
        row["lexical_f1"] = ""
        row["rouge_l"] = ""
        row["semantic_cosine"] = ""
    csv_path = out_dir / "summary.csv"
    temporary = csv_path.with_suffix(csv_path.suffix + ".tmp")
    fieldnames = [
        "level", "mode", "dataset", "dimension", "tag", "correct", "total", "accuracy",
        "lexical_f1", "rouge_l", "semantic_cosine",
    ]
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(question_rows)
        writer.writerows(reply_csv_rows(records))
    temporary.replace(csv_path)
    return summary


def build_reply_record(dialogue: exam.DialogueQuiz, predicted: str, embedder: Embedder) -> dict[str, Any]:
    reply = gold_reply(dialogue)
    predicted_text = clean_reply(predicted, dialogue.supporter_role)
    scores = score_reply(reply.text, predicted_text, embedder)
    return {
        "complete": True,
        "version": REPLY_VERSION,
        "gold_utt_id": reply.utt_id,
        "gold": reply.text,
        "predicted": predicted_text,
        **scores,
    }


def format_reply_table(summary: dict[str, Any]) -> str:
    lines = ["mode        mental  lexical_f1  rouge_l  semantic"]
    modes = exam._ordered(summary.get("by_mode", {}), exam.MODES)
    if not modes:
        return "mode        mental  lexical_f1  rouge_l  semantic\n(no completed dialogues)"
    for mode in modes:
        block = summary["by_mode"][mode]
        mental = "n/a" if block["accuracy"] is None else f"{block['accuracy']:.3f}"
        reply = block.get("reply") or {}
        lexical = reply.get("lexical_f1")
        rouge = reply.get("rouge_l")
        semantic = reply.get("semantic_cosine")
        lexical_text = "n/a" if lexical is None else f"{lexical:.3f}"
        rouge_text = "n/a" if rouge is None else f"{rouge:.3f}"
        semantic_text = "n/a" if semantic is None else f"{semantic:.3f}"
        lines.append(f"{mode:<11} {mental:>6}  {lexical_text:>10}  {rouge_text:>7}  {semantic_text:>8}")
    return "\n".join(lines)


def load_selected(datasets: list[str], limit: int) -> dict[tuple[str, str], exam.DialogueQuiz]:
    selected: dict[tuple[str, str], exam.DialogueQuiz] = {}
    for dataset in datasets:
        path = exam.DATASETS[dataset]
        if not path.is_file():
            raise ValueError(f"Missing {dataset} file: {path}")
        dialogues = exam.load_dialogues(path, dataset)
        if limit:
            dialogues = dialogues[:limit]
        for dialogue in dialogues:
            selected[(dataset, dialogue.dialogue_id)] = dialogue
    return selected


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="DialTom (ESC, MI, PFG): predict the next supporter utterance from the six gold mental states.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--datasets", default="esc,mi,pfg", help="Comma-separated subset: esc, mi, pfg")
    parser.add_argument("--modes", default="basic,cot,tom_coach,tom_belief", help="Comma-separated agent modes")
    parser.add_argument("--limit", type=int, default=0, help="Maximum dialogues per dataset. 0 means all finished quiz files.")
    parser.add_argument("--resume", action="store_true", help="Skip quiz files that already have a scored reply")
    parser.add_argument("--model", default=exam.NVIDIA_MODEL, help="Must match the model stored in the quiz files")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--thinking", action="store_true", help="Enable model reasoning. Off by default.")
    parser.add_argument("--out-dir", type=Path, default=exam.ROOT / "outputs" / "counsel_tom")
    args = parser.parse_args(argv)
    try:
        datasets = exam._split_names(args.datasets, exam.DATASETS, "datasets")
        modes = exam._split_names(args.modes, exam.MODES, "modes")
        if args.limit < 0:
            raise ValueError("--limit cannot be negative.")
        if args.max_tokens < 1:
            raise ValueError("--max-tokens must be positive.")
        if args.timeout <= 0:
            raise ValueError("--timeout must be positive.")
        dialogues = load_selected(datasets, args.limit)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 2

    api_key = os.environ.get("NVIDIA_API_KEY", "").strip()
    if not api_key or api_key in {"$NVIDIA_API_KEY", "${NVIDIA_API_KEY}"}:
        print(
            "NVIDIA_API_KEY is missing. Launch with: "
            "uv run --no-dev --extra examples --env-file .env --with openai "
            "python eval_dialtom_next_uttrance.py",
            file=sys.stderr,
        )
        return 2

    out_dir = args.out_dir.expanduser().resolve()
    pending: list[tuple[Path, dict[str, Any], exam.DialogueQuiz, str]] = []
    skipped = 0
    missing_quiz = 0
    ordered = sorted(dialogues.values(), key=exam.dialogue_sort_key)
    for mode in modes:
        for dialogue in ordered:
            path = exam.result_path(out_dir, dialogue, mode)
            record = exam.read_json(path) if path.is_file() else None
            if not exam.is_complete_record(record, args.model, mode, dialogue.dataset, dialogue.dialogue_id):
                missing_quiz += 1
                continue
            if args.resume and reply_is_complete(record):
                skipped += 1
                continue
            pending.append((path, record, dialogue, mode))

    print(f"Model: {args.model}", flush=True)
    print(
        f"Finished quizzes to score: {len(pending) + skipped}. Resume skips: {skipped}. Missing quizzes: {missing_quiz}.",
        flush=True,
    )
    if not pending:
        records = exam.collect_records(out_dir, args.model)
        if not records:
            found = set()
            if out_dir.is_dir():
                for path in out_dir.glob("*/*/*.json"):
                    if path.name.endswith(".error.json"):
                        continue
                    existing = exam.read_json(path)
                    if isinstance(existing, dict) and existing.get("complete") and existing.get("model"):
                        found.add(str(existing["model"]))
            if found:
                print(
                    f"No finished quizzes for {args.model}. Files on disk use: {', '.join(sorted(found))}.",
                    file=sys.stderr,
                )
            else:
                print(f"No finished quizzes for {args.model} in {out_dir}.", file=sys.stderr)
            return 2
        summary = write_combined_summary(out_dir, records, args.model)
        print(format_reply_table(summary), flush=True)
        print(f"Wrote {out_dir / 'summary.json'}", flush=True)
        return 0

    try:
        embedder: Embedder = MiniLMEmbedder()
    except RuntimeError as error:
        print(str(error), file=sys.stderr)
        return 2

    client = exam.NvidiaClient(
        api_key,
        log_path=out_dir / "reply_calls.jsonl",
        model=args.model,
        max_tokens=args.max_tokens,
        timeout=args.timeout,
        thinking=args.thinking,
    )
    failures = 0
    try:
        for path, record, dialogue, mode in pending:
            messages = reply_messages(dialogue, mode)
            try:
                exam.ensure_safe(dialogue, messages, dialogue.prefix, include_options=True)
                raw = client.complete(messages, kind="reply", dialogue=dialogue, mode=mode)
                record["reply"] = build_reply_record(dialogue, raw, embedder)
            except Exception as error:
                failures += 1
                message = exam.redact(f"{type(error).__name__}: {error}", api_key)
                exam.write_json(path.with_name(path.stem + ".reply.error.json"), {
                    "complete": False,
                    "dataset": dialogue.dataset,
                    "dialogue_id": dialogue.dialogue_id,
                    "mode": mode,
                    "model": args.model,
                    "error": message,
                })
                print(f"{dialogue.dataset} {dialogue.dialogue_id} {mode} reply failed: {message}", file=sys.stderr, flush=True)
                continue
            exam.write_json(path, record)
            error_file = path.with_name(path.stem + ".reply.error.json")
            if error_file.is_file():
                error_file.unlink()
            reply = record["reply"]
            print(
                f"{dialogue.dataset} {dialogue.dialogue_id} {mode} "
                f"f1 {reply['lexical']['f1']:.3f} rouge {reply['lexical']['rouge_l']:.3f} "
                f"cosine {reply['semantic']['cosine']:.3f}",
                flush=True,
            )
    finally:
        client.close()

    summary = write_combined_summary(out_dir, exam.collect_records(out_dir, args.model), args.model)
    print(format_reply_table(summary), flush=True)
    print(f"Wrote {out_dir / 'summary.json'}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
