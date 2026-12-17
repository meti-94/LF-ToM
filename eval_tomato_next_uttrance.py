#!/usr/bin/env python3
"""ToMATO: predict the addressee's next line from the gold mental state.

Reads finished quiz files written by eval_tomato_tom.py. For each labeled turn
that has a following utterance, one NVIDIA call sees the dialogue prefix and
the correct mental-state statement in that method's format, then writes the
addressee's next line. The gold reply is used only for scoring.

Turns at the end of a dialogue have a quiz score and no reply score.
DialTom (ESC, MI, PFG) next-utterance scoring is eval_dialtom_next_uttrance.py.

From the repository root:

  uv run --no-dev --extra examples --env-file .env --with openai \\
    python eval_tomato_next_uttrance.py --resume \\
    --out-dir outputs/tomato \\
    --model nvidia/nemotron-3.5-lightning-30b-a3b
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

import eval_dialtom_next_uttrance as overlap
import eval_dialtom_tom as dialtom
import eval_tomato_tom as tomato


REPLY_VERSION = 1


def gold_statement(item: tomato.TomatoQuestion) -> str:
    return item.options[item.correct]


def render_gold_state(item: tomato.TomatoQuestion, mode: str) -> str:
    """Render the one correct statement in the format that method already uses."""
    statement = gold_statement(item)
    who = item.speaker
    if mode == "basic":
        return f"Known mental state of {who}:\n{item.question_text}\n{statement}"
    if mode == "cot":
        return (
            f"Scratchpad for {who}. Use this gold statement before you write the next line.\n"
            f"{item.question_text}\n{statement}"
        )
    if mode == "tom_coach":
        label = tomato.FIELD_LABEL.get(item.dimension, item.dimension)
        return f"Coach note about {who}:\n{item.question_text}\n- {label}: {statement}"
    if mode == "tom_belief":
        state = {field: "Not given for this question." for field in tomato.BELIEF_FIELDS}
        state[tomato.field_for(item.dimension)] = statement
        return f"Belief state of {who}:\n{item.question_text}\n" + json.dumps(state, ensure_ascii=False, indent=2)
    raise ValueError(f"Unknown mode: {mode}")


def reply_messages(item: tomato.TomatoQuestion, mode: str) -> list[dict[str, str]]:
    if item.gold_reply is None:
        raise ValueError(f"{item.dataset} {item.item_id} has no following utterance.")
    system = (
        f"You are {item.listener}. "
        f"The other person is {item.speaker}. "
        "You are inside this conversation and know only the turns shown to you. "
        f"{item.speaker}'s mental state is given to you. "
        f"Write the next utterance spoken by {item.listener}. "
        "Return only that utterance. Do not add a speaker label, quotes, or an explanation."
    )
    user = "\n".join([
        "Conversation so far:",
        dialtom.transcript(item.prefix),
        "",
        render_gold_state(item, mode),
        "",
        f"Next utterance by {item.listener}:",
    ])
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def ensure_reply_prompt(item: tomato.TomatoQuestion, messages: list[dict[str, str]]) -> None:
    """Hide the gold reply, later turns, personality notes, and the other choices."""
    dialtom.ensure_safe(item, messages, item.prefix, include_options=False)
    text = dialtom.message_text(messages)
    statement = gold_statement(item)
    escaped = json.dumps(statement, ensure_ascii=False)[1:-1]
    if statement not in text and escaped not in text:
        raise dialtom.NvidiaError("Reply prompt is missing the gold mental-state statement.")
    visible = dialtom.transcript(item.prefix)
    for letter, option in item.options.items():
        if letter == item.correct or not option:
            continue
        if option in text and option not in visible and option not in statement:
            raise dialtom.NvidiaError("Refusing to send a reply prompt that includes another choice.")


def build_reply_record(item: tomato.TomatoQuestion, predicted: str, embedder: overlap.Embedder) -> dict[str, Any]:
    if item.gold_reply is None:
        raise ValueError(f"{item.dataset} {item.item_id} has no following utterance.")
    predicted_text = overlap.clean_reply(predicted, item.listener)
    scores = overlap.score_reply(item.gold_reply.text, predicted_text, embedder)
    return {
        "complete": True,
        "version": REPLY_VERSION,
        "gold_utt_id": item.gold_reply.utt_id,
        "gold": item.gold_reply.text,
        "predicted": predicted_text,
        **scores,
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


def reply_block(records: list[dict[str, Any]]) -> dict[str, Any]:
    ready = [record for record in records if reply_is_complete(record)]

    def pack(subset: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "questions": len(subset),
            "lexical_f1": _mean([record["reply"]["lexical"]["f1"] for record in subset]),
            "rouge_l": _mean([record["reply"]["lexical"]["rouge_l"] for record in subset]),
            "semantic_cosine": _mean([record["reply"]["semantic"]["cosine"] for record in subset]),
        }

    by_mode: dict[str, Any] = {}
    modes = dialtom._ordered((str(record.get("mode") or "") for record in ready), tomato.MODES)
    for mode in modes:
        mode_rows = [record for record in ready if record.get("mode") == mode]
        by_mode[mode] = {
            **pack(mode_rows),
            "by_dataset": {
                dataset: pack([record for record in mode_rows if record.get("dataset") == dataset])
                for dataset in dialtom._ordered(
                    (str(record.get("dataset") or "") for record in mode_rows),
                    tuple(tomato.DATASETS),
                )
            },
        }
    return by_mode


def _format_metric(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.6f}"
    return ""


def reply_csv_rows(records: list[dict[str, Any]]) -> list[dict[str, str]]:
    rows = []
    grouped = reply_block(records)
    for mode, block in grouped.items():
        rows.append({
            "level": "reply",
            "mode": mode,
            "dataset": "",
            "dimension": "",
            "order": "",
            "false_belief": "",
            "correct": "",
            "total": str(block["questions"]),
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
                "order": "",
                "false_belief": "",
                "correct": "",
                "total": str(subset["questions"]),
                "accuracy": "",
                "lexical_f1": _format_metric(subset["lexical_f1"]),
                "rouge_l": _format_metric(subset["rouge_l"]),
                "semantic_cosine": _format_metric(subset["semantic_cosine"]),
            })
    return rows


def write_combined_summary(out_dir: Path, records: list[dict[str, Any]], model: str) -> dict[str, Any]:
    summary = tomato.build_summary(records, model)
    grouped = reply_block(records)
    summary["reply_by_mode"] = grouped
    summary["no_following_utterance"] = sum(1 for record in records if not record.get("has_gold_reply"))
    for mode, block in grouped.items():
        if mode in summary["by_mode"]:
            summary["by_mode"][mode]["reply"] = {
                "questions": block["questions"],
                "lexical_f1": block["lexical_f1"],
                "rouge_l": block["rouge_l"],
                "semantic_cosine": block["semantic_cosine"],
            }
    dialtom.write_json(out_dir / "summary.json", summary)
    question_rows = tomato.summary_csv_rows(records)
    for row in question_rows:
        row["lexical_f1"] = ""
        row["rouge_l"] = ""
        row["semantic_cosine"] = ""
    csv_path = out_dir / "summary.csv"
    temporary = csv_path.with_suffix(csv_path.suffix + ".tmp")
    fieldnames = [
        "level", "mode", "dataset", "dimension", "order", "false_belief",
        "correct", "total", "accuracy", "lexical_f1", "rouge_l", "semantic_cosine",
    ]
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(question_rows)
        writer.writerows(reply_csv_rows(records))
    temporary.replace(csv_path)
    return summary


def format_reply_table(summary: dict[str, Any]) -> str:
    lines = ["mode        mental  lexical_f1  rouge_l  semantic"]
    modes = dialtom._ordered(summary.get("by_mode", {}), tomato.MODES)
    if not modes:
        return "mode        mental  lexical_f1  rouge_l  semantic\n(no completed questions)"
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
        for dataset, subset in (summary.get("reply_by_mode") or {}).get(mode, {}).get("by_dataset", {}).items():
            mental_subset = block["by_dataset"].get(dataset, {})
            mental_value = mental_subset.get("accuracy")
            mental_text = "n/a" if mental_value is None else f"{mental_value:.3f}"
            lines.append(
                f"  {dataset:<9} {mental_text:>6}  "
                f"{subset['lexical_f1']:.3f}  {subset['rouge_l']:.3f}  {subset['semantic_cosine']:.3f}"
            )
    skipped = summary.get("no_following_utterance")
    if skipped:
        lines.append(f"Questions with no following utterance: {skipped}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="ToMATO (fb, first, second): predict the next utterance from the gold mental state.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--datasets", default="fb,first,second", help="Comma-separated subset: fb, first, second")
    parser.add_argument("--modes", default="basic,cot,tom_coach,tom_belief", help="Comma-separated agent modes")
    parser.add_argument("--limit", type=int, default=0, help="Maximum dialogues per dataset. 0 means all finished quiz files.")
    parser.add_argument("--resume", action="store_true", help="Skip quiz files that already have a scored reply")
    parser.add_argument("--model", default=dialtom.NVIDIA_MODEL, help="Must match the model stored in the quiz files")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--thinking", action="store_true", help="Enable model reasoning. Off by default.")
    parser.add_argument("--out-dir", type=Path, default=tomato.ROOT / "outputs" / "tomato")
    args = parser.parse_args(argv)
    try:
        datasets = dialtom._split_names(args.datasets, tomato.DATASETS, "datasets")
        modes = dialtom._split_names(args.modes, tomato.MODES, "modes")
        if args.limit < 0:
            raise ValueError("--limit cannot be negative.")
        if args.max_tokens < 1:
            raise ValueError("--max-tokens must be positive.")
        if args.timeout <= 0:
            raise ValueError("--timeout must be positive.")
        selected = tomato.load_selected(datasets, args.limit)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 2

    api_key = os.environ.get("NVIDIA_API_KEY", "").strip()
    if not api_key or api_key in {"$NVIDIA_API_KEY", "${NVIDIA_API_KEY}"}:
        print(
            "NVIDIA_API_KEY is missing. Launch with: "
            "uv run --no-dev --extra examples --env-file .env --with openai "
            "python eval_tomato_next_uttrance.py",
            file=sys.stderr,
        )
        return 2

    out_dir = args.out_dir.expanduser().resolve()
    pending: list[tuple[Path, dict[str, Any], tomato.TomatoQuestion, str]] = []
    skipped = 0
    missing_quiz = 0
    no_reply = 0
    ordered = sorted(
        (item for dataset in datasets for item in selected[dataset]),
        key=tomato._sort_key,
    )
    for mode in modes:
        for item in ordered:
            path = tomato.result_path(out_dir, item, mode)
            record = dialtom.read_json(path) if path.is_file() else None
            if not tomato.is_complete_record(record, args.model, mode, item.dataset, item.item_id):
                missing_quiz += 1
                continue
            if item.gold_reply is None:
                no_reply += 1
                continue
            if args.resume and reply_is_complete(record):
                skipped += 1
                continue
            pending.append((path, record, item, mode))

    print(f"Model: {args.model}", flush=True)
    print(
        f"Finished quizzes to score: {len(pending) + skipped}. Resume skips: {skipped}. "
        f"Missing quizzes: {missing_quiz}. No following utterance: {no_reply}.",
        flush=True,
    )
    if not pending:
        records = tomato.collect_records(out_dir, args.model)
        if not records:
            found = set()
            if out_dir.is_dir():
                for path in out_dir.glob("*/*/*.json"):
                    if path.name.endswith(".error.json"):
                        continue
                    existing = dialtom.read_json(path)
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
        embedder: overlap.Embedder = overlap.MiniLMEmbedder()
    except RuntimeError as error:
        print(str(error), file=sys.stderr)
        return 2

    client = dialtom.NvidiaClient(
        api_key,
        log_path=out_dir / "reply_calls.jsonl",
        model=args.model,
        max_tokens=args.max_tokens,
        timeout=args.timeout,
        thinking=args.thinking,
    )
    failures = 0
    try:
        for path, record, item, mode in pending:
            messages = reply_messages(item, mode)
            try:
                ensure_reply_prompt(item, messages)
                raw = client.complete(
                    messages,
                    kind="reply",
                    dialogue=tomato._Logged(item.dataset, item.item_id),
                    mode=mode,
                )
                record["reply"] = build_reply_record(item, raw, embedder)
            except Exception as error:
                failures += 1
                message = dialtom.redact(f"{type(error).__name__}: {error}", api_key)
                dialtom.write_json(path.with_name(path.stem + ".reply.error.json"), {
                    "complete": False,
                    "benchmark": tomato.BENCHMARK,
                    "dataset": item.dataset,
                    "dialogue_id": item.dialogue_id,
                    "utt_id": item.utt_id,
                    "item_id": item.item_id,
                    "mode": mode,
                    "model": args.model,
                    "error": message,
                })
                print(f"{item.dataset} {item.item_id} {mode} reply failed: {message}", file=sys.stderr, flush=True)
                continue
            dialtom.write_json(path, record)
            error_file = path.with_name(path.stem + ".reply.error.json")
            if error_file.is_file():
                error_file.unlink()
            reply = record["reply"]
            print(
                f"{item.dataset} {item.item_id} {mode} "
                f"f1 {reply['lexical']['f1']:.3f} rouge {reply['lexical']['rouge_l']:.3f} "
                f"cosine {reply['semantic']['cosine']:.3f}",
                flush=True,
            )
    finally:
        client.close()

    summary = write_combined_summary(out_dir, tomato.collect_records(out_dir, args.model), args.model)
    print(format_reply_table(summary), flush=True)
    print(f"Wrote {out_dir / 'summary.json'}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
