#!/usr/bin/env python3
"""Play ToMATo dialogues with two named characters and their gold labels.

Each file is its own set: false belief, first order, and second order.
No model calls and no extra packages. From the repository root:

    python ToMATo_visualizer.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HTML_PATH = Path(__file__).with_name("ToMATo_visualizer.html")
DIMENSIONS = ("belief", "desires", "intentions", "emotions", "knowledge", "trust")

DATASETS = (
    {
        "id": "fb",
        "short": "False belief",
        "name": "ToMATo false belief",
        "blurb": "Second-order false-belief questions",
        "filename": "tomato_fb_tom.json",
    },
    {
        "id": "first",
        "short": "1st order",
        "name": "ToMATo first order",
        "blurb": "What a character feels, wants, knows, or will do",
        "filename": "tomato_first_tom.json",
    },
    {
        "id": "second",
        "short": "2nd order",
        "name": "ToMATo second order",
        "blurb": "What one character thinks another thinks",
        "filename": "tomato_second_tom.json",
    },
)


def _text(value) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    return json.dumps(value, ensure_ascii=False)


def _options(block: dict) -> list[dict]:
    options = block.get("options") if isinstance(block, dict) else None
    if not isinstance(options, dict):
        return []
    rows = [{"letter": str(letter), "text": _text(text)} for letter, text in options.items()]
    rows.sort(key=lambda row: row["letter"])
    return rows


def _states(raw: dict) -> list[dict]:
    keys = [key for key in DIMENSIONS if isinstance(raw.get(key), dict)]
    keys += [key for key, value in raw.items() if key not in keys and isinstance(value, dict) and "correct" in value]
    states = []
    for key in keys:
        block = raw[key]
        if "correct" not in block and "options" not in block:
            continue
        meta = block.get("meta") if isinstance(block.get("meta"), dict) else {}
        false_belief = meta.get("false_belief")
        correct = block.get("correct")
        states.append({
            "dimension": str(key),
            "question": _text(block.get("question")),
            "correct": correct if isinstance(correct, str) else _text(correct),
            "options": _options(block),
            "false_belief": false_belief if isinstance(false_belief, bool) else None,
            "big_five": _text(meta.get("big_five")),
            "q_id": _text(meta.get("q_id")),
        })
    return states


def _tom(raw) -> dict | None:
    if not isinstance(raw, dict):
        return None
    states = _states(raw)
    if not states:
        return None
    order = raw.get("order")
    if isinstance(order, bool) or not isinstance(order, (int, float)):
        order = None
    else:
        order = int(order)
    return {
        "holder": _text(raw.get("holder")),
        "about": _text(raw.get("about")),
        "order": order,
        "states": states,
    }


def _turn(utterance: dict, participants: list[str], phase: str) -> dict | None:
    if not isinstance(utterance, dict):
        return None
    speaker = _text(utterance.get("speaker")).strip() or "Unknown"
    try:
        slot = participants.index(speaker)
    except ValueError:
        slot = 0
    return {
        "id": _text(utterance.get("utt_id")),
        "speaker": speaker,
        "slot": slot,
        "text": _text(utterance.get("text")),
        "phase": phase,
        "tom": _tom(utterance.get("tom")),
    }


def _dialogue_key(dialogue: dict):
    digits = "".join(ch for ch in dialogue["id"] if ch.isdigit())
    return (int(digits) if digits else 0, dialogue["id"])


def load_dialogues(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, list):
        raise ValueError(f"{path.name} is not a list of dialogues")
    dialogues = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        participants = [_text(name).strip() for name in (item.get("participants") or []) if _text(name).strip()]
        if len(participants) < 2:
            participants = (participants + ["Left", "Right"])[:2]
        meta = item.get("meta") if isinstance(item.get("meta"), dict) else {}
        turns = []
        for utterance in item.get("utterances") or []:
            turn = _turn(utterance, participants, "dialogue")
            if turn:
                turns.append(turn)
        for utterance in item.get("continuation") or []:
            turn = _turn(utterance, participants, "continuation")
            if turn:
                turns.append(turn)
        if not turns:
            continue
        dialogues.append({
            "id": _text(item.get("dialogue_id")) or f"tomato_{len(dialogues) + 1:04d}",
            "participants": participants[:2],
            "environment": _text(meta.get("sotopia_environment")),
            "turns": turns,
        })
    dialogues.sort(key=_dialogue_key)
    return dialogues


def build_sets(paths: dict[str, Path]) -> tuple[list[dict], dict[str, bytes], list[str]]:
    catalog = []
    payloads = {}
    warnings = []
    for spec in DATASETS:
        path = paths[spec["id"]]
        if not path.is_file():
            warnings.append(f"Missing {spec['short']} file: {path}")
            continue
        try:
            dialogues = load_dialogues(path)
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
            warnings.append(f"Could not read {spec['short']}: {exc}")
            continue
        if not dialogues:
            warnings.append(f"{spec['short']} has no readable dialogues.")
            continue
        labels = sum(1 for dialogue in dialogues for turn in dialogue["turns"] if turn["tom"])
        entry = {
            "id": spec["id"],
            "short": spec["short"],
            "name": spec["name"],
            "blurb": spec["blurb"],
            "file": path.name,
            "count": len(dialogues),
            "labels": labels,
        }
        catalog.append(entry)
        payloads[spec["id"]] = json.dumps({"dataset": {**entry, "dialogues": dialogues}}, ensure_ascii=False).encode("utf-8")
    return catalog, payloads, warnings


def render_page() -> bytes:
    if not HTML_PATH.is_file():
        raise FileNotFoundError(f"Viewer page is missing: {HTML_PATH}")
    return HTML_PATH.read_bytes()


def main() -> int:
    import argparse
    import sys
    import threading
    import webbrowser
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import parse_qs, urlparse

    parser = argparse.ArgumentParser(
        description="Watch ToMATo dialogues as a two-character conversation, with ground-truth theory of mind.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--port", type=int, default=8506, help="Local port")
    parser.add_argument("--no-open", action="store_true", help="Do not open a browser")
    parser.add_argument("--fb", type=Path, default=ROOT / "data" / "tomato_fb_tom.json", help="False-belief file")
    parser.add_argument("--first", type=Path, default=ROOT / "data" / "tomato_first_tom.json", help="First-order file")
    parser.add_argument("--second", type=Path, default=ROOT / "data" / "tomato_second_tom.json", help="Second-order file")
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")

    paths = {
        "fb": args.fb.expanduser().resolve(),
        "first": args.first.expanduser().resolve(),
        "second": args.second.expanduser().resolve(),
    }
    catalog, payloads, warnings = build_sets(paths)
    if not catalog:
        print("No ToMATo dialogues to show.", file=sys.stderr)
        for warning in warnings:
            print(f"  {warning}", file=sys.stderr)
        return 2
    for entry in catalog:
        print(f"{entry['short']:<12} {entry['count']:>4} dialogues · {entry['labels']:>4} labels · {entry['file']}", flush=True)
    for warning in warnings:
        print(f"Note: {warning}", flush=True)

    catalog_body = json.dumps({"datasets": catalog, "warnings": warnings}, ensure_ascii=False).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            parsed = urlparse(self.path)
            path = parsed.path
            if path == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
                return
            if path == "/api/catalog":
                body, content_type = catalog_body, "application/json; charset=utf-8"
            elif path == "/api/data":
                dataset_id = (parse_qs(parsed.query).get("id") or [""])[0]
                body = payloads.get(dataset_id)
                if body is None:
                    self.send_error(404, "Unknown dataset")
                    return
                content_type = "application/json; charset=utf-8"
            elif path in ("/", "/index.html"):
                try:
                    body = render_page()
                except OSError:
                    self.send_error(500, "Viewer page is missing.")
                    return
                content_type = "text/html; charset=utf-8"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, format, *values):
            return

    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    except OSError as exc:
        print(f"Could not start the viewer: {exc}", file=sys.stderr)
        print("Try another port, for example: python ToMATo_visualizer.py --port 8507", file=sys.stderr)
        return 2
    server.daemon_threads = True
    address = f"http://127.0.0.1:{server.server_port}"
    print(f"Open {address}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)
    if not args.no_open:
        opener = threading.Timer(0.35, lambda: webbrowser.open(address))
        opener.daemon = True
        opener.start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nViewer stopped.", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
