#!/usr/bin/env python3
"""Play ESC, MI, and PFG client/supporter dialogues with two avatars.

Ground-truth theory-of-mind labels are shown on the turn that carries them.
No model calls and no extra packages. From the repository root:

    python DialTom_visualizer.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HTML_PATH = Path(__file__).with_name("DialTom_visualizer.html")
DIMENSIONS = ("belief", "desires", "intentions", "emotions", "knowledge", "trust")
CLIENT_ROLES = {"seeker", "client", "persuadee"}

DATASETS = (
    {
        "id": "esc",
        "short": "ESC",
        "name": "Emotional support",
        "blurb": "Seeker talks with a supporter",
        "filename": "esc_tom.json",
    },
    {
        "id": "mi",
        "short": "MI",
        "name": "Motivational interviewing",
        "blurb": "Client talks with a counselor",
        "filename": "mi_tom.json",
    },
    {
        "id": "pfg",
        "short": "PFG",
        "name": "Persuasion for good",
        "blurb": "Persuadee talks with a persuader",
        "filename": "pfg_tom.json",
    },
)


def clean_topic(topic: str) -> str:
    text = " ".join(str(topic or "").split())
    while text.lower().startswith("on "):
        text = text[3:].strip()
    if not text:
        return "Untitled conversation"
    return text[0].upper() + text[1:]


def side_for(role: str) -> str:
    return "client" if str(role or "").strip().lower() in CLIENT_ROLES else "supporter"


def _options(block: dict) -> list[dict]:
    options = block.get("options") if isinstance(block, dict) else None
    if not isinstance(options, dict):
        return []
    rows = []
    for letter, text in options.items():
        rows.append({"letter": str(letter), "text": text if isinstance(text, str) else json.dumps(text, ensure_ascii=False)})
    rows.sort(key=lambda row: row["letter"])
    return rows


def _counterfactuals(raw) -> list[dict]:
    if not isinstance(raw, dict):
        return []
    blocks = []
    ordered = [key for key in DIMENSIONS if key in raw] + [key for key in raw if key not in DIMENSIONS]
    for key in ordered:
        body = raw[key]
        if not isinstance(body, dict):
            continue
        rows = []
        dims = [dim for dim in DIMENSIONS if dim in body] + [dim for dim in body if dim not in DIMENSIONS]
        for dim in dims:
            value = body[dim]
            rows.append({
                "dimension": str(dim),
                "text": value if isinstance(value, str) else json.dumps(value, ensure_ascii=False),
            })
        if rows:
            blocks.append({"dimension": str(key), "states": rows})
    return blocks


def _tom(raw, probed: set[str], prospective: set[str]):
    if not isinstance(raw, dict):
        return None
    states = []
    for dim in DIMENSIONS:
        block = raw.get(dim)
        if not isinstance(block, dict):
            continue
        if dim in probed:
            kind = "probed"
        elif dim in prospective:
            kind = "prospective"
        else:
            kind = "annotated"
        correct = block.get("correct")
        states.append({
            "dimension": dim,
            "correct": correct if isinstance(correct, str) else ("" if correct is None else str(correct)),
            "kind": kind,
            "options": _options(block),
        })
    if not states:
        return None
    about = raw.get("about")
    return {
        "about": about if isinstance(about, str) else "",
        "states": states,
        "counterfactuals": _counterfactuals(raw.get("counterfactuals")),
    }


def _turn(utterance: dict, phase: str, probed: set[str], prospective: set[str]) -> dict | None:
    if not isinstance(utterance, dict):
        return None
    speaker = str(utterance.get("speaker") or "Unknown").strip() or "Unknown"
    text = utterance.get("text")
    return {
        "id": str(utterance.get("utt_id") or ""),
        "speaker": speaker,
        "side": side_for(speaker),
        "text": text if isinstance(text, str) else "",
        "phase": phase,
        "tom": _tom(utterance.get("tom"), probed, prospective),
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
        meta = item.get("meta") if isinstance(item.get("meta"), dict) else {}
        probed = {str(value).strip().lower() for value in (meta.get("probed_states") or [])}
        prospective = {str(value).strip().lower() for value in (meta.get("prospective_probed_states") or [])}
        participants = [str(role) for role in (item.get("participants") or []) if str(role).strip()]
        roles = {"client": "", "supporter": ""}
        for role in participants:
            roles[side_for(role)] = role
        turns = []
        for utterance in item.get("utterances") or []:
            turn = _turn(utterance, "dialogue", probed, prospective)
            if turn:
                turns.append(turn)
        for utterance in item.get("continuation") or []:
            turn = _turn(utterance, "continuation", probed, prospective)
            if turn:
                turns.append(turn)
        if not turns:
            continue
        dialogues.append({
            "id": str(item.get("dialogue_id") or f"d{len(dialogues) + 1:03d}"),
            "topic": clean_topic(meta.get("topic") or ""),
            "task": str(meta.get("task") or "").strip(),
            "roles": roles,
            "probed": [str(value) for value in (meta.get("probed_states") or [])],
            "prospective": [str(value) for value in (meta.get("prospective_probed_states") or [])],
            "turns": turns,
        })
    dialogues.sort(key=_dialogue_key)
    return dialogues


def build_payload(paths: dict[str, Path]) -> dict:
    datasets = []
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
        datasets.append({
            "id": spec["id"],
            "short": spec["short"],
            "name": spec["name"],
            "blurb": spec["blurb"],
            "file": path.name,
            "dialogues": dialogues,
        })
    return {"datasets": datasets, "warnings": warnings}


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

    parser = argparse.ArgumentParser(
        description="Watch ESC, MI, and PFG dialogues as an avatar conversation, with ground-truth theory of mind.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--port", type=int, default=8505, help="Local port")
    parser.add_argument("--no-open", action="store_true", help="Do not open a browser")
    parser.add_argument("--esc", type=Path, default=ROOT / "data" / "esc_tom.json", help="ESC dialogue file")
    parser.add_argument("--mi", type=Path, default=ROOT / "data" / "mi_tom.json", help="MI dialogue file")
    parser.add_argument("--pfg", type=Path, default=ROOT / "data" / "pfg_tom.json", help="PFG dialogue file")
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")

    paths = {
        "esc": args.esc.expanduser().resolve(),
        "mi": args.mi.expanduser().resolve(),
        "pfg": args.pfg.expanduser().resolve(),
    }
    payload = build_payload(paths)
    if not payload["datasets"]:
        print("No dialogues to show.", file=sys.stderr)
        for warning in payload["warnings"]:
            print(f"  {warning}", file=sys.stderr)
        return 2
    for dataset in payload["datasets"]:
        gold = sum(1 for dialogue in dataset["dialogues"] for turn in dialogue["turns"] if turn["tom"])
        print(f"{dataset['short']:<4} {len(dataset['dialogues']):>3} dialogues · ground truth on {gold} turns · {dataset['file']}", flush=True)
    for warning in payload["warnings"]:
        print(f"Note: {warning}", flush=True)

    body_json = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
                return
            if path == "/api/data":
                body = body_json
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
        print("Try another port, for example: python DialTom_visualizer.py --port 8506", file=sys.stderr)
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
