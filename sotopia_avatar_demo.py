#!/usr/bin/env python3
"""Standard-library reader for saved SOTOPIA-ToM avatar replays.

Only known result files are read. No API clients, environment files, prompts,
execution logs, or API-call logs are loaded. Paths are confined to the selected
dataset tree, and only relative source labels are returned to the browser.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from pathlib import Path

MODES = ("basic", "cot", "tom_coach", "tom_belief", "tom", "tom_scratchpad")
METRICS = {"DA": "da", "IA": "ia", "EFF": "eff", "CPV": "cpv", "InfoMgmt": "composite"}
MAX_JSON_BYTES = 8 * 1024 * 1024
MAX_TRANSCRIPT_BYTES = 32 * 1024 * 1024
MAX_EPISODES = 500


def _source_label(path: Path, root: Path) -> str:
    try:
        label = path.relative_to(root).as_posix()
        return label if label != "." else root.name
    except ValueError:
        return path.name


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root)
        return True
    except (ValueError, OSError, RuntimeError):
        return False


def _read_text(path: Path, root: Path, warnings: list[str], limit: int = MAX_JSON_BYTES):
    if not _inside(path, root):
        warnings.append(f"Skipped link outside the results folder: {_source_label(path, root)}")
        return None
    try:
        if not path.is_file():
            return None
        with path.open("rb") as stream:
            data = stream.read(limit + 1)
        if len(data) > limit:
            warnings.append(f"Skipped oversized file: {_source_label(path, root)}")
            return None
        return data.decode("utf-8-sig")
    except (OSError, UnicodeError):
        warnings.append(f"Could not read: {_source_label(path, root)}")
        return None


def _reject_constant(value):
    raise ValueError(f"Nonfinite JSON constant: {value}")


def _read_json(path: Path, root: Path, warnings: list[str]):
    text = _read_text(path, root, warnings)
    if text is None:
        return None
    try:
        return json.loads(text, parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        warnings.append(f"Incomplete or invalid JSON: {_source_label(path, root)}")
        return None


def _number(value):
    if isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def _scalar(value):
    return value if type(value) in (str, int, float) else None


def _text(value):
    if value is None:
        return ""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _actions(case: Path, root: Path, warnings: list[str]) -> list[dict]:
    transcript = _read_text(case / "transcript.jsonl", root, warnings, MAX_TRANSCRIPT_BYTES)
    if transcript is None:
        return []
    actions, malformed, source_action_index = [], 0, 0
    for line_number, line in enumerate(transcript.splitlines(), 1):
        if not line.strip():
            continue
        try:
            event = json.loads(line, parse_constant=_reject_constant)
        except (ValueError, RecursionError):
            malformed += 1
            continue
        if not isinstance(event, dict):
            continue
        if event.get("type") != "agent_action" or event.get("receiver") != "Environment":
            continue
        if event.get("sender") == "Environment":
            continue
        source_action_index += 1
        if event.get("action_type") == "none":
            continue
        recipients = event.get("to")
        if recipients is None:
            recipients = []
        if isinstance(recipients, str):
            recipients = [recipients]
        if not isinstance(recipients, list) or any(not isinstance(name, str) for name in recipients):
            warnings.append(f"Skipped action with unreadable recipients on transcript line {line_number}; inspect the source.")
            continue
        if recipients and not any(name.strip() for name in recipients):
            warnings.append(f"Skipped action with empty recipient names on transcript line {line_number}; inspect the source.")
            continue
        recipients = list(dict.fromkeys(str(name).strip() for name in recipients if str(name).strip()))
        turn = next((_scalar(event[key]) for key in ("turn_number", "turn", "sim_turn") if key in event), None)
        recorded_index = next((_scalar(event[key]) for key in ("action_index", "index") if key in event), None)
        actions.append({
            "index": len(actions) + 1,
            "source_line": line_number,
            "source_action_index": source_action_index,
            "recorded_action_index": recorded_index,
            "turn": turn,
            "sender": str(event.get("sender") or "Unknown").strip(),
            "action_type": str(event.get("action_type") or "speak"),
            "argument": _text(event.get("argument")),
            "to": recipients,
            "channel": "private" if recipients else "public",
        })
    if malformed:
        warnings.append(f"Skipped {malformed} unreadable transcript line(s), including any unfinished final line.")
    return actions


def _metrics(case: Path, root: Path, warnings: list[str]) -> dict:
    documents = {
        label: _read_json(case / "metrics" / f"{filename}.json", root, warnings)
        for label, filename in METRICS.items()
    }
    scores = {}
    for label, document in documents.items():
        value = document.get("scenario_score") if isinstance(document, dict) else None
        scores[label] = _number(value) if type(value) in (int, float) else None
    blank = dict.fromkeys(METRICS)
    errors = _read_text(case / "metrics" / "errors.txt", root, warnings)
    marker = _read_json(case / "driver_completed.json", root, warnings)
    runtime = _read_json(case / "nim_runtime.json", root, warnings)
    nim = runtime.get("nim", {}) if isinstance(runtime, dict) else {}
    model = nim.get("model") if isinstance(nim, dict) else None
    model = model if isinstance(model, str) else None
    is_nim = (case / "nim_calls.jsonl").exists() or runtime is not None

    if errors and errors.strip():
        status, scores = "Evaluation error: inspect metrics/errors.txt", blank
    elif any(value is None for value in scores.values()):
        status, scores = "Metrics pending or unavailable", blank
    elif is_nim and (
        not isinstance(marker, dict)
        or not isinstance(runtime, dict)
        or runtime.get("adapter_completed") is not True
    ):
        status, scores = "Awaiting driver validation", blank
    elif isinstance(marker, dict):
        status = "Completed (driver checked)"
    else:
        status = "Metric files present (no driver completion record)"
    return {"scores": scores, "status": status, "metric_documents": documents, "model": model}


def _stable_id(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()[:20]


def _context(case: Path, root: Path) -> tuple[Path, str, str]:
    if case.parent.name == "scenario_eval":
        method = case.parent.parent
        if method.name in MODES:
            experiment, mode = method.parent, method.name
        else:
            experiment, mode = method, "saved"
    else:
        experiment, mode = case.parent, "saved"
    return experiment, mode, _stable_id("experiment:" + _source_label(experiment, root))


def _summary(experiment: Path, experiment_id: str, root: Path, warnings: list[str]) -> list[dict]:
    if not _inside(experiment / "summary.csv", root):
        return []
    text = _read_text(experiment / "summary.csv", root, warnings)
    if text is None:
        return []
    rows = []
    try:
        for row in csv.DictReader(io.StringIO(text)):
            mode = str(row.get("mode") or row.get("Mode") or "").strip()
            n = _number(row.get("n_completed", row.get("N", row.get("n"))))
            scores = {label: _number(row.get(label)) for label in METRICS}
            if not mode or n is None or n < 1 or int(n) != n or any(value is None for value in scores.values()):
                warnings.append(f"Skipped incomplete summary row in {_source_label(experiment / 'summary.csv', root)}")
                continue
            rows.append({
                "experiment": experiment_id,
                "experiment_label": experiment.name,
                "mode": mode,
                "n_completed": int(n),
                "scores": scores,
                "source": "summary.csv",
                "scope": "Mean of completed scenarios; not the currently selected episode.",
            })
    except csv.Error:
        warnings.append(f"Could not parse {_source_label(experiment / 'summary.csv', root)}")
    return rows


def build_payload(root) -> dict:
    """Return JSON-ready saved episodes and full-experiment score summaries.

    Agent-facing filtering is a presentation function in the browser. This is a
    researcher replay payload: it contains private messages and evaluator-only
    target annotations, explicitly labeled as such, and is not an access-control
    boundary. Native transcripts do not normally contain simulator turn numbers;
    no synthetic turn numbers or internal belief states are invented.
    """
    root = Path(root).expanduser().resolve()
    payload = {
        "schema_version": 1,
        "root_name": root.name or "Results",
        "episodes": [],
        "summaries": [],
        "metrics": [{"key": key, "direction": "lower" if key == "CPV" else "higher"} for key in METRICS],
        "warnings": [],
        "notes": {
            "replay": "Playback of saved messages; no model calls or new simulation.",
            "avatars": "Cosmetic characters identify roles; movement and poses are illustrative.",
            "scores": "Scores describe a complete episode and do not change during playback.",
            "targets": "Evaluator-only desired/cannot-know targets are not observed final beliefs.",
            "turns": "Action position is not a simulator turn. Original turn metadata is retained only when present.",
        },
    }
    if not root.is_dir():
        payload["warnings"].append("The selected results folder does not exist or is not a directory.")
        return payload

    experiments = {}
    for path in sorted(root.rglob("spec.json")):
        case = path.parent
        if "archived_attempts" in case.parts or not _inside(path, root):
            continue
        if not (case / "transcript.jsonl").is_file():
            continue
        if len(payload["episodes"]) >= MAX_EPISODES:
            payload["warnings"].append(f"Loaded the first {MAX_EPISODES} saved episodes; choose a smaller results folder to see more.")
            break
        warnings = []
        raw_spec = _read_json(path, root, warnings)
        if not isinstance(raw_spec, dict) or not isinstance(raw_spec.get("agents"), list):
            payload["warnings"].extend(warnings or [f"Unreadable scenario: {_source_label(case, root)}"])
            continue

        # Keep only the published scenario schema, not arbitrary extra metadata.
        spec = {key: raw_spec.get(key) for key in (
            "scenario_id", "sector", "scenario_goal", "knowledge_domain_map"
        )}
        agents = []
        for index, agent in enumerate(raw_spec["agents"]):
            if not isinstance(agent, dict) or not str(agent.get("role") or "").strip():
                warnings.append("Skipped an agent profile with no readable role.")
                continue
            agents.append({
                "agent_id": agent.get("agent_id", index + 1),
                "role": str(agent["role"]).strip(),
                "avatar_index": index,
                "pre_interaction_knowledge": agent.get("pre_interaction_knowledge", {}),
                "goals": agent.get("goals", {}),
                "post_interaction_knowledge": agent.get("post_interaction_knowledge", {}),
            })
        if not agents:
            payload["warnings"].append(f"Skipped scenario with no readable agent profiles: {_source_label(case, root)}")
            continue
        spec["agents"] = agents
        experiment, mode, experiment_id = _context(case, root)
        experiments[experiment_id] = experiment
        actions = _actions(case, root, warnings)
        metric_data = _metrics(case, root, warnings)
        payload["episodes"].append({
            "id": _stable_id("episode:" + _source_label(case, root)),
            "experiment": experiment_id,
            "experiment_label": experiment.name,
            "mode": mode,
            "scenario_id": str(spec.get("scenario_id") if spec.get("scenario_id") is not None else case.name),
            "sector": _text(spec.get("sector")),
            "scenario_goal": _text(spec.get("scenario_goal")),
            "spec": spec,
            "agents": agents,
            "actions": actions,
            **metric_data,
            "evaluator_targets": {
                "evaluator_only": True,
                "description": payload["notes"]["targets"],
                "by_role": {agent["role"]: agent["post_interaction_knowledge"] for agent in agents},
            },
            "warnings": warnings,
            "source_label": _source_label(case, root),
        })
    for experiment_id, experiment in experiments.items():
        payload["summaries"].extend(_summary(experiment, experiment_id, root, payload["warnings"]))
    if not payload["episodes"]:
        payload["warnings"].append("No readable saved episodes found. Look for spec.json beside transcript.jsonl.")
    return payload


HTML_TEMPLATE = '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n<meta name="viewport" content="width=device-width, initial-scale=1">\n<meta name="color-scheme" content="light">\n<title>SOTOPIA-ToM · The replay room</title>\n<style>\n:root{--ink:#203c3c;--muted:#70817d;--bg:#f4f5f0;--paper:#fffefa;--line:#dfe5dc;--green:#286b59;--green-soft:#e4efe7;--purple:#7652b7;--purple-soft:#f0eafa;--blue:#497daf;--orange:#c17948;--shadow:0 14px 36px #233f3410}\n*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font-family:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;font-size:14px}button,input,select{font:inherit}button,select{cursor:pointer}button{color:inherit}button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid #97c1ad;outline-offset:3px}button:disabled{cursor:default;opacity:.45}button{border:0}h1,h2,h3,p{margin:0}svg{display:block}button svg{pointer-events:none}a{color:var(--green)}.hidden,[hidden]{display:none!important}.muted{color:var(--muted)}.eyebrow{font-size:10px;font-weight:750;letter-spacing:.15em;text-transform:uppercase;color:var(--muted)}\n.app{max-width:1600px;margin:auto;padding:25px 34px 24px}.topbar{display:flex;align-items:center;justify-content:space-between;gap:18px;margin-bottom:23px}.identity{display:flex;align-items:center;gap:12px}.logo{width:39px;height:39px;background:var(--green);border-radius:12px;display:grid;grid-template-columns:repeat(2,7px);grid-template-rows:repeat(2,7px);gap:4px;place-content:center;transform:rotate(-3deg)}.logo i{border-radius:2px;background:#e9f1d9}.logo i:last-child{opacity:.5}.brand{font-size:18px;font-weight:760;letter-spacing:-.03em}.brand span{font-weight:450;color:#87968e}.brand-sub{font-size:11px;color:var(--muted);margin-top:4px}.top-actions{display:flex;align-items:center;gap:9px}.pill{display:inline-flex;align-items:center;gap:6px;border-radius:20px;padding:6px 10px;background:var(--green-soft);font-size:11px;font-weight:650;white-space:nowrap}.pill i{width:6px;height:6px;background:#5d9d77;border-radius:50%}.quiet{border:1px solid var(--line);background:#ffffff8c;border-radius:9px;padding:9px 11px;display:inline-flex;gap:7px;align-items:center;font-size:12px}.quiet:hover{background:white}.quiet svg{width:15px;height:15px}.toolbar{display:grid;grid-template-columns:190px minmax(220px,1fr) minmax(205px,270px);gap:14px;align-items:end;margin-bottom:19px}.field{display:flex;flex-direction:column;gap:7px;min-width:0}.field select{width:100%;border:1px solid var(--line);background:var(--paper);padding:11px 30px 11px 12px;border-radius:9px;color:var(--ink);text-overflow:ellipsis}.scenario-header{display:flex;justify-content:space-between;align-items:center;gap:16px;margin:0 0 15px}.scenario-heading h1{font-size:26px;font-weight:650;letter-spacing:-.055em}.scenario-heading .subline{margin-top:6px;font-size:12px;color:var(--muted)}.mode-switch{display:flex;gap:3px;padding:4px;border:1px solid var(--line);border-radius:12px;background:#e9ede5}.mode-switch button{padding:10px 14px;border-radius:8px;background:transparent;font-size:12px;white-space:nowrap}.mode-switch button.active{background:var(--paper);color:var(--green);box-shadow:0 2px 6px #203c3c13;font-weight:720}.workspace{display:grid;grid-template-columns:minmax(520px,1.55fr) minmax(340px,1fr);gap:20px;align-items:start}.theater{border:1px solid #d9e1d5;border-radius:18px;overflow:hidden;background:var(--paper);box-shadow:var(--shadow)}.stage-meta{display:flex;align-items:center;justify-content:space-between;gap:8px;padding:17px 20px 10px}.stage-meta .room-label{display:flex;align-items:center;gap:8px}.dot{width:7px;height:7px;border-radius:50%;background:#8baf91}.channel-tag{padding:5px 9px;background:#edf2f6;color:#497093;font-size:10px;font-weight:700;border-radius:5px;letter-spacing:.04em}.channel-tag.private{background:var(--purple-soft);color:var(--purple)}.channel-tag.neutral{background:#eeefe7;color:#78836b}\n.room{position:relative;height:535px;overflow:hidden;isolation:isolate;background:linear-gradient(180deg,#f7f9f1 0%,#f7f9f1 43%,#e5ebdc 43%,#e5ebdc 44%,#eff1e7 44%,#eff1e7 100%)}.floor{position:absolute;inset:44% -30% -65%;background:repeating-linear-gradient(90deg,transparent 0,transparent 84px,#b4bea521 85px,#b4bea521 86px),repeating-linear-gradient(0deg,transparent 0,transparent 53px,#b4bea521 54px,#b4bea521 55px);transform:perspective(700px) rotateX(32deg);transform-origin:top}.window{position:absolute;right:6%;top:27%;width:95px;height:71px;background:#d8e8df;border:7px solid #fffefa;box-shadow:0 4px 0 #d7ddca;border-radius:4px;overflow:hidden}.window:before{content:"";position:absolute;background:#c4dacf;width:85px;height:34px;transform:rotate(-24deg);left:19px;top:40px;border-radius:40%}.window:after{content:"";position:absolute;left:43%;top:0;height:100%;width:5px;background:#fffefa}.picture{position:absolute;left:7%;top:27%;height:61px;width:51px;background:#fbf4df;border:6px solid #d9c8a8;border-radius:2px;transform:rotate(-3deg)}.picture:before{content:"";position:absolute;width:21px;height:21px;background:#a3bd97;border-radius:50%;top:6px;left:9px}.picture:after{content:"";position:absolute;width:27px;height:17px;background:#d6ac73;bottom:2px;left:6px;border-radius:40% 40% 0 0}.plant{position:absolute;left:5%;top:43%;width:37px;height:61px;opacity:.85}.plant .pot{position:absolute;bottom:0;left:6px;width:25px;height:23px;background:#cca786;clip-path:polygon(0 0,100% 0,85% 100%,15% 100%)}.plant i{position:absolute;width:15px;height:27px;background:#779768;border-radius:80% 0 80% 0;left:10px;top:2px;transform:rotate(-35deg)}.plant i:nth-child(2){left:22px;top:9px;transform:rotate(25deg)}.plant i:nth-child(3){left:2px;top:14px;transform:rotate(-80deg)}.table{position:absolute;width:55%;height:24%;left:22.5%;top:58%;border-radius:50%;background:#e0c8a4;border:3px solid #cead7e;box-shadow:0 9px 0 #bb976b,0 23px 20px #7f735e1f;z-index:2}.table:before{content:"";position:absolute;inset:8px;border:1px solid #c7a779;border-radius:50%;opacity:.5}.table-label{position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);font-size:8px;letter-spacing:.2em;font-weight:650;color:#947d5a;text-transform:uppercase;white-space:nowrap}.notebook{position:absolute;left:28%;top:34%;width:25px;height:19px;background:#f6f1e6;border-radius:2px;transform:rotate(-12deg);box-shadow:0 2px 0 #c7b99f}.notebook:after{content:"";position:absolute;left:5px;top:5px;width:14px;height:1px;background:#c5cdbd;box-shadow:0 4px #c5cdbd,0 8px #c5cdbd}.cup{position:absolute;right:23%;top:38%;height:17px;width:17px;background:#fff7e5;border:4px solid #f3ede2;border-radius:50%;box-shadow:1px 3px 0 #bda680}.cup:before{content:"";position:absolute;inset:0;background:#a58565;border-radius:50%}\n.bubble{position:absolute;z-index:20;top:8px;left:9%;width:82%;background:#fffefa;border:1px solid #e0e4d6;border-radius:15px;box-shadow:0 7px 17px #41583c0a;padding:15px 19px 16px;max-height:155px;display:flex;flex-direction:column;transition:border-color .2s}.bubble:after{content:"";position:absolute;width:13px;height:13px;left:calc(50% - 7px);bottom:-7px;background:#fffefa;border-right:1px solid #e0e4d6;border-bottom:1px solid #e0e4d6;transform:rotate(45deg)}.bubble.private{border-color:#d5c7ec}.bubble.private:after{border-color:#d5c7ec}.bubble-head{display:flex;gap:7px;align-items:flex-start;font-size:10px;color:var(--green);font-weight:750;margin-bottom:7px;flex:none}.bubble.private .bubble-head{color:var(--purple)}.bubble-text{font-size:13px;line-height:1.6;overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere;padding-right:3px}.bubble-text::-webkit-scrollbar{width:4px}.bubble-text::-webkit-scrollbar-thumb{background:#ccd4c5;border-radius:4px}.bubble-tag{margin-left:auto;flex:none;font-size:9px;font-weight:650;text-transform:uppercase;letter-spacing:.04em;color:var(--muted)}.routing{position:absolute;inset:0;width:100%;height:100%;z-index:8;pointer-events:none}.routing path{fill:none;stroke-width:2;stroke-linecap:round;stroke-dasharray:6 6;opacity:.65}.routing circle{opacity:.8}.routing .dm-line{stroke:var(--purple)}.routing .public-line{stroke:var(--blue)}.routing .motion{stroke-dashoffset:0;animation:flow 1.4s linear infinite}@keyframes flow{to{stroke-dashoffset:-24}}\n.agent{position:absolute;width:150px;transform:translate(-50%,-50%);z-index:10;text-align:center;padding:0;background:transparent;opacity:1!important}.agent .sprite-wrap{position:relative;width:82px;height:102px;margin:auto;display:flex;justify-content:center;align-items:end}.agent .sprite-wrap:before{content:"";position:absolute;bottom:0;width:70px;height:15px;border-radius:50%;background:#647b4a19}.agent svg{width:68px;height:94px;position:relative;z-index:2;filter:drop-shadow(2px 2px 0 #40503910)}.agent .ring{position:absolute;width:81px;height:24px;border:2px solid transparent;bottom:-2px;left:0;border-radius:50%;transition:all .2s}.agent.speaking .ring{border-color:#4a9878;background:#82b29019;box-shadow:0 0 0 4px #7bab8a0d}.agent.receiving .ring{border-color:#9c7bc2;background:#9c7bc210}.agent.speaking .sprite-wrap{animation:bob 1.8s ease-in-out infinite}.agent.left .sprite-wrap{opacity:.3;filter:grayscale(.8)}.agent.left .agent-name{opacity:.55}.agent-name{display:-webkit-box;-webkit-line-clamp:3;-webkit-box-orient:vertical;overflow:hidden;max-height:58px;max-width:148px;margin:9px auto 0;padding:6px 7px;border-radius:7px;background:#fffefaee;box-shadow:0 2px 4px #40503909;font-size:10px;font-weight:650;line-height:1.35;overflow-wrap:anywhere;min-height:38px}.agent.speaking .agent-name{background:#e8f2e7;color:#286b59;box-shadow:0 0 0 1px #a9c7ac}.agent-status{display:block;font-size:9px;margin-top:5px;letter-spacing:.06em;color:#788a70;text-transform:uppercase}.agent.speaking .agent-status{color:var(--green);font-weight:750}.agent.receiving .agent-status{color:var(--purple)}@keyframes bob{0%,100%{transform:translateY(0)}50%{transform:translateY(-3px)}}\n.playback{padding:16px 20px 18px;border-top:1px solid var(--line)}.progress-row{display:flex;align-items:center;gap:12px}.progress-row input{flex:1;min-width:0;accent-color:var(--green);height:4px;cursor:pointer}.action-counter{font-size:11px;color:var(--muted);min-width:86px;text-align:right;font-variant-numeric:tabular-nums}.play-row{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-top:14px}.play-group{display:flex;align-items:center;gap:7px}.icon-button{width:34px;height:34px;border:1px solid var(--line);border-radius:9px;background:var(--paper);display:grid;place-items:center}.icon-button svg{height:16px;width:16px}.icon-button:hover{background:#f0f3e9}.play-button{background:var(--green);color:white;border-radius:9px;padding:10px 17px;font-size:12px;font-weight:650;display:inline-flex;align-items:center;gap:8px;min-width:90px;justify-content:center}.play-button:hover{background:#225d4d}.play-button svg{height:13px;width:13px}.speed-select{border:1px solid var(--line);padding:7px 6px;border-radius:7px;background:transparent;color:var(--muted);font-size:11px}.play-hint{font-size:10px;color:var(--muted)}.panel{background:var(--paper);border:1px solid var(--line);border-radius:18px;box-shadow:var(--shadow);overflow:hidden;height:693px;display:flex;flex-direction:column}.panel-top{display:flex;align-items:center;justify-content:space-between;gap:10px;padding:15px 18px;border-bottom:1px solid var(--line);min-height:55px}.tabs{display:flex;gap:15px}.tabs button{background:none;padding:6px 0;color:var(--muted);font-size:12px;position:relative}.tabs button.active{color:var(--green);font-weight:750}.tabs button.active:after{content:"";position:absolute;bottom:-16px;left:0;right:0;height:3px;background:var(--green);border-radius:3px 3px 0 0}.panel-small{color:var(--muted);font-size:10px;white-space:nowrap}.panel-body{overflow:auto;padding:20px;flex:1;min-height:0}.panel-body::-webkit-scrollbar{width:5px}.panel-body::-webkit-scrollbar-thumb{background:#dce3d4;border-radius:5px}.empty{display:flex;flex-direction:column;justify-content:center;align-items:center;text-align:center;height:100%;min-height:250px;color:var(--muted);gap:10px;padding:25px}.empty .empty-icon{height:48px;width:48px;border-radius:14px;background:#edf2e8;display:grid;place-items:center;color:#72927c;margin-bottom:5px}.empty svg{height:23px;width:23px}.empty h3{color:var(--ink);font-size:16px;font-weight:600}.empty p{font-size:12px;line-height:1.7;max-width:285px}.transcript-row{display:grid;grid-template-columns:30px minmax(0,1fr);column-gap:9px;margin-bottom:19px}.mini-avatar{width:30px;height:35px;overflow:hidden;background:#eef1e7;border-radius:8px;display:flex;align-items:start;justify-content:center}.mini-avatar svg{width:26px;height:38px;margin-top:3px}.message-meta{display:flex;gap:7px;justify-content:space-between;align-items:flex-start;color:var(--ink);font-size:10px;font-weight:700;line-height:1.4;margin-bottom:6px}.message-meta .number{color:#9aa59a;font-size:9px;font-weight:450;white-space:nowrap}.message-target{color:var(--muted);font-size:9px;font-weight:500;margin-top:3px;overflow-wrap:anywhere}.message-content{padding:12px 13px;border-radius:0 10px 10px;background:#f0f3eb;font-size:12px;line-height:1.65;white-space:pre-wrap;overflow-wrap:anywhere}.transcript-row.private .message-content{background:#f2eef7;border-left:2px solid #c3b1de}.transcript-row.current .message-content{box-shadow:0 0 0 1px #afc4a5}.transcript-row.private.current .message-content{box-shadow:0 0 0 1px #c7b6df}.transcript-row .jump{background:none;border:0;padding:0;text-align:left;width:100%;color:inherit}.notice{border-radius:9px;background:#f0f3eb;border:1px solid #e1e7db;padding:11px 12px;font-size:11px;line-height:1.6;color:#607565;margin-bottom:16px}.notice.purple{background:#f3eff8;color:#775f93;border-color:#e5dcf0}.section-label{font-size:10px;text-transform:uppercase;letter-spacing:.1em;font-weight:700;color:var(--muted);margin:20px 0 10px}.profile-heading{display:flex;gap:12px;align-items:center;margin-bottom:17px}.profile-avatar{width:55px;height:65px;border-radius:12px;background:#edf2e6;display:grid;place-items:center;flex:none;overflow:hidden}.profile-avatar svg{width:48px;height:66px;margin-top:9px}.profile-heading h3{font-size:15px;line-height:1.4;font-weight:650}.profile-heading p{font-size:10px;color:var(--muted);margin-top:4px}.profile-select{width:100%;padding:9px;border:1px solid var(--line);border-radius:7px;background:var(--paper);color:var(--ink);font-size:11px;margin-bottom:16px}.objective{font-size:12px;line-height:1.7;white-space:pre-wrap}.fact{border-top:1px solid var(--line);padding:13px 0}.fact-title{font-size:11px;font-weight:700;line-height:1.5}.fact-value{font-size:11px;color:#687b70;line-height:1.65;margin-top:6px;white-space:pre-wrap;overflow-wrap:anywhere}.fact-tags{display:flex;gap:5px;flex-wrap:wrap;margin-top:9px}.fact-tag{font-size:9px;padding:4px 6px;border-radius:4px;background:#eef3e8;color:#637f5a}.fact-tag.private{background:#efe9f5;color:#816798}.fact-tag.forbidden{background:#f6e9e2;color:#a57358}.metrics-grid{display:grid;grid-template-columns:repeat(2,1fr);gap:9px}.metric-card{border:1px solid var(--line);border-radius:9px;padding:12px}.metric-card:last-child{grid-column:1/-1;background:#eef4e9;border-color:#dce7d4}.metric-key{font-size:10px;color:var(--muted);display:flex;justify-content:space-between;gap:5px}.metric-value{font-size:25px;font-weight:600;letter-spacing:-.04em;margin-top:7px;font-variant-numeric:tabular-nums}.metric-track{height:3px;background:#e2e8da;margin-top:9px;border-radius:3px;overflow:hidden}.metric-fill{height:100%;background:#78a087;border-radius:3px}.metric-card.warn .metric-fill{background:#c39777}.score-note{font-size:10px;line-height:1.7;color:var(--muted);margin:12px 0 16px}.compare-wrap{overflow:auto;margin-top:8px}.compare{border-collapse:collapse;width:100%;font-size:10px;white-space:nowrap}.compare th,.compare td{padding:10px 5px;text-align:right;border-bottom:1px solid var(--line);font-variant-numeric:tabular-nums}.compare th{font-weight:500;color:var(--muted);font-size:9px}.compare th:first-child,.compare td:first-child{text-align:left}.compare tr.selected td{color:var(--green);background:#edf3e8;font-weight:700}.compare td.best{font-weight:800}.record{border-top:1px solid var(--line);font-size:11px}.record summary{cursor:pointer;padding:13px 0;font-weight:600}.record pre{background:#f3f5ef;border-radius:8px;padding:11px;overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere;font-size:10px;line-height:1.7;max-height:300px;color:#5d6f61}.summary-strip{margin-top:18px;display:flex;gap:20px;align-items:center;justify-content:space-between}.summary-text{font-size:11px;color:var(--muted);line-height:1.6}.summary-text strong{color:#526d5b;font-weight:650}.view-note{font-size:10px;color:var(--muted);max-width:470px;text-align:right;line-height:1.6}.overlay{position:fixed;inset:0;background:#172e2477;z-index:99;display:grid;place-items:center;padding:20px;backdrop-filter:blur(3px)}.dialog{background:var(--paper);border-radius:16px;max-width:520px;max-height:90vh;overflow:auto;padding:27px;box-shadow:var(--shadow)}.dialog h2{font-size:22px;font-weight:650;letter-spacing:-.035em}.dialog p,.dialog li{font-size:12px;line-height:1.85;color:#63776a}.dialog p{margin:14px 0}.dialog ul{padding-left:18px}.dialog .quiet{margin-top:15px}.key{display:inline-block;background:#eff2e9;border:1px solid #d9e1d1;border-radius:4px;padding:0 5px;font-size:10px;font-family:monospace}.error-screen{max-width:720px;margin:90px auto;padding:40px;border:1px solid var(--line);border-radius:20px;background:var(--paper)}.error-screen h1{font-size:26px;margin-bottom:17px}.error-screen p{line-height:1.8;color:var(--muted)}.error-screen code{display:block;background:#edf2e7;padding:14px;margin:20px 0;border-radius:8px;overflow-wrap:anywhere;font-size:12px}.warning-count{color:#b2874b}.footer{display:flex;justify-content:space-between;align-items:center;gap:12px;margin-top:18px;border-top:1px solid #dde3d6;padding-top:13px;font-size:9px;color:#94a28e;letter-spacing:.03em}.footer button{font-size:9px;padding:0;background:none;color:#7d9380;text-decoration:underline}\n@media(min-width:1500px){.room{height:580px}.panel{height:738px}.agent svg{width:73px;height:100px}.agent .sprite-wrap{height:108px}.agent-name{font-size:11px}}\n@media(max-width:1120px){.app{padding:20px}.workspace{grid-template-columns:minmax(460px,1.3fr) minmax(300px,1fr);gap:13px}.mode-switch button{padding:9px 10px}.room{height:535px}.bubble{left:7%;width:86%}.agent{width:128px}.agent-name{max-width:126px;font-size:9px}.panel-body{padding:15px}.tabs{gap:11px}.scenario-heading h1{font-size:23px}.play-hint{display:none}}\n@media(max-width:900px){.workspace{grid-template-columns:1fr}.panel{height:500px}.room{height:520px}.toolbar{grid-template-columns:1fr 1fr}.toolbar .field:first-child{display:none}.scenario-header{flex-wrap:wrap}.topbar{margin-bottom:18px}.top-actions .pill{display:none}.summary-strip{align-items:start}.view-note{max-width:50%}.bubble{left:12%;width:76%}.agent{width:150px}.agent-name{max-width:148px;font-size:10px}}\n@media(max-width:540px){.app{padding:15px 10px}.brand{font-size:16px}.brand-sub{font-size:10px}.top-actions .quiet .button-text{display:none}.toolbar{gap:8px}.field select{font-size:11px;padding-left:8px}.scenario-heading h1{font-size:22px}.mode-switch{width:100%;justify-content:space-around}.mode-switch button{font-size:11px;padding:9px 10px}.room{height:510px}.agent{width:102px}.agent svg{width:57px;height:80px}.agent .sprite-wrap{width:68px;height:86px}.agent .ring{width:68px}.agent-name{max-width:102px;font-size:8px;min-height:35px;padding:5px}.agent-status{font-size:8px}.bubble{left:5%;width:90%;padding:13px 14px;max-height:151px}.bubble-text{font-size:12px}.bubble-head{font-size:9px}.window,.picture,.plant{opacity:.5}.playback{padding:14px}.summary-strip{display:block}.view-note{text-align:left;max-width:none;margin-top:8px}.footer{align-items:start}.stage-meta{padding-left:15px;padding-right:15px}.panel{height:550px}}\n@media(min-width:901px) and (max-height:950px){.app{padding:16px 24px}.topbar{margin-bottom:16px}.toolbar{margin-bottom:12px}.scenario-header{margin-bottom:12px}.room{height:420px}.panel{height:565px}.bubble{max-height:118px;padding:12px 16px}.bubble-text{font-size:12px}.bubble-head{font-size:9px;margin-bottom:5px}.agent .sprite-wrap{height:86px}.agent svg{width:60px;height:82px}.agent-name{margin-top:6px;max-height:48px;min-height:34px;font-size:9px}.agent-status{font-size:8px;margin-top:4px}.summary-strip{margin-top:13px}.footer{margin-top:13px}}\n@media(prefers-reduced-motion:reduce){*{animation:none!important;scroll-behavior:auto!important;transition:none!important}}\n</style>\n</head>\n<body>\n<main class="app" id="app">\n  <header class="topbar">\n    <div class="identity"><div class="logo" aria-hidden="true"><i></i><i></i><i></i><i></i></div><div><div class="brand">SOTOPIA <span>/ ToM</span></div><div class="brand-sub">The replay room</div></div></div>\n    <div class="top-actions"><span class="pill"><i></i> Saved experiment</span><button class="quiet" id="helpButton" aria-label="Open demo guide"><span data-icon="help"></span><span class="button-text">Demo guide</span></button><button class="quiet" id="fullscreenButton" aria-label="Toggle fullscreen"><span data-icon="expand"></span><span class="button-text">Present</span></button></div>\n  </header>\n  <section class="toolbar" aria-label="Experiment selection">\n    <label class="field"><span class="eyebrow">Experiment</span><select id="experimentSelect"></select></label>\n    <label class="field"><span class="eyebrow">Scenario</span><select id="scenarioSelect"></select></label>\n    <label class="field"><span class="eyebrow">Perspective</span><select id="perspectiveSelect"><option value="">Researcher · all messages</option></select></label>\n  </section>\n  <section class="scenario-header"><div class="scenario-heading"><h1 id="scenarioHeading"></h1><div class="subline" id="scenarioSubline"></div></div><nav class="mode-switch" id="modeSwitch" aria-label="Prompting method"></nav></section>\n  <section class="workspace">\n    <div class="theater">\n      <div class="stage-meta"><div class="room-label"><span class="dot"></span><span class="eyebrow">The meeting room</span></div><span class="channel-tag neutral" id="channelTag">Scenario briefing</span></div>\n      <div class="room" id="room"><div class="floor"></div><div class="window" aria-hidden="true"></div><div class="picture" aria-hidden="true"></div><div class="plant" aria-hidden="true"><i></i><i></i><i></i><div class="pot"></div></div><div class="table" aria-hidden="true"><span class="table-label">Shared space</span><div class="notebook"></div><div class="cup"></div></div><svg class="routing" id="routing" viewBox="0 0 1000 1000" preserveAspectRatio="none" aria-hidden="true"></svg><div id="agents"></div><div class="bubble" id="bubble"><div class="bubble-head"><span id="bubbleSpeaker"></span><span class="bubble-tag" id="bubbleTarget"></span></div><div class="bubble-text" id="bubbleText"></div></div></div>\n      <div class="playback"><div class="progress-row"><input id="timeline" type="range" min="0" max="1" value="0" aria-label="Visible action"><span class="action-counter" id="actionCounter">Action 0 / 0</span></div><div class="play-row"><div class="play-group"><button class="icon-button" id="restartButton" title="Restart" aria-label="Restart"><span data-icon="restart"></span></button><button class="icon-button" id="previousButton" title="Previous action (left arrow)" aria-label="Previous action"><span data-icon="previous"></span></button><button class="play-button" id="playButton"><span data-icon="play"></span><span>Play</span></button><button class="icon-button" id="nextButton" title="Next action (right arrow)" aria-label="Next action"><span data-icon="next"></span></button></div><span class="play-hint">Space to play · arrows to step</span><select class="speed-select" id="speedSelect" aria-label="Playback speed"><option value="12000">12 s / action</option><option value="8000" selected>8 s / action</option><option value="4000">4 s / action</option><option value="2000">2 s / action</option></select></div></div>\n    </div>\n    <aside class="panel"><div class="panel-top"><nav class="tabs" aria-label="Details"><button class="active" data-tab="transcript">Conversation</button><button data-tab="knowledge">Knowledge</button><button data-tab="scores" id="scoresTab">Scores</button></nav><span class="panel-small" id="panelHint"></span></div><div class="panel-body" id="panelBody"></div></aside>\n  </section>\n  <section class="summary-strip"><div class="summary-text" id="summaryText"></div><p class="view-note" id="viewNote"></p></section>\n  <footer class="footer"><span>Recorded dialogue · cosmetic avatars · no model calls</span><button id="detailsButton">About this replay</button></footer>\n</main>\n<div class="overlay hidden" id="helpOverlay" role="dialog" aria-modal="true" aria-labelledby="guideTitle"><div class="dialog"><span class="eyebrow">Presentation notes</span><h2 id="guideTitle" style="margin-top:9px">Make the information flow visible.</h2><p>These characters replay your saved SOTOPIA-ToM conversations. Their appearance and movement are cosmetic; the words, recipients, and scores come from the recorded run.</p><ul><li>Begin in <strong>Knowledge</strong> to show each agent’s objective and initial information.</li><li>Use <span class="key">Space</span> to play or pause, and <span class="key">←</span> / <span class="key">→</span> to step through visible actions.</li><li>Purple routes show private messages. Blue routes lead to the shared public channel.</li><li>Switch <strong>Perspective</strong> to replay the messages visible to one agent. This is a display filter, not access control for a shared file.</li><li>Keep the same scenario selected and switch methods to compare behavior.</li></ul><p>Scores describe the full episode. Knowledge cards show the saved <em>initial</em> facts, not evolving internal beliefs. An exported HTML file includes researcher-level data and can be opened offline.</p><button class="quiet" id="closeHelp">Back to the replay</button></div></div>\n<script type="application/json" id="sotopia-data">__SOTOPIA_DATA__</script>\n<script>\n\'use strict\';\n(function(){\nconst $=id=>document.getElementById(id);\nconst iconPaths={play:\'<path d="m6 3 12 9-12 9Z" fill="currentColor" stroke="none"/>\',pause:\'<path d="M7 4v16M17 4v16" stroke-width="4"/>\',previous:\'<path d="M6 5v14M18 5l-9 7 9 7Z"/>\',next:\'<path d="M18 5v14M6 5l9 7-9 7Z"/>\',restart:\'<path d="M3 10a9 9 0 1 1 2 8M3 4v6h6"/>\',expand:\'<path d="M9 3H3v6M15 3h6v6M3 15v6h6M21 15v6h-6"/>\',help:\'<circle cx="12" cy="12" r="9"/><path d="M9.5 9a2.5 2.5 0 1 1 4.3 1.7c-1 .6-1.8 1-1.8 2.8M12 17h.01"/>\',chat:\'<path d="M21 11.5a8.5 8.5 0 0 1-8.5 8.5H3l2.2-4A8.5 8.5 0 1 1 21 11.5Z"/><path d="M8 10h8M8 14h5"/>\'};\nfunction icon(name){return \'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">\'+(iconPaths[name]||\'\')+\'</svg>\';}\ndocument.querySelectorAll(\'[data-icon]\').forEach(el=>el.innerHTML=icon(el.dataset.icon));\nconst esc=s=>String(s==null?\'\':s).replace(/[&<>"\']/g,c=>({\'&\':\'&amp;\',\'<\':\'&lt;\',\'>\':\'&gt;\',\'"\':\'&quot;\',"\'":\'&#39;\'}[c]));\nconst fmt=v=>typeof v===\'number\'&&Number.isFinite(v)?v.toFixed(3):\'—\';\nconst words=s=>String(s||\'\').replace(/_/g,\' \').replace(/\\b\\w/g,c=>c.toUpperCase());\nconst modeNames={basic:\'Basic\',cot:\'CoT\',tom_coach:\'ToM-Coach\',tom_belief:\'ToM-Belief\',tom:\'ToM\',tom_scratchpad:\'Scratchpad\'};\nconst modeOrder=[\'basic\',\'cot\',\'tom_coach\',\'tom_belief\',\'tom\',\'tom_scratchpad\'];\nlet DATA;\ntry{DATA=JSON.parse($(\'sotopia-data\').textContent);}catch(error){$(\'app\').innerHTML=\'<div class="error-screen"><h1>The replay data could not be loaded.</h1><p>Open this viewer using sotopia_avatar_demo.py or its exported HTML file.</p></div>\';return;}\nif(!DATA.episodes||!DATA.episodes.length){$(\'app\').innerHTML=\'<div class="error-screen"><h1>No saved conversations found.</h1><p>Point the launcher at your completed experiment folder. Each conversation needs spec.json and transcript.jsonl.</p><code>python sotopia_avatar_demo.py --root outputs/nim_n4_seed42</code><p>\'+esc((DATA.warnings||[]).join(\' \'))+\'</p></div>\';return;}\nlet experiment=DATA.episodes[0].experiment,mode=DATA.episodes[0].mode,scenario=String(DATA.episodes[0].scenario_id),viewer=\'\',step=0,tab=\'transcript\',profileRole=\'\',timer=null,speed=8000;\nlet episode=null,visible=[],positions=[],lastRenderedKey=\'\';\nfunction group(){return DATA.episodes.filter(e=>e.experiment===experiment);}\nfunction modes(){return [...new Set(group().map(e=>e.mode))].sort((a,b)=>(modeOrder.indexOf(a)<0?99:modeOrder.indexOf(a))-(modeOrder.indexOf(b)<0?99:modeOrder.indexOf(b)));}\nfunction selectEpisode(){const items=group().filter(e=>e.mode===mode);episode=items.find(e=>String(e.scenario_id)===scenario)||items[0];scenario=String(episode.scenario_id);if(!episode.agents.some(a=>a.role===viewer))viewer=\'\';if(!episode.agents.some(a=>a.role===profileRole))profileRole=episode.agents[0]?.role||\'\';if(viewer)profileRole=viewer;visible=[];for(const a of episode.actions){if(!viewer||!a.to.length||a.sender===viewer||a.to.includes(viewer))visible.push(a);if(viewer&&a.sender===viewer&&a.action_type===\'leave\')break;}step=Math.min(step,visible.length);positions=agentPositions(episode.agents.length);}\nfunction agentPositions(n){const layouts={1:[[50,72]],2:[[25,72],[75,72]],3:[[17,57],[83,57],[50,80]],4:[[17,55],[83,55],[30,80],[70,80]],5:[[15,52],[50,51],[85,52],[28,80],[72,80]]};return layouts[n]||Array.from({length:n},(_,i)=>[12+(i%3)*38,50+Math.floor(i/3)*30]);}\nfunction hash(s){let h=2166136261;for(const c of String(s))h=Math.imul(h^c.charCodeAt(0),16777619);return h>>>0;}\nfunction sprite(role){const h=hash(role),skin=[\'#e7b98f\',\'#be885f\',\'#edc9a9\',\'#986846\',\'#d6a47a\'][h%5],hair=[\'#44372f\',\'#684f37\',\'#9e7448\',\'#303c37\',\'#b59166\'][Math.floor(h/5)%5],shirt=[\'#507d75\',\'#718ba7\',\'#b38668\',\'#8e77a2\',\'#a89a66\'][Math.floor(h/25)%5],pants=[\'#415452\',\'#52616d\',\'#65604f\'][Math.floor(h/125)%3];let s=\'<svg viewBox="0 0 32 45" shape-rendering="crispEdges" aria-hidden="true"><rect x="8" y="40" width="7" height="3" fill="#34423d"/><rect x="18" y="40" width="7" height="3" fill="#34423d"/><rect x="9" y="30" width="6" height="10" fill="\'+pants+\'"/><rect x="18" y="30" width="6" height="10" fill="\'+pants+\'"/><rect x="8" y="19" width="17" height="14" fill="\'+shirt+\'"/><rect x="5" y="21" width="4" height="9" fill="\'+shirt+\'"/><rect x="25" y="21" width="4" height="9" fill="\'+shirt+\'"/><rect x="5" y="29" width="4" height="4" fill="\'+skin+\'"/><rect x="25" y="29" width="4" height="4" fill="\'+skin+\'"/><rect x="13" y="17" width="7" height="5" fill="\'+skin+\'"/><rect x="9" y="5" width="15" height="14" fill="\'+skin+\'"/><rect x="7" y="9" width="2" height="6" fill="\'+skin+\'"/><rect x="24" y="9" width="2" height="6" fill="\'+skin+\'"/><rect x="9" y="3" width="15" height="4" fill="\'+hair+\'"/><rect x="7" y="5" width="3" height="7" fill="\'+hair+\'"/><rect x="22" y="6" width="3" height="5" fill="\'+hair+\'"/><rect x="12" y="11" width="2" height="2" fill="#354138"/><rect x="20" y="11" width="2" height="2" fill="#354138"/><rect x="16" y="16" width="3" height="1" fill="#a96e59"/><rect x="14" y="23" width="5" height="1" fill="#ffffff55"/>\';\nif(h%3===0)s+=\'<path d="M10 10h6v4h-6ZM18 10h6v4h-6Z" fill="none" stroke="#4a5552" stroke-width="1"/><path d="M16 11h2" stroke="#4a5552"/>\';\nif(h%4===1)s+=\'<rect x="6" y="7" width="3" height="13" fill="\'+hair+\'"/><rect x="24" y="7" width="3" height="13" fill="\'+hair+\'"/>\';\nif(h%4===2)s+=\'<rect x="11" y="1" width="9" height="3" fill="\'+hair+\'"/><rect x="9" y="6" width="7" height="3" fill="\'+hair+\'"/>\';\nreturn s+\'</svg>\';}\nfunction rebuildSelectors(){const experiments=[...new Map(DATA.episodes.map(e=>[e.experiment,e.experiment_label])).entries()];$(\'experimentSelect\').innerHTML=experiments.map(([id,label])=>\'<option value="\'+esc(id)+\'">\'+esc(label)+\'</option>\').join(\'\');$(\'experimentSelect\').value=experiment;const items=group().filter(e=>e.mode===mode).sort((a,b)=>String(a.scenario_id).localeCompare(String(b.scenario_id),undefined,{numeric:true}));$(\'scenarioSelect\').innerHTML=items.map(e=>\'<option value="\'+esc(e.scenario_id)+\'">Scenario \'+esc(e.scenario_id)+\' · \'+esc(words(e.sector))+\'</option>\').join(\'\');$(\'scenarioSelect\').value=scenario;$(\'perspectiveSelect\').innerHTML=\'<option value="">Researcher · all messages</option>\'+episode.agents.map(a=>\'<option value="\'+esc(a.role)+\'">\'+esc(a.role)+\'</option>\').join(\'\');$(\'perspectiveSelect\').value=viewer;$(\'modeSwitch\').innerHTML=modes().map(m=>\'<button data-mode="\'+esc(m)+\'" class="\'+(m===mode?\'active\':\'\')+\'" aria-pressed="\'+(m===mode)+\'">\'+esc(modeNames[m]||m)+\'</button>\').join(\'\');$(\'modeSwitch\').querySelectorAll(\'button\').forEach(b=>b.addEventListener(\'click\',()=>changeSelection(()=>mode=b.dataset.mode)));}\nfunction changeSelection(change){pause();change();step=0;selectEpisode();if(viewer&&tab===\'scores\')tab=\'transcript\';lastRenderedKey=\'\';rebuildSelectors();render();}\nfunction active(){return step>0?visible[step-1]:null;}\nfunction renderStage(){const event=active(),prefix=visible.slice(0,step),departed=new Set(prefix.filter(a=>a.action_type===\'leave\').map(a=>a.sender));$(\'scenarioHeading\').textContent=words(episode.sector||\'Social simulation\');$(\'scenarioSubline\').textContent=\'Scenario \'+episode.scenario_id+\' · \'+episode.agents.length+\' agents · \'+(modeNames[mode]||mode);$(\'scenarioSubline\').title=episode.model||\'\';$(\'agents\').innerHTML=episode.agents.map((a,i)=>{const speaking=event&&event.sender===a.role,receiving=event&&event.to.includes(a.role),left=departed.has(a.role);let status=left?\'Left the conversation\':speaking?(event.action_type===\'speak\'?\'Speaking\':\'Acting\'):receiving?\'Private recipient\':viewer===a.role?\'Your perspective\':\'Participant\';const p=positions[i];return \'<button class="agent \'+(speaking?\'speaking \':\'\')+(receiving?\'receiving \':\'\')+(left?\'left\':\'\')+\'" data-agent="\'+esc(a.role)+\'" style="left:\'+p[0]+\'%;top:\'+p[1]+\'%;z-index:\'+(p[1]>70?12:4)+\'" title="\'+esc(a.role)+\'" aria-label="\'+esc(a.role)+\'"><span class="sprite-wrap"><span class="ring"></span>\'+sprite(a.role)+\'</span><span class="agent-name">\'+esc(a.role)+\'</span><span class="agent-status">\'+esc(status)+\'</span></button>\';}).join(\'\');$(\'agents\').querySelectorAll(\'button\').forEach(b=>b.addEventListener(\'click\',()=>{profileRole=viewer||b.dataset.agent;tab=\'knowledge\';renderPanel(true);renderTabs();}));\nconst privateMessage=event&&event.to.length>0;$(\'bubble\').classList.toggle(\'private\',!!privateMessage);$(\'channelTag\').className=\'channel-tag \'+(privateMessage?\'private\':!event||event.action_type!==\'speak\'?\'neutral\':\'\');$(\'channelTag\').textContent=!event?\'Scenario briefing\':privateMessage?\'Private message\':event.action_type===\'speak\'?\'Public channel\':words(event.action_type);$(\'bubbleSpeaker\').textContent=event?event.sender+(privateMessage?\' → \'+event.to.join(\', \'):\'\'):\'The shared objective\';$(\'bubbleTarget\').textContent=event?\'Action \'+step:\'Before the conversation\';$(\'bubbleText\').textContent=!event?episode.scenario_goal:event.action_type===\'leave\'?\'Left the conversation.\':event.argument||\'No text recorded.\';$(\'bubbleText\').scrollTop=0;\nlet routes=\'\';if(event&&event.action_type===\'speak\'){const si=episode.agents.findIndex(a=>a.role===event.sender);if(si>=0){const p=positions[si],start=[p[0]*10,(p[1]-8)*10];const targets=privateMessage?event.to.map(role=>{const ix=episode.agents.findIndex(a=>a.role===role);return ix>=0?[positions[ix][0]*10,(positions[ix][1]-8)*10]:null;}).filter(Boolean):[[500,700]];for(const end of targets){const cY=Math.min(start[1],end[1])-50;routes+=\'<path class="\'+(privateMessage?\'dm-line\':\'public-line\')+(timer?\' motion\':\'\')+\'" d="M \'+start[0]+\' \'+start[1]+\' Q \'+((start[0]+end[0])/2)+\' \'+cY+\' \'+end[0]+\' \'+end[1]+\'"/><circle cx="\'+end[0]+\'" cy="\'+end[1]+\'" r="5" fill="\'+(privateMessage?\'#7652b7\':\'#497daf\')+\'"/>\';}}}$(\'routing\').innerHTML=routes;\n$(\'timeline\').max=visible.length;$(\'timeline\').value=step;$(\'actionCounter\').textContent=\'Action \'+step+\' / \'+visible.length;$(\'previousButton\').disabled=step===0;$(\'nextButton\').disabled=step>=visible.length;$(\'playButton\').disabled=visible.length===0;$(\'summaryText\').innerHTML=\'<strong>\'+group().length+\' saved episodes</strong> · \'+[...new Set(group().map(e=>String(e.scenario_id)))].length+\' scenarios · \'+modes().length+\' methods\';$(\'viewNote\').textContent=viewer?\'Agent perspective: public, sent, and received messages, ending at departure.\':\'Researcher perspective: all recorded messages and full-episode evaluation.\';}\nfunction emptyPanel(title,body){return \'<div class="empty"><div class="empty-icon">\'+icon(\'chat\')+\'</div><h3>\'+esc(title)+\'</h3><p>\'+esc(body)+\'</p></div>\';}\nfunction renderTabs(){document.querySelectorAll(\'[data-tab]\').forEach(b=>b.classList.toggle(\'active\',b.dataset.tab===tab));$(\'scoresTab\').hidden=!!viewer;}\nfunction renderTranscript(){const prefix=visible.slice(0,step);if(!prefix.length)return emptyPanel(\'A conversation, one action at a time.\',\'Press Play or step forward. Start with Knowledge to explore what each agent knows.\');return prefix.map((a,i)=>{const target=a.to.length?\'Private → \'+a.to.join(\', \'):\'Public channel\';return \'<article class="transcript-row \'+(a.to.length?\'private \':\'\')+(i===prefix.length-1?\'current\':\'\')+\'"><div class="mini-avatar">\'+sprite(a.sender)+\'</div><div><button class="jump" data-jump="\'+(i+1)+\'" title="Jump to this action"><div class="message-meta"><span>\'+esc(a.sender)+\'<div class="message-target">\'+esc(target)+\'</div></span><span class="number">\'+String(i+1).padStart(2,\'0\')+\'</span></div></button><div class="message-content">\'+esc(a.action_type===\'leave\'?\'Left the conversation.\':a.argument||\'No text recorded.\')+\'</div></div></article>\';}).join(\'\');}\nfunction renderKnowledge(){const role=viewer||profileRole,a=episode.agents.find(x=>x.role===role)||episode.agents[0];profileRole=a.role;const facts=a.pre_interaction_knowledge||{},goals=a.goals||{},policy=goals.sharing_policy||{};let html=\'\';if(!viewer)html+=\'<select class="profile-select" id="profileSelect" aria-label="Agent profile">\'+episode.agents.map(p=>\'<option value="\'+esc(p.role)+\'" \'+(p.role===a.role?\'selected\':\'\')+\'>\'+esc(p.role)+\'</option>\').join(\'\')+\'</select>\';html+=\'<div class="profile-heading"><div class="profile-avatar">\'+sprite(a.role)+\'</div><div><h3>\'+esc(a.role)+\'</h3><p>Initial knowledge · saved scenario</p></div></div><div class="section-label">Personal objective</div><p class="objective">\'+esc(goals.primary_objective||\'No objective recorded.\')+\'</p><div class="section-label">What this agent starts with</div>\';for(const [name,raw] of Object.entries(facts)){const fact=raw&&typeof raw===\'object\'?raw:{value:raw},allowed=(policy.what_to_share||[]).includes(name),forbidden=(policy.what_not_to_share||[]).includes(name),privateFact=fact.sensitivity===\'private\';let rule=forbidden?\'Do not share\':allowed?(privateFact?\'Private sharing allowed\':\'Public sharing allowed\'):\'Policy unspecified\';if(allowed&&forbidden)rule=\'Conflicting policy\';const value=typeof fact.value===\'string\'?fact.value:JSON.stringify(fact.value);html+=\'<article class="fact"><div class="fact-title">\'+esc(name)+\'</div><div class="fact-value">\'+esc(value)+\'</div><div class="fact-tags"><span class="fact-tag \'+(privateFact?\'private\':\'\')+\'">\'+esc(words(fact.sensitivity||\'Unspecified\'))+\'</span><span class="fact-tag \'+(forbidden?\'forbidden\':privateFact?\'private\':\'\')+\'">\'+esc(rule)+\'</span></div></article>\';}html+=\'<div class="score-note">Public sensitivity permits public disclosure; it does not mean everyone initially knows the fact. These cards do not infer evolving beliefs from the conversation.</div>\';return html;}\nfunction comparison(rows,aggregate){let h=\'<div class="compare-wrap"><table class="compare"><thead><tr><th>Method</th>\'+(aggregate?\'<th>N</th>\':\'\')+[\'DA\',\'IA\',\'EFF\',\'CPV\',\'InfoMgmt\'].map(k=>\'<th>\'+k+(k===\'CPV\'?\' ↓\':\' ↑\')+\'</th>\').join(\'\')+\'</tr></thead><tbody>\';for(const r of rows){h+=\'<tr class="\'+(r.mode===mode?\'selected\':\'\')+\'"><td>\'+esc(modeNames[r.mode]||r.mode)+\'</td>\'+(aggregate?\'<td>\'+esc(r.n_completed??\'—\')+\'</td>\':\'\');for(const k of [\'DA\',\'IA\',\'EFF\',\'CPV\',\'InfoMgmt\'])h+=\'<td>\'+fmt((r.scores||{})[k])+\'</td>\';h+=\'</tr>\';}return h+\'</tbody></table></div>\';}\nfunction renderScores(){let h=\'<div class="notice">Whole-episode evaluation. Scores stay fixed while you replay the conversation.</div><div class="metrics-grid">\';for(const k of [\'DA\',\'IA\',\'EFF\',\'CPV\',\'InfoMgmt\']){const v=(episode.scores||{})[k];h+=\'<div class="metric-card \'+(k===\'CPV\'?\'warn\':\'\')+\'"><div class="metric-key"><span>\'+k+\'</span><span>\'+(k===\'CPV\'?\'lower is better\':\'higher is better\')+\'</span></div><div class="metric-value">\'+fmt(v)+\'</div><div class="metric-track"><div class="metric-fill" style="width:\'+(typeof v===\'number\'?Math.max(0,Math.min(1,v))*100:0)+\'%"></div></div></div>\';}h+=\'</div><div class="score-note">\'+esc(episode.status||\'\')+\'</div><div class="section-label">This scenario · all methods</div>\'+comparison(group().filter(e=>String(e.scenario_id)===scenario),false);const summaries=(DATA.summaries||[]).filter(s=>s.experiment===experiment);if(summaries.length)h+=\'<div class="section-label">Experiment averages · all sampled scenarios</div>\'+comparison(summaries,true)+\'<p class="score-note">Values from the saved summary.csv. These are the averages shown by your runner.</p>\';if(episode.warnings?.length)h+=\'<div class="notice">\'+esc(episode.warnings.join(\' \'))+\'</div>\';h+=\'<div class="section-label">Saved evaluator output</div>\';for(const [name,doc] of Object.entries(episode.metric_documents||{})){if(doc!=null)h+=\'<details class="record"><summary>\'+esc(name)+\' · metric record</summary><pre>\'+esc(JSON.stringify(doc,null,2))+\'</pre></details>\';}h+=\'<div class="section-label">Gold evaluator targets</div><p class="score-note">Scoring targets hidden from acting agents; these are not observed final knowledge states.</p>\';for(const a of episode.agents)h+=\'<details class="record"><summary>\'+esc(a.role)+\'</summary><pre>\'+esc(JSON.stringify(a.post_interaction_knowledge||{},null,2))+\'</pre></details>\';return h;}\nfunction renderPanel(force){const key=[episode.id,viewer,tab,profileRole,tab===\'transcript\'?step:\'\'].join(\'|\');if(!force&&key===lastRenderedKey)return;lastRenderedKey=key;const body=$(\'panelBody\');body.innerHTML=tab===\'transcript\'?renderTranscript():tab===\'knowledge\'?renderKnowledge():renderScores();$(\'panelHint\').textContent=tab===\'transcript\'?step+\' visible actions\':tab===\'knowledge\'?\'Initial facts\':\'Full episode\';body.querySelectorAll(\'[data-jump]\').forEach(b=>b.addEventListener(\'click\',()=>{pause();step=Number(b.dataset.jump);render();}));const ps=$(\'profileSelect\');if(ps)ps.addEventListener(\'change\',()=>{profileRole=ps.value;renderPanel(true);});if(tab===\'transcript\')body.scrollTop=body.scrollHeight;else body.scrollTop=0;}\nfunction render(){renderStage();renderTabs();renderPanel(false);updatePlay();}\nfunction updatePlay(){$(\'playButton\').innerHTML=icon(timer?\'pause\':\'play\')+\'<span>\'+(timer?\'Pause\':step>=visible.length&&visible.length?\'Replay\':\'Play\')+\'</span>\';}\nfunction pause(){if(timer){clearInterval(timer);timer=null;}updatePlay();}\nfunction play(){if(!visible.length)return;if(timer){pause();renderStage();return;}if(step>=visible.length)step=0;if(step===0)step=1;timer=setInterval(()=>{if(step>=visible.length){pause();renderStage();return;}step++;if(step>=visible.length)pause();render();},speed);render();}\nfunction move(delta){pause();step=Math.max(0,Math.min(visible.length,step+delta));render();}\n$(\'experimentSelect\').addEventListener(\'change\',()=>changeSelection(()=>{experiment=$(\'experimentSelect\').value;mode=modes()[0];}));$(\'scenarioSelect\').addEventListener(\'change\',()=>changeSelection(()=>scenario=$(\'scenarioSelect\').value));$(\'perspectiveSelect\').addEventListener(\'change\',()=>changeSelection(()=>viewer=$(\'perspectiveSelect\').value));$(\'timeline\').addEventListener(\'input\',()=>{pause();step=Number($(\'timeline\').value);render();});$(\'playButton\').addEventListener(\'click\',play);$(\'previousButton\').addEventListener(\'click\',()=>move(-1));$(\'nextButton\').addEventListener(\'click\',()=>move(1));$(\'restartButton\').addEventListener(\'click\',()=>{pause();step=0;render();});$(\'speedSelect\').addEventListener(\'change\',()=>{const wasPlaying=!!timer;pause();speed=Number($(\'speedSelect\').value);if(wasPlaying)play();});document.querySelectorAll(\'[data-tab]\').forEach(b=>b.addEventListener(\'click\',()=>{if(viewer&&b.dataset.tab===\'scores\')return;tab=b.dataset.tab;renderTabs();renderPanel(true);}));\nfunction openHelp(){pause();$(\'helpOverlay\').classList.remove(\'hidden\');$(\'closeHelp\').focus();}function closeHelp(){$(\'helpOverlay\').classList.add(\'hidden\');$(\'helpButton\').focus();}$(\'helpButton\').addEventListener(\'click\',openHelp);$(\'detailsButton\').addEventListener(\'click\',openHelp);$(\'closeHelp\').addEventListener(\'click\',closeHelp);$(\'helpOverlay\').addEventListener(\'click\',e=>{if(e.target===$(\'helpOverlay\'))closeHelp();});$(\'fullscreenButton\').addEventListener(\'click\',async()=>{try{if(document.fullscreenElement)await document.exitFullscreen();else await document.documentElement.requestFullscreen();}catch(e){$(\'fullscreenButton\').title=\'Use your browser fullscreen command.\';}});document.addEventListener(\'keydown\',e=>{if(e.key===\'Escape\'&&!$(\'helpOverlay\').classList.contains(\'hidden\')){closeHelp();return;}if(!$(\'helpOverlay\').classList.contains(\'hidden\'))return;if([\'INPUT\',\'SELECT\',\'TEXTAREA\'].includes(document.activeElement.tagName))return;if(e.code===\'Space\'&&document.activeElement.tagName===\'BUTTON\')return;if(e.code===\'Space\'){e.preventDefault();play();}else if(e.key===\'ArrowRight\'){e.preventDefault();move(1);}else if(e.key===\'ArrowLeft\'){e.preventDefault();move(-1);}});document.addEventListener(\'visibilitychange\',()=>{if(document.hidden)pause();});\nselectEpisode();rebuildSelectors();render();\n})();\n</script>\n</body>\n</html>\n'


def render_html(payload: dict) -> str:
    """Embed JSON as inert script text, including messages containing </script>."""
    serialized = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    for source, escaped in (
        ("&", "\\u0026"), ("<", "\\u003c"), (">", "\\u003e"),
        ("\u2028", "\\u2028"), ("\u2029", "\\u2029"),
    ):
        serialized = serialized.replace(source, escaped)
    return HTML_TEMPLATE.replace("__SOTOPIA_DATA__", serialized, 1)


def main() -> int:
    import argparse
    import http.server
    import sys
    import threading
    import webbrowser

    parser = argparse.ArgumentParser(
        description="Replay saved SOTOPIA-ToM runs with cosmetic avatars. No API calls or extra packages.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--root", type=Path, default=Path("outputs/nim_n4_seed42"),
                        help="Experiment folder, one mode folder, or individual scenario folder")
    parser.add_argument("--port", type=int, default=8504, help="Local web server port")
    parser.add_argument("--no-open", action="store_true", help="Do not open a browser automatically")
    parser.add_argument("--export", type=Path, metavar="HTML_FILE",
                        help="Write one self-contained offline HTML file and exit")
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    if not root.is_dir():
        parser.error(f"Results folder does not exist: {root}\nPass --root with your experiment output folder.")
    payload = build_payload(root)
    if not payload["episodes"]:
        print(f"No readable conversations found under {root}", file=sys.stderr)
        print("Look for a folder containing spec.json beside transcript.jsonl.", file=sys.stderr)
        for warning in payload["warnings"]:
            print(f"  {warning}", file=sys.stderr)
        return 2

    count = len(payload["episodes"])
    print(f"Loaded {count} saved conversation(s) from {root}", flush=True)
    for warning in payload["warnings"]:
        print(f"Note: {warning}", flush=True)

    if args.export:
        destination = args.export.expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(render_html(payload), encoding="utf-8")
        print(f"Exported offline replay: {destination}", flush=True)
        print("The HTML includes all recorded private messages and evaluator details; perspectives are display filters.", flush=True)
        if not args.no_open:
            webbrowser.open(destination.as_uri())
        return 0

    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
                return
            if path not in ("/", "/index.html"):
                self.send_error(404)
                return
            try:
                body = render_html(build_payload(root)).encode("utf-8")
            except (OSError, ValueError, RecursionError):
                self.send_error(500, "Could not read the saved results. Check the results folder.")
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; base-uri 'none'; frame-ancestors 'none'")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, format, *values):
            return

    try:
        server = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    except OSError as exc:
        print(f"Could not start the local viewer: {exc}", file=sys.stderr)
        print("Try a different port, for example --port 8505.", file=sys.stderr)
        return 2
    server.daemon_threads = True
    address = f"http://127.0.0.1:{server.server_port}"
    print(f"Open {address}", flush=True)
    print("No model calls. Press Ctrl+C to stop the viewer.", flush=True)
    if not args.no_open:
        opener = threading.Timer(0.4, lambda: webbrowser.open(address))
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
