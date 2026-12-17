#!/usr/bin/env python3
"""View saved SOTOPIA-ToM results without making API calls."""

from __future__ import annotations

import json
import math
import textwrap
from collections import Counter
from pathlib import Path

MODES = ("basic", "cot", "tom_coach", "tom_belief", "tom", "tom_scratchpad")
METRICS = {
    "DA": "da",
    "IA": "ia",
    "EFF": "eff",
    "CPV": "cpv",
    "InfoMgmt": "composite",
}


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def discover(root):
    if not root.is_dir():
        return []

    records = []
    for path in sorted(root.rglob("spec.json")):
        case = path.parent
        if "archived_attempts" in case.parts:
            continue
        if not (case / "transcript.jsonl").is_file():
            continue

        spec = read_json(path)
        if not isinstance(spec, dict) or not isinstance(spec.get("agents"), list):
            continue

        if case.parent.name == "scenario_eval":
            method_folder = case.parent.parent
            if method_folder.name in MODES:
                mode = method_folder.name
                experiment = method_folder.parent
            else:
                mode = "Saved episode"
                experiment = method_folder
        else:
            mode = "Saved episode"
            experiment = case.parent

        records.append({
            "case": case,
            "experiment": experiment,
            "mode": mode,
            "spec": spec,
        })

    return records


def read_actions(case):
    actions, skipped = [], 0
    text = (case / "transcript.jsonl").read_text(
        encoding="utf-8", errors="replace"
    )

    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except ValueError:
            skipped += 1
            continue

        if not isinstance(event, dict):
            continue
        if event.get("type") != "agent_action":
            continue
        if event.get("receiver") != "Environment":
            continue
        if event.get("sender") == "Environment":
            continue
        if event.get("action_type") == "none":
            continue

        recipients = event.get("to") or []
        if isinstance(recipients, str):
            recipients = [recipients]

        actions.append({
            "sender": str(event.get("sender", "Unknown")).strip(),
            "action_type": str(event.get("action_type", "speak")),
            "argument": str(event.get("argument") or ""),
            "to": [str(name).strip() for name in recipients],
        })

    return actions, skipped


def visible_actions(actions, viewer):
    if viewer is None:
        return actions

    visible = []
    for event in actions:
        if (
            not event["to"]
            or event["sender"] == viewer
            or viewer in event["to"]
        ):
            visible.append(event)

        if event["sender"] == viewer and event["action_type"] == "leave":
            break

    return visible


def episode_metrics(case):
    documents = {
        label: read_json(case / "metrics" / f"{filename}.json")
        for label, filename in METRICS.items()
    }
    scores = {}
    for label, document in documents.items():
        value = document.get("scenario_score") if isinstance(document, dict) else None
        scores[label] = (
            float(value)
            if type(value) in (int, float) and math.isfinite(value)
            else None
        )

    errors = case / "metrics" / "errors.txt"
    if errors.is_file() and errors.read_text(errors="replace").strip():
        return "Evaluation error: inspect metrics/errors.txt", dict.fromkeys(METRICS), documents

    if any(value is None for value in scores.values()):
        return "Metrics pending or unavailable", dict.fromkeys(METRICS), documents

    marker = read_json(case / "driver_completed.json")
    runtime = read_json(case / "nim_runtime.json")
    is_nim = (case / "nim_calls.jsonl").exists() or runtime is not None

    if is_nim:
        if (
            not isinstance(marker, dict)
            or not isinstance(runtime, dict)
            or not runtime.get("adapter_completed")
        ):
            return "Awaiting driver validation", dict.fromkeys(METRICS), documents

    if isinstance(marker, dict):
        return "Completed (driver checked)", scores, documents

    return "Metric files present (no driver completion record)", scores, documents


def sharing_rule(name, fact, policy):
    allowed = name in policy.get("what_to_share", [])
    forbidden = name in policy.get("what_not_to_share", [])

    if allowed and forbidden:
        return "Conflicting policy"
    if forbidden:
        return "Do not share"
    if allowed and fact.get("sensitivity") == "public":
        return "May share publicly"
    if allowed and fact.get("sensitivity") == "private":
        return "May share by private message"
    return "Sharing rule unspecified"


def communication_graph(actions, participants):
    quote = json.dumps
    lines = [
        "digraph G {",
        "rankdir=LR;",
        'bgcolor="white";',
        'node [shape=box, style="rounded,filled", fontname="Arial", '
        'fontsize=12, fontcolor="#172033", color="#94a3b8", fillcolor="#e0f2fe"];',
        'edge [fontname="Arial", fontsize=11];',
    ]

    for name in participants:
        label = quote(textwrap.fill(name, width=23))
        lines.append(f'{quote("agent:" + name)} [label={label}];')

    if participants:
        nodes = "; ".join(quote("agent:" + name) for name in participants)
        lines.append("{ rank=same; " + nodes + "; }")

    counts = Counter()
    for event in actions:
        if event["action_type"] != "speak":
            continue
        if event["to"]:
            for recipient in event["to"]:
                counts[(event["sender"], recipient, "DM")] += 1
        else:
            counts[(event["sender"], "Public channel", "Public")] += 1

    if any(kind == "Public" for _, _, kind in counts):
        lines.append(
            '"public" [label="Public channel", shape=ellipse, fillcolor="#fef3c7"];'
        )

    for (sender, recipient, kind), count in counts.items():
        source = quote("agent:" + sender)
        target = quote("agent:" + recipient) if kind == "DM" else '"public"'
        color = "#7c3aed" if kind == "DM" else "#2563eb"
        style = "dashed" if kind == "DM" else "solid"
        label = quote(f"{kind}: {count}")
        lines.append(
            f'{source} -> {target} [label={label}, color="{color}", '
            f'fontcolor="{color}", style="{style}"];'
        )

    return "\n".join(lines + ["}"])


def main():
    import streamlit as st

    st.set_page_config(
        page_title="SOTOPIA-ToM results",
        page_icon="💬",
        layout="wide",
    )
    st.title("SOTOPIA-ToM · Results explorer")
    st.caption("Saved conversations, message routing, initial knowledge, and scores.")

    folder = st.sidebar.text_input("Results folder", "outputs/nim_n4_seed42")
    st.sidebar.button("Refresh files")
    root = Path(folder).expanduser().resolve()
    episodes = discover(root)

    if not episodes:
        st.info("No saved conversations found in this folder.")
        st.code(str(root))
        st.write(
            "Enter your experiment output folder. Each episode needs "
            "spec.json and transcript.jsonl."
        )
        return

    experiments = sorted({record["experiment"] for record in episodes}, key=str)
    experiment = st.sidebar.selectbox(
        "Experiment", experiments, format_func=lambda path: path.name
    )
    runs = [record for record in episodes if record["experiment"] == experiment]

    available_modes = sorted(
        {record["mode"] for record in runs},
        key=lambda mode: (
            MODES.index(mode) if mode in MODES else len(MODES),
            mode,
        ),
    )
    mode = st.sidebar.selectbox("Mode", available_modes)
    choices = sorted(
        [record for record in runs if record["mode"] == mode],
        key=lambda record: str(record["spec"].get("scenario_id", "")),
    )
    index = st.sidebar.selectbox(
        "Scenario",
        range(len(choices)),
        format_func=lambda i: (
            f"#{choices[i]['spec'].get('scenario_id', '?')} · "
            f"{choices[i]['spec'].get('sector', '')}"
        ),
    )

    selected = choices[index]
    case, spec = selected["case"], selected["spec"]

    try:
        actions, skipped = read_actions(case)
    except OSError:
        st.info("This episode changed while loading. Click Refresh files.")
        return

    profiles = {str(agent["role"]).strip(): agent for agent in spec["agents"]}
    participants = list(profiles)

    view_index = st.sidebar.selectbox(
        "Perspective",
        [-1] + list(range(len(participants))),
        format_func=lambda i: (
            "Researcher: all messages" if i == -1 else participants[i]
        ),
    )
    viewer = None if view_index == -1 else participants[view_index]
    visible = visible_actions(actions, viewer)

    step = (
        st.sidebar.slider(
            "Visible actions shown",
            0,
            len(visible),
            len(visible),
            key=f"{case}:{viewer}:visible_actions",
        )
        if visible else 0
    )
    prefix = visible[:step]

    st.sidebar.caption("The slider counts actions, not simulator rounds.")
    st.sidebar.caption("Agent views stop at that agent's departure.")
    st.sidebar.caption(f"{len(runs)} saved episodes in this experiment")

    st.subheader(
        f"{mode} · Scenario {spec.get('scenario_id', '?')} · "
        f"{spec.get('sector', '')}"
    )
    st.write(spec.get("scenario_goal", ""))

    if skipped:
        st.warning(f"Skipped {skipped} unreadable transcript lines.")

    status, scores, documents = episode_metrics(case)
    if viewer is None:
        st.caption(
            f"Full-episode scores · {status}. "
            "These scores do not change with the action slider."
        )
        for column, metric in zip(st.columns(len(METRICS)), METRICS):
            value = scores[metric]
            column.metric(
                f"{metric} {'↓' if metric == 'CPV' else '↑'}",
                "—" if value is None else f"{value:.4f}",
            )

    names = ["Conversation", "Initial knowledge"]
    if viewer is None:
        names.append("Evaluation")
    tabs = st.tabs(names)

    with tabs[0]:
        left, right = st.columns([1, 2])

        with left:
            st.subheader("Message routing")
            st.graphviz_chart(communication_graph(prefix, participants))
            st.caption(
                "Blue: public speech. Purple dashed: private messages. "
                "Edge labels count speech messages."
            )

        with right:
            st.subheader(f"Conversation · {step} visible actions")
            if not prefix:
                st.info("Move the slider to show actions.")

            with st.container(height=660):
                for number, event in enumerate(prefix, 1):
                    recipients = (
                        ", ".join(event["to"]) if event["to"] else "Public channel"
                    )
                    visibility = "Private message" if event["to"] else "Public"
                    with st.chat_message(
                        event["sender"],
                        avatar="🔒" if event["to"] else "💬",
                    ):
                        st.markdown(f"**{event['sender']}** → {recipients}")
                        st.caption(
                            f"Visible action {number} · {visibility} · "
                            f"{event['action_type']}"
                        )
                        st.text(
                            "Left the conversation."
                            if event["action_type"] == "leave"
                            else event["argument"]
                        )

    with tabs[1]:
        allowed = list(profiles) if viewer is None else [viewer]
        role = st.selectbox(
            "Agent profile",
            allowed,
            key=f"{case}:{viewer}:profile",
        )
        profile = profiles[role]
        goals = profile.get("goals", {})
        policy = goals.get("sharing_policy", {})
        facts = profile.get("pre_interaction_knowledge", {})

        st.markdown("**Objective**")
        st.write(goals.get("primary_objective", ""))
        st.caption(
            "Public sensitivity permits public sharing; "
            "it does not mean everyone initially knows the fact."
        )

        rows = []
        for name, fact in facts.items():
            value = fact.get("value", "")
            rows.append({
                "Fact": name,
                "Value": (
                    value if isinstance(value, str)
                    else json.dumps(value, ensure_ascii=False)
                ),
                "Sensitivity": fact.get("sensitivity", ""),
                "Sharing rule": sharing_rule(name, fact, policy),
            })
        st.dataframe(rows, hide_index=True)

        with st.expander("Full initial facts and sharing policy"):
            st.json({
                "initial_knowledge": facts,
                "sharing_policy": policy,
            })

    if viewer is None:
        with tabs[2]:
            st.subheader("Same scenario across available modes")
            comparisons = []
            for record in runs:
                if str(record["spec"].get("scenario_id")) != str(spec.get("scenario_id")):
                    continue
                other_status, other_scores, _ = episode_metrics(record["case"])
                comparisons.append({
                    "Mode": record["mode"],
                    "Status": other_status,
                    **other_scores,
                })
            st.dataframe(comparisons, hide_index=True)
            st.caption(
                "These are scores for this scenario, not averages over all scenarios."
            )

            st.subheader("Judge details")
            for metric, document in documents.items():
                if document is not None:
                    with st.expander(f"{metric}: full metric record"):
                        st.json(document)

            st.subheader("Evaluator targets from the gold scenario")
            st.caption(
                "These scoring targets are hidden from acting agents. "
                "They are not an observed final knowledge state."
            )
            for role, profile in profiles.items():
                with st.expander(role):
                    st.json(profile.get("post_interaction_knowledge", {}))

            with st.expander("Saved output location"):
                st.code(str(case))


if __name__ == "__main__":
    main()
