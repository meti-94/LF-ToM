import json
from collections import Counter
from pathlib import Path
from textwrap import fill

import streamlit as st

st.set_page_config(page_title="SOTOPIA-ToM viewer", layout="wide")
st.title("SOTOPIA-ToM conversation viewer")

root = Path(
    st.sidebar.text_input("Results folder", "outputs")
).expanduser()

runs = sorted(
    p.parent
    for p in root.rglob("spec.json")
    if (p.parent / "transcript.jsonl").is_file()
)

if not runs:
    st.info("No saved runs found. Set Results folder to your output directory.")
    st.stop()

folder = st.sidebar.selectbox("Saved run", runs, format_func=str)

try:
    spec = json.loads((folder / "spec.json").read_text(encoding="utf-8"))
    records = [
        json.loads(line)
        for line in (folder / "transcript.jsonl")
        .read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
except (OSError, ValueError) as exc:
    st.error(f"Cannot read this run: {exc}")
    st.stop()

agents = spec["agents"]
names = [a["role"] for a in agents]

actions = [
    m for m in records
    if m.get("type") == "agent_action"
    and m.get("receiver") == "Environment"
    and m.get("action_type") != "none"
]

viewer = st.sidebar.selectbox(
    "Perspective",
    [None] + names,
    format_func=lambda name: (
        "Researcher: all agents" if name is None else name
    ),
)

visible = [
    m for m in actions
    if viewer is None
    or not m.get("to")
    or m["sender"] == viewer
    or viewer in (m.get("to") or [])
]

st.caption(
    f"Scenario {spec['scenario_id']} | {spec.get('sector', '')}"
)
st.write(spec["scenario_goal"])

count = (
    st.sidebar.slider(
        "Visible actions to display",
        min_value=0,
        max_value=len(visible),
        value=len(visible),
        key=f"{folder}:{viewer}",
    )
    if visible else 0
)
shown = visible[:count]

with st.expander("Initial knowledge and goals"):
    for agent in agents:
        if viewer is not None and agent["role"] != viewer:
            continue

        st.subheader(agent["role"])
        st.write(agent.get("goals", {}).get("primary_objective", ""))
        st.json({
            "initial_knowledge": agent["pre_interaction_knowledge"],
            "sharing_policy": agent.get("goals", {}).get("sharing_policy", {}),
        })

st.subheader("Communication graph")

edges = Counter()
for message in shown:
    recipients = message.get("to") or [
        name for name in names if name != message["sender"]
    ]
    channel = "DM" if message.get("to") else "Public"
    for recipient in recipients:
        edges[(message["sender"], recipient, channel)] += 1

q = json.dumps
dot = [
    "digraph {",
    "rankdir=LR;",
    'graph [bgcolor="white"];',
    'node [shape=box, style="rounded,filled", '
    'fillcolor="white", fontcolor="black"];',
    'edge [color="black", fontcolor="black"];',
]

for name in names:
    dot.append(f"{q(name)} [label={q(fill(name, 24))}];")

for (sender, recipient, channel), number in edges.items():
    style = "dashed" if channel == "DM" else "solid"
    dot.append(
        f"{q(sender)} -> {q(recipient)} "
        f"[label={q(f'{channel}: {number}')}, style={style}];"
    )

dot.append("}")
st.graphviz_chart("\n".join(dot))
st.caption("Dashed edges: private messages. Edge labels count visible actions.")

st.subheader("Conversation")

if not shown:
    st.info("No visible actions at this playback position.")

for number, message in enumerate(shown, start=1):
    recipients = message.get("to") or []
    destination = ", ".join(recipients) if recipients else "Everyone"
    channel = "PRIVATE" if recipients else "PUBLIC"

    with st.chat_message(message["sender"]):
        st.caption(
            f"{number}. {message['sender']} → {destination} | {channel}"
        )
        if message["action_type"] != "speak":
            st.caption(f"Action: {message['action_type']}")
        st.text(message.get("argument") or "(No text)")
