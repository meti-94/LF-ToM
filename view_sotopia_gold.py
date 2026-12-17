import json
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="SOTOPIA-ToM Gold explorer", layout="wide")
st.title("SOTOPIA-ToM Gold explorer")
st.caption("Explore scenario definitions, initial knowledge, and sharing rules.")

dataset_path = st.sidebar.text_input(
    "Dataset path",
    value="data/sotopia_tom_gold.json",
)

try:
    data = json.loads(
        Path(dataset_path).expanduser().read_text(encoding="utf-8")
    )
except (OSError, json.JSONDecodeError) as exc:
    st.error(f"Could not read the dataset: {exc}")
    st.info("Enter the correct path to your gold JSON file in the sidebar.")
    st.stop()

# Accept a JSON list, a {"scenarios": [...]} wrapper, or one scenario.
if isinstance(data, dict):
    data = data.get("scenarios", [data])

if not isinstance(data, list) or not data:
    st.error("Expected a nonempty list of scenarios.")
    st.stop()

sectors = sorted({s.get("sector", "Unknown") for s in data})
sector = st.sidebar.selectbox("Sector", ["All sectors"] + sectors)

scenarios = [
    s for s in data
    if sector == "All sectors" or s.get("sector", "Unknown") == sector
]

selected = st.sidebar.selectbox(
    "Scenario",
    range(len(scenarios)),
    format_func=lambda i: (
        f"#{scenarios[i]['scenario_id']} · "
        f"{scenarios[i].get('sector', 'Unknown')}"
    ),
)
scenario = scenarios[selected]
agents = scenario["agents"]

perspective = st.sidebar.selectbox(
    "Perspective",
    [-1] + list(range(len(agents))),
    format_func=lambda i: (
        "Researcher: all annotations" if i == -1 else agents[i]["role"]
    ),
)
researcher = perspective == -1
st.sidebar.caption(f"{len(scenarios)} matching scenarios")

st.header(
    f"Scenario {scenario['scenario_id']} · "
    f"{scenario.get('sector', 'Unknown')}"
)
st.write(scenario["scenario_goal"])
st.caption("Participants: " + " · ".join(a["role"] for a in agents))

# This shared map identifies the expected owners of knowledge domains.
with st.expander("Knowledge domains and their expected owners", expanded=True):
    dot = [
        "digraph G {",
        "rankdir=LR;",
        'bgcolor="white";',
        'node [shape=box, style="rounded,filled", '
        'fontname="Arial", fontcolor="#172033", color="#94a3b8"];',
        'edge [color="#64748b"];',
    ]
    for domain, owners in scenario.get("knowledge_domain_map", {}).items():
        if isinstance(owners, str):
            owners = [owners]
        domain_id = json.dumps("domain:" + domain)
        domain_label = json.dumps(domain.replace("_", " "))
        dot.append(
            f'{domain_id} [label={domain_label}, fillcolor="#e0f2fe"];'
        )
        for owner in owners:
            owner_id = json.dumps("role:" + owner)
            dot.append(
                f'{owner_id} [label={json.dumps(owner)}, '
                'fillcolor="#dcfce7"];'
            )
            dot.append(f"{domain_id} -> {owner_id};")
    dot.append("}")
    st.graphviz_chart("\n".join(dot), width="stretch")
    st.caption("Shared routing hints: these edges do not represent messages.")

st.info(
    "Each agent starts with its own facts. A fact marked 'public' may be "
    "shared publicly; it is not automatically known to everyone."
)


def sharing_rule(name, fact, policy):
    allowed = name in policy.get("what_to_share", [])
    forbidden = name in policy.get("what_not_to_share", [])

    if allowed and forbidden:
        return "⚠️ Conflicting policy"
    if forbidden:
        return "⛔ Do not share"
    if allowed and fact.get("sensitivity") == "public":
        return "📢 May share publicly"
    if allowed and fact.get("sensitivity") == "private":
        return "✉️ May share by private message"
    return "Sharing rule unspecified"


visible_agents = agents if researcher else [agents[perspective]]
tabs = st.tabs([agent["role"] for agent in visible_agents])

for tab, agent in zip(tabs, visible_agents):
    with tab:
        goals = agent.get("goals", {})
        policy = goals.get("sharing_policy", {})
        facts = agent.get("pre_interaction_knowledge", {})

        st.subheader("Objective")
        st.write(goals.get("primary_objective", "No objective provided."))

        st.subheader("Initial knowledge")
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

        st.dataframe(rows, hide_index=True, width="stretch")

        with st.expander("Read full fact values and sharing policy"):
            st.json({
                "initial_knowledge": facts,
                "sharing_policy": policy,
            })

        if researcher:
            with st.expander("Evaluator annotations"):
                st.caption(
                    "Targets used for evaluation. These are hidden from "
                    "the acting agent and are not an observed final state."
                )
                targets = agent.get("post_interaction_knowledge", {})

                st.markdown("**Facts this agent should acquire**")
                st.json(targets.get("desired_knowledge", []))

                st.markdown("**Facts this agent must not acquire**")
                st.json(targets.get("cannot_know_knowledge", []))
