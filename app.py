"""Streamlit front end for the agent workflow (runs fully offline).

    pip install -r requirements-app.txt && streamlit run app.py
"""
import streamlit as st

from support_rag.agents import build_graph

st.set_page_config(page_title="Multi-Agent RAG Platform", layout="wide")
st.title("Multi-Agent RAG Platform for Support Operations")
st.caption("Sample knowledge base of 30 synthetic support articles. Answers are built only from retrieved passages.")


@st.cache_resource
def load_graph():
    return build_graph()


graph = load_graph()
query = st.text_input("Ask a support question or paste a ticket", "How do I reset my password?")
if query:
    out = graph.run(query)
    left, right = st.columns([2, 1])
    with left:
        st.subheader("Handed to a human" if out["route"] == "human_handoff" else "Answer")
        st.write(out["answer"])
        for c in out.get("citations") or []:
            st.write(f"[{c['n']}] {c['title']}")
        if out.get("reasons"):
            st.info("; ".join(out["reasons"]))
    with right:
        st.json({"triage": out["triage"], "groundedness": out.get("groundedness"),
                 "extraction": {k: v for k, v in out["extraction"].items() if v}})
        st.write("Agent trace:", " -> ".join(f"{t['node']} ({t['ms']} ms)" for t in out["trace"]))
    st.subheader("Retrieved passages")
    for h in out["hits"]:
        st.write(f"**{h['title']}** (relevance {h['relevance']:.2f}, dense {h['dense']:.2f}, bm25 {h['bm25']:.2f})")
