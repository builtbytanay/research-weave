import asyncio

import streamlit as st
from dotenv import load_dotenv

from research_weave.agent import research
from research_weave.export import export_markdown

load_dotenv()
st.set_page_config(page_title="Research Weave", page_icon="🔎", layout="wide")
st.markdown("<style>.block-container{max-width:1050px;padding-top:3rem}"
            "h1{letter-spacing:-2px}div.stButton>button{border-radius:10px}</style>",
            unsafe_allow_html=True)
st.caption("RESEARCH WEAVE   /   MCP + LANGGRAPH")
st.title("Follow the sources.")
st.write("Turn a question into a source-linked research brief, with every tool call visible.")
with st.sidebar:
    st.header("Research workspace")
    mode = st.radio("Mode", ["Offline demo", "Live research"])
    st.caption("Live: OpenAI + English Wikipedia. Your topic and retrieved text are sent to OpenAI.")
    st.divider()
    st.markdown("**Workflow**\n\nQuestion → LangGraph → MCP tools → Cited brief")
    st.caption("Local, single-user app. Research history is kept only in this browser session.")
    if st.button("Clear report"):
        st.session_state.pop("result", None)
        st.rerun()
demo = mode == "Offline demo"
if demo:
    st.info("Offline demo runs a real MCP tool through LangGraph using a bundled RAG sample. "
            "No API key or external lookup is needed.")
with st.form("research"):
    topic = st.text_area("What would you like to understand?", max_chars=1000,
                         value="What is retrieval-augmented generation?",
                         height=100, disabled=demo)
    submitted = st.form_submit_button("Generate research brief", type="primary")
if submitted:
    st.session_state.pop("result", None)
    try:
        with st.spinner("Reading sources and composing your brief…"):
            st.session_state.result = asyncio.run(research(topic, demo=demo))
    except Exception:  # noqa: BLE001 — UI boundary also handles MCP exception groups.
        st.error("Research could not finish. Check your .env API key, model access and internet "
                 "connection, then retry. Offline demo works without these.")
if "result" in st.session_state:
    result = st.session_state.result
    st.text(result["topic"])
    st.caption(f"{result['mode']} · Created {result['created_at']} (UTC)")
    st.markdown(result["report"])
    st.download_button("Download brief (.md)", export_markdown(result),
                       "research-brief.md", "text/markdown")
    with st.expander("Inspect MCP tool calls"):
        st.json(result["trace"])
else:
    a, b, c = st.columns(3)
    a.metric("01 · Discover", "Find sources")
    b.metric("02 · Examine", "Read evidence")
    c.metric("03 · Synthesize", "Build a brief")
st.divider()
st.caption("AI-generated briefs may contain errors. Verify citations. Wikipedia is background "
           "material, not a substitute for primary literature.")
