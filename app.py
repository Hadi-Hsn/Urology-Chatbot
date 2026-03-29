"""Streamlit chat UI for the urology patient assistant."""

import streamlit as st
from rag import load_knowledge_base
from agent import chat

st.set_page_config(
    page_title="Urology Patient Assistant",
    page_icon="🏥",
    layout="centered",
)

st.title("Urology Pre-Op & Post-Op Assistant")
st.caption(
    "Ask questions about your urology procedure — recovery, symptoms, medications, and more."
)


@st.cache_resource(show_spinner="Loading knowledge base and building embeddings...")
def init_kb():
    return load_knowledge_base()


# ---------- Init ----------
try:
    faiss_index, qa_data, openai_client = init_kb()
except Exception as e:
    st.error(
        f"Failed to initialize: {e}\n\n"
        "Make sure your `.env` file contains a valid `OPENAI_API_KEY`."
    )
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []
if "sources_history" not in st.session_state:
    st.session_state.sources_history = []

# ---------- Render chat history ----------
for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        # Show sources for assistant messages
        if msg["role"] == "assistant" and i < len(st.session_state.sources_history):
            sources = st.session_state.sources_history[i]
            if sources:
                with st.expander("Sources used", expanded=False):
                    for s in sources:
                        if s["type"] == "knowledge_base":
                            st.markdown(
                                f"- **Knowledge Base** (score: {s['score']:.2f}): {s['question'][:100]}..."
                            )
                        elif s["type"] == "web":
                            st.markdown(f"- **Web**: [{s['title']}]({s['url']})")

# ---------- User input ----------
if user_input := st.chat_input("Ask a question about your urology procedure..."):
    # Display user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    # Add placeholder for source alignment
    st.session_state.sources_history.append(None)
    with st.chat_message("user"):
        st.markdown(user_input)

    # Get agent response
    with st.chat_message("assistant"):
        with st.spinner("Researching your question..."):
            reply, sources = chat(
                messages=st.session_state.messages,
                faiss_index=faiss_index,
                qa_data=qa_data,
                openai_client=openai_client,
            )
        st.markdown(reply)
        if sources:
            with st.expander("Sources used", expanded=False):
                for s in sources:
                    if s["type"] == "knowledge_base":
                        st.markdown(
                            f"- **Knowledge Base** (score: {s['score']:.2f}): {s['question'][:100]}..."
                        )
                    elif s["type"] == "web":
                        st.markdown(f"- **Web**: [{s['title']}]({s['url']})")

    st.session_state.messages.append({"role": "assistant", "content": reply})
    st.session_state.sources_history.append(sources)

# ---------- Sidebar ----------
with st.sidebar:
    st.header("About")
    st.markdown(
        """
This assistant helps urology patients with **pre-operative** and **post-operative** questions.

**Procedures covered include:**
- TURP, Urolift, Rezum, Aquablation
- Laser Enucleation / GreenLight PVP
- Simple Prostatectomy
- Ureteroscopy / ESWL
- Radical Prostatectomy / Cystectomy
- Penile Prosthesis, Hydrocele, Circumcision
- And more...

**How it works:**
1. Searches a curated Q&A knowledge base
2. Verifies against authoritative medical sources
3. Provides sourced, safety-aware answers
"""
    )
    st.divider()
    st.markdown(
        "⚠️ **Disclaimer:** This tool provides general information only. "
        "It is not a substitute for professional medical advice, diagnosis, or treatment. "
        "Always consult your healthcare provider."
    )
    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.session_state.sources_history = []
        st.rerun()
