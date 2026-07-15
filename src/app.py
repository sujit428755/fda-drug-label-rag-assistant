"""
Streamlit UI for the FDA Drug Label RAG Assistant.

Run locally with:
    export GROQ_API_KEY=gsk_...
    streamlit run src/app.py
"""
import streamlit as st
from retrieve import Retriever
from generate import answer_question

st.set_page_config(page_title="FDA Drug Label RAG Assistant", page_icon="💊", layout="wide")


@st.cache_resource
def load_retriever():
    return Retriever()


retriever = load_retriever()

st.title("💊 FDA Drug Label RAG Assistant")
st.caption(
    "Ask questions about drug interactions, dosing, contraindications, and warnings. "
    "Answers are grounded only in the indexed FDA drug labels below -- if it's not in "
    "the labels, the assistant will say so instead of guessing."
)

with st.sidebar:
    st.subheader("Indexed drug labels")
    for d in retriever.list_drugs():
        st.markdown(f"- {d}")
    st.divider()
    st.subheader("About")
    st.markdown(
        "Retrieval: TF-IDF + cosine similarity over sectioned FDA labels "
        "(sourced from [DailyMed](https://dailymed.nlm.nih.gov), NIH/NLM, public domain).\n\n"
        "Generation: Groq API (Llama 3.3 70B), instructed to answer only from retrieved excerpts "
        "and to flag when something isn't in the provided labels.\n\n"
        "Requires `GROQ_API_KEY` set in your environment to generate answers."
    )
    api_key_input = st.text_input("Groq API key (optional, overrides env var)", type="password")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for s in msg["sources"]:
                    line = f"**{s['drug']}** — {s['section']} (relevance {s['score']:.2f})"
                    if s["url"]:
                        line += f"  \n{s['url']}"
                    st.markdown(line)

if prompt := st.chat_input("e.g. Can I take metformin with furosemide?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving relevant label sections and generating a grounded answer..."):
            try:
                result = answer_question(
                    prompt, retriever, api_key=api_key_input or None
                )
                st.markdown(result["answer"])
                if result["sources"]:
                    with st.expander("Sources"):
                        for s in result["sources"]:
                            line = f"**{s['drug']}** — {s['section']} (relevance {s['score']:.2f})"
                            if s["url"]:
                                line += f"  \n{s['url']}"
                            st.markdown(line)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result["sources"],
                })
            except Exception as e:
                error_msg = (
                    f"Error calling the generation model: {e}\n\n"
                    "Make sure `GROQ_API_KEY` is set (or entered in the sidebar) "
                    "and that this machine has network access to api.groq.com."
                )
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})
