"""Streamlit front end for the Christmas Trivia RAG.

Run locally:   streamlit run app.py
Deploy free:   Hugging Face Spaces (Streamlit SDK) or Streamlit Community Cloud
Cost:          $0 — retrieval is local TF-IDF, no API keys, no token charges.
"""

import streamlit as st

from rag import Index, answer, load_corpus

st.set_page_config(page_title="Christmas Trivia RAG", page_icon="🎄")
st.title("🎄 Christmas Trivia RAG")
st.caption(
    "Ask about where traditions started, Christmas in Canada around 1980, "
    "or how the world celebrates. Every answer cites its source document — "
    "and if it's not in the documents, it says so instead of guessing."
)

@st.cache_resource
def get_index() -> Index:
    return Index(load_corpus())

EXAMPLES = [
    "When did the Christmas tree tradition start?",
    "How was Christmas celebrated in Canada in 1980?",
    "Why does Santa have a Canadian postal code?",
    "Which country eats KFC at Christmas?",
    "What is the stock price of Santa's workshop?",  # should refuse
]

question = st.text_input("Your question", placeholder=EXAMPLES[0])
cols = st.columns(len(EXAMPLES))
for col, ex in zip(cols, EXAMPLES):
    if col.button(ex, use_container_width=True):
        question = ex

if question:
    result = answer(question, get_index())
    if result["refused"]:
        st.warning(result["text"])
    else:
        st.markdown(result["text"])
        st.markdown("**Sources**")
        for c in result["citations"]:
            st.markdown(f"- `{c['source']}` — {c['title']} (match {c['score']})")
    st.caption(f"Retrieval confidence: {result['score']}")
