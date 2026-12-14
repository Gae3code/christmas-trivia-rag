"""Streamlit front end for the Christmas Trivia RAG.

Run locally:   streamlit run app.py
Deploy free:   Streamlit Community Cloud
Cost:          $0 — retrieval is local TF-IDF, no API keys, no token charges.
"""

import streamlit as st

from rag import Index, answer, load_corpus

st.set_page_config(page_title="Christmas Trivia RAG", page_icon="🎄")

# --- Festive animated banner: Santa's sleigh rides across the sky ---
st.markdown(
    """
    <style>
      .santa-sky {
        position: relative;
        height: 120px;
        overflow: hidden;
        border-radius: 16px;
        background: linear-gradient(180deg, #0b1d3a 0%, #16305e 55%, #2b4a7a 100%);
        margin-bottom: 0.5rem;
      }
      .santa-moon {
        position: absolute;
        top: 14px;
        right: 28px;
        width: 44px;
        height: 44px;
        border-radius: 50%;
        background: #fdf6d8;
        box-shadow: 0 0 24px 8px rgba(253, 246, 216, 0.55);
      }
      .santa-star {
        position: absolute;
        color: #ffffff;
        opacity: 0.85;
        animation: twinkle 1.8s ease-in-out infinite alternate;
      }
      @keyframes twinkle {
        from { opacity: 0.25; transform: scale(0.85); }
        to   { opacity: 1;    transform: scale(1.15); }
      }
      .santa-sleigh {
        position: absolute;
        top: 34px;
        left: -260px;
        font-size: 44px;
        white-space: nowrap;
        animation: sleigh-ride 14s linear infinite;
        filter: drop-shadow(0 4px 6px rgba(0, 0, 0, 0.45));
      }
      @keyframes sleigh-ride {
        0%   { transform: translateX(0) translateY(0); }
        25%  { transform: translateX(32vw) translateY(-10px); }
        50%  { transform: translateX(58vw) translateY(4px); }
        75%  { transform: translateX(84vw) translateY(-8px); }
        100% { transform: translateX(115vw) translateY(0); }
      }
      .santa-snow {
        position: absolute;
        bottom: 0;
        left: 0;
        right: 0;
        height: 22px;
        background: radial-gradient(ellipse at 20% 100%, #ffffff 0 38%, transparent 39%),
                    radial-gradient(ellipse at 55% 100%, #ffffff 0 42%, transparent 43%),
                    radial-gradient(ellipse at 85% 100%, #ffffff 0 36%, transparent 37%);
        opacity: 0.95;
      }
      .fact-label {
        font-weight: 600;
        margin: 0.75rem 0 0.25rem 0;
      }
    </style>
    <div class="santa-sky" aria-label="Santa Claus riding in his sleigh pulled by reindeer across a starry night sky">
      <div class="santa-moon"></div>
      <span class="santa-star" style="top:16px; left:8%;">✦</span>
      <span class="santa-star" style="top:34px; left:22%; animation-delay:.4s;">✦</span>
      <span class="santa-star" style="top:12px; left:42%; animation-delay:.8s;">✦</span>
      <span class="santa-star" style="top:40px; left:62%; animation-delay:.2s;">✦</span>
      <span class="santa-star" style="top:18px; left:78%; animation-delay:1s;">✦</span>
      <div class="santa-sleigh">🦌🦌🦌🛷🎅</div>
      <div class="santa-snow"></div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.title("🎄 Christmas Trivia RAG")
st.caption(
    "Ask about where traditions started, Christmas in Canada around 1980, "
    "or how the world celebrates. Every answer cites its source document — "
    "and if it's not in the documents, it says so instead of guessing."
)


@st.cache_resource
def get_index() -> Index:
    return Index(load_corpus())


INTERESTING_FACTS = [
    "Why does Santa have a Canadian postal code?",
    "When did the Christmas tree tradition start?",
    "Why does Santa stay at the North Pole?",
    "Which country eats KFC at Christmas?",
    "What is the stock price of Santa's workshop?",
]

if "question" not in st.session_state:
    st.session_state.question = ""

st.markdown(
    '<p class="fact-label">✨ Interesting facts — tap one to try it:</p>',
    unsafe_allow_html=True,
)
cols = st.columns(len(INTERESTING_FACTS))
for col, fact in zip(cols, INTERESTING_FACTS):
    if col.button(fact, use_container_width=True):
        st.session_state.question = fact

question = st.text_input(
    "Your question",
    value=st.session_state.question,
    placeholder="e.g. Why does Santa have a Canadian postal code?",
)
if question:
    st.session_state.question = question
    result = answer(question, get_index())
    if result["refused"]:
        st.warning(result["text"])
    else:
        st.markdown(result["text"])
        st.markdown("**Sources**")
        for c in result["citations"]:
            st.markdown(f"- `{c['source']}` — {c['title']} (match {c['score']})")
    st.caption(f"Retrieval confidence: {result['score']}")
