"""Streamlit front end for the Christmas Trivia RAG.

Run locally:   streamlit run app.py
Deploy free:   Streamlit Community Cloud
Cost:          $0 — retrieval is local TF-IDF, no API keys, no token charges.

UI: a vintage storybook winter-night banner. Santa sits in a red sleigh
with gold trim and gift boxes, pulled left-to-right by reindeer attached
with reins, looping continuously across a moonlit sky over a snowy
village. Three winter-blue snowflake question buttons sit below it.
"""

import streamlit as st

from rag import Index, answer, load_corpus

st.set_page_config(page_title="Christmas Trivia RAG", page_icon="🎄")

# One reindeer, drawn facing right. Reused with different offsets/scales
# so the team reads as a single attached group, not separate icons.
_REINDEER = """
<g transform="translate({x},{y}) scale({s})">
  <!-- legs, galloping -->
  <path d="M18 38 L4 54 M26 40 L18 58 M52 40 L64 54 M58 38 L74 48"
        stroke="#5b3a24" stroke-width="5" stroke-linecap="round" fill="none"/>
  <!-- tail -->
  <path d="M6 22 Q-4 16 0 8 Q8 12 10 20 Z" fill="#7a4a2b"/>
  <!-- body -->
  <ellipse cx="38" cy="28" rx="34" ry="15" fill="#8a5a34"/>
  <ellipse cx="38" cy="33" rx="30" ry="10" fill="#a06a3e"/>
  <!-- neck + head -->
  <path d="M62 22 Q76 8 84 4 L92 12 Q82 22 72 32 Z" fill="#8a5a34"/>
  <ellipse cx="90" cy="10" rx="11" ry="7" fill="#96633a" transform="rotate(18 90 10)"/>
  <circle cx="100" cy="13" r="3.2" fill="#c0392b"/>
  <circle cx="88" cy="7" r="1.8" fill="#2b1a0e"/>
  <!-- antlers -->
  <path d="M84 2 Q78 -14 66 -20 M78 -8 Q68 -10 62 -18 M80 -12 Q76 -22 68 -28"
        stroke="#d9c39a" stroke-width="3" stroke-linecap="round" fill="none"/>
  <path d="M90 0 Q90 -16 82 -26 M88 -10 Q80 -14 76 -22"
        stroke="#d9c39a" stroke-width="3" stroke-linecap="round" fill="none"/>
  <!-- harness -->
  <path d="M58 16 Q64 28 58 42" stroke="#c0392b" stroke-width="4" fill="none"/>
  <circle cx="61" cy="30" r="3" fill="#f1c40f"/>
</g>
"""

_SLEIGH_SVG = """
<svg viewBox="0 0 640 170" xmlns="http://www.w3.org/2000/svg" role="img"
     aria-label="Santa Claus sitting in a red sleigh pulled by reindeer">
  <!-- reins: reindeer team attached to the sleigh -->
  <path d="M300 62 Q380 44 452 70" stroke="#f5d98b" stroke-width="2.5" fill="none"/>
  <path d="M300 78 Q385 66 452 82" stroke="#e8c877" stroke-width="2.5" fill="none"/>
  <path d="M205 70 Q330 52 452 74" stroke="#f5d98b" stroke-width="2" fill="none" opacity="0.8"/>

  {reindeer}

  <!-- gift boxes behind Santa -->
  <g>
    <rect x="520" y="52" width="34" height="30" rx="3" fill="#1e7a4f"/>
    <path d="M537 52 V82 M520 67 H554" stroke="#f1c40f" stroke-width="4"/>
    <rect x="548" y="62" width="28" height="24" rx="3" fill="#7d3c98"/>
    <path d="M562 62 V86 M548 74 H576" stroke="#f5d98b" stroke-width="3.5"/>
  </g>

  <!-- Santa, sitting in the sleigh: one figure, head joined to body -->
  <g>
    <!-- legs under the sleigh blanket -->
    <path d="M478 104 Q500 96 516 104 L512 118 L482 118 Z" fill="#8e2323"/>
    <!-- coat / torso -->
    <path d="M468 118 Q458 74 486 62 Q516 54 528 78 Q534 98 528 118 Z" fill="#c0392b"/>
    <path d="M492 64 Q498 90 496 118" stroke="#ffffff" stroke-width="7" fill="none"/>
    <rect x="466" y="98" width="62" height="10" rx="4" fill="#2b1a0e"/>
    <rect x="490" y="99" width="14" height="8" rx="2" fill="none" stroke="#f1c40f" stroke-width="3"/>
    <!-- arm reaching forward, holding the reins -->
    <path d="M484 76 Q462 78 452 76" stroke="#c0392b" stroke-width="13"
          stroke-linecap="round" fill="none"/>
    <circle cx="450" cy="76" r="7" fill="#f2c49b"/>
    <!-- beard, face and hat -->
    <path d="M478 58 Q476 34 498 30 Q522 34 518 60 Q514 82 498 86 Q482 80 478 58 Z"
          fill="#ffffff"/>
    <circle cx="498" cy="46" r="14" fill="#f2c49b"/>
    <circle cx="493" cy="44" r="1.8" fill="#2b1a0e"/>
    <circle cx="504" cy="44" r="1.8" fill="#2b1a0e"/>
    <circle cx="498" cy="50" r="3" fill="#e5989b"/>
    <path d="M482 38 Q486 16 508 14 Q528 16 524 34 Q510 28 498 30 Q488 31 482 38 Z"
          fill="#c0392b"/>
    <rect x="480" y="34" width="46" height="9" rx="4.5" fill="#ffffff"/>
    <circle cx="526" cy="30" r="7" fill="#ffffff"/>
  </g>

  <!-- red sleigh with gold trim -->
  <path d="M440 104 Q446 132 486 136 L566 136 Q596 132 600 108 L606 92
           Q590 104 566 104 L462 104 Q446 104 440 104 Z" fill="#a93226"/>
  <path d="M440 104 Q520 116 606 92" stroke="#f1c40f" stroke-width="5" fill="none"/>
  <path d="M452 122 Q520 132 588 118" stroke="#f5d98b" stroke-width="3" fill="none"/>
  <!-- runner -->
  <path d="M428 152 Q520 162 612 148 Q632 144 628 128"
        stroke="#f1c40f" stroke-width="6" stroke-linecap="round" fill="none"/>
  <path d="M470 136 L462 152 M552 136 L560 150" stroke="#d4a017" stroke-width="5"/>
</svg>
""".replace(
    "{reindeer}",
    "".join(
        _REINDEER.format(x=x, y=y, s=s)
        for x, y, s in [(215, 38, 0.92), (125, 50, 1.0), (35, 40, 0.9)]
    ),
)

st.markdown(
    """
    <style>
      .santa-sky {
        position: relative;
        height: 190px;
        overflow: hidden;
        border-radius: 18px;
        background:
          radial-gradient(ellipse at 82% 18%, rgba(253,246,216,.35), transparent 32%),
          linear-gradient(180deg, #10264d 0%, #1b3a6b 48%, #33598f 78%, #7fa3c9 100%);
        box-shadow: inset 0 0 60px rgba(6, 18, 40, .55);
        margin-bottom: .6rem;
      }
      .santa-moon {
        position: absolute; top: 16px; right: 42px;
        width: 58px; height: 58px; border-radius: 50%;
        background: radial-gradient(circle at 38% 35%, #fffbe8, #f3e5b8);
        box-shadow: 0 0 34px 12px rgba(253, 246, 216, .5);
      }
      .santa-star {
        position: absolute; color: #fff; opacity: .9;
        animation: twinkle 1.8s ease-in-out infinite alternate;
      }
      @keyframes twinkle {
        from { opacity: .25; transform: scale(.85); }
        to   { opacity: 1;   transform: scale(1.15); }
      }
      .snowflake {
        position: absolute; top: -18px; color: #ffffff; opacity: .9;
        animation: snowfall linear infinite;
      }
      @keyframes snowfall {
        from { transform: translateY(0) translateX(0) rotate(0deg); }
        to   { transform: translateY(215px) translateX(-24px) rotate(180deg); }
      }
      /* The whole team — reindeer, reins, sleigh, Santa — is ONE
         element, so it can never come apart. Left to right, looping. */
      .santa-team {
        position: absolute;
        top: 18px;
        left: 0;
        width: 430px;
        max-width: 78%;
        animation: sleigh-loop 14s linear infinite;
        filter: drop-shadow(0 6px 8px rgba(0,0,0,.45));
      }
      @keyframes sleigh-loop {
        0%   { transform: translateX(-460px) translateY(0); }
        25%  { transform: translateX(18vw)  translateY(-9px); }
        50%  { transform: translateX(42vw)  translateY(3px); }
        75%  { transform: translateX(66vw)  translateY(-7px); }
        100% { transform: translateX(105vw) translateY(0); }
      }
      .santa-village {
        position: absolute; bottom: 0; left: 0; right: 0;
        font-size: 30px; line-height: 1; white-space: nowrap;
        padding: 0 10px 4px 10px;
        background: linear-gradient(180deg, transparent, rgba(255,255,255,.92) 42%);
        border-radius: 0 0 18px 18px;
      }
      .fact-label { font-weight: 700; font-size: 1.05rem; margin: .8rem 0 .4rem 0; }

      /* Winter-blue snowflake question buttons, full question shown */
      div[data-testid="stButton"] > button {
        width: 100%;
        white-space: normal;
        text-align: left;
        font-weight: 700;
        font-size: 1rem;
        line-height: 1.35;
        color: #ffffff;
        padding: .85rem 1rem .85rem 2.6rem;
        border: 2px solid rgba(255,255,255,.65);
        border-radius: 16px;
        background:
          radial-gradient(circle at 12% 22%, rgba(255,255,255,.5) 0 2px, transparent 3px),
          radial-gradient(circle at 86% 30%, rgba(255,255,255,.45) 0 2px, transparent 3px),
          radial-gradient(circle at 68% 78%, rgba(255,255,255,.4) 0 2px, transparent 3px),
          radial-gradient(circle at 30% 84%, rgba(255,255,255,.35) 0 2px, transparent 3px),
          linear-gradient(135deg, #123a7a 0%, #1d5fb8 52%, #3f8fe0 100%);
        box-shadow: 0 6px 16px rgba(18, 58, 122, .38);
        transition: transform .15s ease, box-shadow .15s ease, filter .15s ease;
      }
      div[data-testid="stButton"] > button:hover {
        transform: translateY(-3px) scale(1.01);
        filter: brightness(1.14);
        box-shadow: 0 12px 24px rgba(18, 58, 122, .48);
        color: #ffffff;
        border-color: #ffffff;
      }
      div[data-testid="stButton"] > button:active { transform: translateY(0); }
      div[data-testid="stButton"] > button p { font-weight: 700; }
    </style>
    """,
    unsafe_allow_html=True,
)

_stars = "".join(
    f'<span class="santa-star" style="top:{t}px; left:{l}%; '
    f'animation-delay:{d}s;">✦</span>'
    for t, l, d in [(16, 8, 0), (38, 22, .4), (14, 42, .8),
                    (44, 60, .2), (20, 72, 1), (52, 88, .6)]
)
_snow = "".join(
    f'<span class="snowflake" style="left:{l}%; font-size:{s}px; '
    f'animation-duration:{dur}s; animation-delay:{d}s;">❄</span>'
    for l, s, dur, d in [(6, 14, 7, 0), (18, 11, 9, 1.5), (34, 16, 8, .7),
                         (52, 12, 10, 2.2), (68, 15, 7.5, .3),
                         (84, 11, 9.5, 1.1), (94, 14, 8.5, 2.8)]
)

st.markdown(
    f"""
    <div class="santa-sky"
         aria-label="Santa Claus sitting in a sleigh pulled by reindeer,
                     riding across a moonlit winter sky over a snowy village">
      <div class="santa-moon"></div>
      {_stars}
      {_snow}
      <div class="santa-team">{_SLEIGH_SVG}</div>
      <div class="santa-village">🌲🏠🌲🏡✨🌲🏠🌲🏡🌲✨🏠🌲</div>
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


# Exactly three interesting-fact buttons, full question on each.
INTERESTING_FACTS = [
    "❄️  Why does Santa have a Canadian postal code?",
    "❄️  When did the Christmas tree tradition start?",
    "❄️  Why does Santa stay at the North Pole?",
]

if "question" not in st.session_state:
    st.session_state.question = ""

st.markdown(
    '<p class="fact-label">✨ Interesting facts — tap one to try it:</p>',
    unsafe_allow_html=True,
)
for fact in INTERESTING_FACTS:
    if st.button(fact, use_container_width=True):
        # Strip the snowflake decoration before asking the RAG.
        st.session_state.question = fact.split("  ", 1)[1]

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

