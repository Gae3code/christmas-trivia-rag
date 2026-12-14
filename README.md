# 🎄 Christmas Trivia RAG

**Live demo:** _coming soon — Hugging Face Spaces link goes here_

A small, honest retrieval-augmented generation (RAG) system that answers
Christmas trivia — where traditions started, how Christmas was celebrated in
Canada around 1980, how the world celebrates — **only from its own documents**.
Every answer cites the source passage it came from. Ask it something outside
the corpus and it says "I don't know" instead of making something up.

Built as a public, zero-cost demo of grounded AI: the interesting engineering
isn't the chatbot, it's the retrieval, the citations, and the refusal rule.

## Why this design

| Decision | Reason |
|---|---|
| Local TF-IDF retrieval (stdlib only) | $0 hosting, no API keys, no token charges, fully reproducible |
| Extractive answers with citations | Every claim is traceable to a passage; nothing is paraphrased into existence |
| Similarity + coverage refusal rule | A single shared word ("Santa", "Toronto") can't turn an out-of-scope question into a confident answer |
| QA eval set in the repo | Retrieval quality is measured, not vibes — including refusal tests |

## Architecture

```
question ──► tokenize ──► TF-IDF index over corpus chunks ──► top passages
                                                              │
                              score + coverage below bar ─────┤──► "I don't know"
                                                              │
                              above bar ──► passage + citations (source file, match score)
```

- `corpus/` — six short documents (tree origins, Canada 1980, Santa,
  world celebrations, tradition origins, Christmas food), each with sources
- `rag.py` — chunking, TF-IDF index, search, refusal logic (no dependencies)
- `app.py` — Streamlit UI
- `eval/` — 15-question QA set: 12 grounded questions that must retrieve the
  right document, 3 out-of-scope questions that must be refused

## Evaluation

```
$ python eval/run_eval.py
...
15/15 passed
```

The eval caught real bugs during development: "What is the stock price of
Santa's workshop?" originally retrieved a Santa passage on the strength of
one shared word. The coverage guard in `rag.py` exists because of that test.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Roadmap

- [ ] LLM rewriter behind the same interface (answers in own words, same citations, same refusal rule)
- [ ] Embedding-based retrieval compared against TF-IDF on the eval set
- [ ] More corpus: Christmas in India, Diwali-to-Christmas season in Canada
- [ ] Per-user daily question cap for public deployment

## About

Built by **Gayathri Tellakula**, Senior QA Manager (Mississauga, Canada),
exploring how QA discipline — test sets, refusal behaviour, traceability —
applies to AI systems. Connect on LinkedIn: _your LinkedIn URL here_
