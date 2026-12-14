"""Run the QA eval set against the retrieval layer.

Checks two things a RAG system must get right:
1. Grounded questions retrieve the correct source document.
2. Out-of-scope questions are refused, not hallucinated.

Usage: python eval/run_eval.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from rag import Index, answer, load_corpus  # noqa: E402

index = Index(load_corpus())
cases = [json.loads(line) for line in
         (Path(__file__).parent / "questions.jsonl").read_text().splitlines()
         if line.strip()]

passed = 0
for case in cases:
    result = answer(case["question"], index)
    if case["expect_refusal"]:
        ok = result["refused"]
        detail = f"refused={result['refused']} score={result['score']}"
    else:
        top = result["citations"][0]["source"] if result["citations"] else None
        ok = top == case["expect_source"]
        detail = f"top={top} expected={case['expect_source']} score={result['score']}"
    passed += ok
    print(f"{'PASS' if ok else 'FAIL'}  {case['question']}  ({detail})")

print(f"\n{passed}/{len(cases)} passed")
sys.exit(0 if passed == len(cases) else 1)
