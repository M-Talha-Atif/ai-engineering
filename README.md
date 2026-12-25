# Golden set and regression eval

Measure retrieval quality with numbers, and fail the build when it gets worse.
Built on the Bustan Books RAG pipeline from the `rag-fundamentals` branch. Pure
Python standard library plus pytest. Offline and deterministic.

## 1. The problem

After you change a RAG system (chunk size, embedder, `k`, a document), how do you
know it got better or worse? Reading a few answers is not enough. Changes that
look harmless can quietly make retrieval worse, and nothing fails because the
code still runs.

## 2. What we built

| Piece | What it is |
|---|---|
| `data/golden.jsonl` | 12 labelled questions. Each lists the chunk ids that should be retrieved (the answer key). |
| `app/metrics.py` | `recall_at_k`, `precision_at_k`, `reciprocal_rank`, `mean` |
| `app/evaluate.py` | Runs retrieval for every golden question and averages the scores |
| `tests/test_metrics.py` | 15 unit tests for the metrics, including edge cases |
| `tests/test_eval_regression.py` | Fails if recall < 0.90 or MRR < 0.85, and checks the golden set is valid |

## 3. Why

- Turns "the answers look fine" into numbers you can compare across changes.
- A regression test makes the check automatic, so CI can block a bad merge.
- It evaluates retrieval only, so it is fast, free and repeatable. No model call.

## 4. How it works

```
question + relevant ids (golden.jsonl)
      |  store.search(question, k=3)  ->  retrieved ids, best first
      v
metrics per question: recall@3, precision@3, reciprocal rank
      |  mean over all 12 questions
      v
{"recall_at_k", "precision_at_k", "mrr"}  ->  compared with the floors
```

## 5. The metrics, by hand

Ranked list c1..c10. Relevant chunks: c2, c3, c6, c9 (ranks 2, 3, 6, 9).

| Metric | Question it answers | Example (k=3) |
|---|---|---|
| recall@k | Of what we should find, how much did we find? | top 3 = c1, c2, c3 -> 2 of 4 relevant -> 0.5 |
| precision@k | Of what we returned, how much was relevant? | 2 relevant / 3 returned -> 0.667 |
| reciprocal rank | How near the top is the first good chunk? | first hit at rank 2 -> 1/2 = 0.5 |
| MRR | Mean of reciprocal rank over all questions | (0.5 + 1.0 + 0.25) / 3 = 0.583 |

Edge cases (each has a test): k <= 0 raises ValueError; precision divides by k
even when fewer than k chunks come back; an empty relevant set scores 0.0;
repeated ids count once; the mean of an empty list raises ValueError.

## 6. Results (measured)

| Metric | Value |
|---|---|
| recall@3 | 0.958 |
| precision@3 | 0.389 |
| MRR | 0.917 |

Precision is low by design: 9 of 12 questions have one relevant chunk, so even a
perfect retriever scores 1/3 on them at k=3.

## 7. Experiment: break it on purpose

Changed `HashingEmbedder()` to `HashingEmbedder(dim=16)` in `build_store`.

| | recall@3 | precision@3 | MRR |
|---|---|---|---|
| dim=256 (normal) | 0.958 | 0.389 | 0.917 |
| dim=16 (broken) | 0.833 | 0.333 | 0.528 |

Both floor tests failed (2 failed, 1 passed). No unit test failed and the code
still ran. Only the eval noticed. Restoring `dim` gave 41 passed again.

## 8. Choosing the floors (0.90 recall, 0.85 MRR)

- Not exactly today's score: a harmless change (one first hit moving from rank 1
  to rank 2) would fail the build.
- Not far below: a real drop would pass.
- With 12 questions, losing one single-chunk question's relevant chunk drops
  recall by about 0.083 (0.958 -> 0.875), below 0.90. So one lost question fails.
- Raise floors in the same PR as a real improvement. Never lower one without
  writing down why.

## 9. Concepts to know for interviews

- Golden set: fixed labelled questions kept in the repo; who labelled them, how,
  and how they are kept current.
- Retrieval vs generation evals: this measures retrieval only.
- recall@k vs precision@k vs MRR: what each rewards and punishes.
- Why precision divides by k, not by the list length.
- Regression test: a quality floor that fails on a drop.
- Label drift: changing a document, chunk size or overlap changes chunk ids, so
  labels must be re-checked (the well-formed test catches unknown ids).
- Small-sample limits: with 12 questions each one moves recall by about 0.08.
- Deterministic vs noisy evals: a deterministic retriever needs little margin;
  model-judged evals need more questions, margin or averaging several runs.
- CI: pytest exits non-zero on failure; make the check required to block a merge.

Hands-on tasks to be able to do live: write recall@k with edge cases, write
reciprocal rank, explain a failing floor, and explain why precision is 0.389.

## 10. Run it

From the `rag-agent-service` folder (Windows):

```
.venv\Scripts\python.exe -m pytest -q tests\test_metrics.py    # 15 passed
.venv\Scripts\python.exe -m app.evaluate                        # prints 3 scores
.venv\Scripts\python.exe -m pytest -m eval -q                   # 3 passed, 38 deselected
.venv\Scripts\python.exe -m pytest -q                           # 41 passed
```

## 11. Limits

- Retrieval only: it does not judge answer quality or faithfulness.
- 12 questions is a small sample.
- Labels are hand-made and drift when documents or chunking change.
- The hashing embedder matches words, not meaning.
