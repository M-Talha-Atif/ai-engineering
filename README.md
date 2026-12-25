# Golden set and regression eval

Measure retrieval quality with numbers, and fail the build when it gets worse.
Built on the Bustan Books RAG pipeline from the `rag-fundamentals` branch (see
`RAG_FUNDAMENTALS_NOTES.md` for that branch's notes). Standard library plus pytest.
Offline and deterministic.

## 1. The problem

After you change a RAG system (chunk size, embedder, `k`, a document), how do you
know it got better or worse? Reading a few answers is not enough, and a
harmless-looking change can quietly hurt retrieval while nothing fails because
the code still runs.

## 2. The idea in one paragraph

Keep a fixed list of questions with the chunk ids that SHOULD be retrieved (the
golden set). Run retrieval on every question, score it with recall, precision and
MRR, and put floors in a test. If a change drops the score below a floor, the
test fails and CI can block the merge.

Why this is worth doing:
- It turns "the answers look fine" into numbers you can compare across changes.
- A regression test makes the check automatic.
- It evaluates retrieval only, so it is fast, free and repeatable. No model call.

## 3. Files on this branch

| File | Comes from | Job |
|---|---|---|
| `app/chunking.py`, `app/embedding.py`, `app/store.py`, `app/ingest.py` | rag-fundamentals | The retriever being measured |
| `app/llm.py`, `app/rag.py` | rag-fundamentals | Answer generation. NOT used by the eval (retrieval only) |
| `data/docs/*.md` | rag-fundamentals | The 3 policy documents |
| `data/golden.jsonl` | this branch | Answer key: 12 questions with relevant chunk ids |
| `app/metrics.py` | this branch | The 4 scoring functions |
| `app/evaluate.py` | this branch | Glue: golden file + store + metrics -> 3 scores |
| `tests/test_metrics.py` | this branch | 15 tests for the scoring functions |
| `tests/test_eval_regression.py` | this branch | Quality floors, marked `eval` |
| `RAG_FUNDAMENTALS_NOTES.md` | rag-fundamentals | Study notes for the RAG pipeline |

## 4. How the files work together (one question, traced)

Question q10: "How do I reset my password?", labelled relevant = {accounts#0}.

1. `evaluate.load_golden("data/golden.jsonl")` reads the 12 rows.
2. `evaluate.build_store("data/docs")` calls `ingest.load_chunks`, which uses
   `chunking.chunk_words` to make 9 chunks. Then `store.add` embeds each one with
   `embedding.HashingEmbedder`.
3. `store.search(question, k=3)` embeds the question and returns, best first:
   accounts#0 (0.368), accounts#1 (0.082), accounts#2 (0.000).
4. `metrics` scores that list against {accounts#0}:
   recall@3 = 1/1 = 1.0, precision@3 = 1/3 = 0.333, reciprocal rank = 1/1 = 1.0.
5. Steps 3-4 repeat for all 12 questions. `metrics.mean` averages them into
   recall 0.958, precision 0.389, MRR 0.917.
6. `tests/test_eval_regression.py` compares those averages with the floors.

## 5. File by file

### data/golden.jsonl (the answer key)

One JSON object per line (JSONL), so you can append a question without touching
the rest, and Git diffs show one changed line per question.

```json
{"id": "q10", "question": "How do I reset my password?", "relevant": ["accounts#0"]}
```

- `id`: unique label.
- `question`: what a customer would type.
- `relevant`: chunk ids that contain the answer. Two ids (q03, q07, q12) when an
  answer crosses a chunk boundary or spans two parts of a policy.
- JSON allows no comments and no blank lines here.

### app/metrics.py (scoring)

```python
def recall_at_k(retrieved, relevant, k):
    _check_k(k)                                  # k < 1 raises ValueError
    if not relevant:
        return 0.0                               # nothing to find
    hits = len(set(retrieved[:k]) & relevant)    # top-k ids that are relevant
    return hits / len(relevant)                  # found / should-have-found

def precision_at_k(retrieved, relevant, k):
    ...                                          # same hits
    return hits / k                              # divide by k, NOT len(retrieved)

def reciprocal_rank(retrieved, relevant):
    for rank, chunk_id in enumerate(retrieved, start=1):
        if chunk_id in relevant:
            return 1 / rank                      # first hit only
    return 0.0
```

Example: retrieved [c1, c2, c3], relevant {c2, c3, c6, c9}. Hits = 2, so
recall = 2/4 = 0.5, precision = 2/3 = 0.667, reciprocal rank = 1/2 = 0.5.

### app/evaluate.py (glue)

```python
def evaluate(store, golden, k=3):
    for row in golden:
        retrieved = [c.id for c, _ in store.search(row["question"], k=k)]
        relevant = set(row["relevant"])
        # score this question with the three metrics, collect in lists
    return {"recall_at_k": mean(...), "precision_at_k": mean(...), "mrr": mean(...)}
```

- It takes `store` as a parameter, so a test can pass a deliberately broken store.
- The `if __name__ == "__main__":` block only runs with `python -m app.evaluate`,
  not when tests import the file.

### tests/test_metrics.py

Pins the metric rules on a list with relevant chunks at ranks 2, 3, 6 and 9, plus
the edge cases: k <= 0, k larger than the list, empty relevant set, repeated ids,
mean of nothing.

### tests/test_eval_regression.py

```python
pytestmark = pytest.mark.eval        # tags every test in this file as "eval"
RECALL_FLOOR = 0.90
MRR_FLOOR = 0.85
assert scores["recall_at_k"] >= RECALL_FLOOR, scores   # text after the comma is
                                                       # printed when it fails
```

It also checks the golden file: unique ids, no blank questions, every question
has relevant ids, and every id exists in the real chunks (this catches label
drift after you change a document or the chunking).

## 6. The metrics, by hand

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

## 7. Results (measured)

| Metric | Value |
|---|---|
| recall@3 | 0.958 |
| precision@3 | 0.389 |
| MRR | 0.917 |

Precision is low by design: 9 of 12 questions have one relevant chunk, so even a
perfect retriever scores 1/3 on them at k=3.

## 8. Experiment: break it on purpose

Changed `HashingEmbedder()` to `HashingEmbedder(dim=16)` in `build_store`.

| | recall@3 | precision@3 | MRR |
|---|---|---|---|
| dim=256 (normal) | 0.958 | 0.389 | 0.917 |
| dim=16 (broken) | 0.833 | 0.333 | 0.528 |

Both floor tests failed (2 failed, 1 passed). No unit test failed and the code
still ran. Only the eval noticed. Restoring `dim` gave 41 passed again.

## 9. Choosing the floors (0.90 recall, 0.85 MRR)

- Not exactly today's score: a harmless change (one first hit moving from rank 1
  to rank 2) would fail the build.
- Not far below: a real drop would pass.
- With 12 questions, losing one single-chunk question's relevant chunk drops
  recall by about 0.083 (0.958 -> 0.875), below 0.90. So one lost question fails.
- Raise floors in the same PR as a real improvement. Never lower one without
  writing down why.

## 10. Commands explained

Run every command from the `rag-agent-service` folder, because paths like
`data/docs` are relative to it.

| Command | Meaning |
|---|---|
| `.venv\Scripts\python.exe` | The Python inside this project's virtual environment, so the project's own packages (pytest) are used instead of system Python |
| `python -m pytest` | `-m` (a Python flag): run the module `pytest` as a program |
| `python -m app.evaluate` | `-m` runs `app/evaluate.py` as a module from the project root, so `from app...` imports work and its `__main__` block runs |
| `python -c "..."` | `-c`: run the quoted Python code directly |
| `python -` | `-`: read the program from standard input (used with a piped snippet) |
| `pytest -q` | `-q` = quiet: dots and a one-line summary instead of a line per test |
| `pytest -m eval` | `-m` here is a pytest flag with a different meaning: run only tests whose marker matches. `-m "not eval"` skips them |
| `pytest tests\test_metrics.py` | A path limits the run to one file |
| `3 passed, 38 deselected` | 38 tests were left out by the `-m eval` filter. They did not fail |
| exit code | pytest returns non-zero when a test fails; CI treats that as a failed check |
| `git switch -c NAME` | Create branch NAME and switch to it |
| `git add FILES` | Stage files for the next commit |
| `git commit -m "msg"` | Save the staged changes; `-m` supplies the message |
| `git push -u origin NAME` | Upload branch NAME; `-u` remembers it so a later plain `git push` works |
| `git mv OLD NEW` | Rename a file so Git tracks it as a rename and keeps history |
| `git merge BRANCH` | Bring BRANCH's commits into the current branch |
| `git diff BRANCH --stat` | Show which files differ from BRANCH; `--stat` = a summary only |

Run it:

```
.venv\Scripts\python.exe -m pytest -q tests\test_metrics.py    # 15 passed
.venv\Scripts\python.exe -m app.evaluate                        # prints 3 scores
.venv\Scripts\python.exe -m pytest -m eval -q                   # 3 passed, 38 deselected
.venv\Scripts\python.exe -m pytest -q                           # 41 passed
```

## 11. Concepts to know for interviews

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

## 12. Limits

- Retrieval only: it does not judge answer quality or faithfulness.
- 12 questions is a small sample.
- Labels are hand-made and drift when documents or chunking change.
- The hashing embedder matches words, not meaning.
