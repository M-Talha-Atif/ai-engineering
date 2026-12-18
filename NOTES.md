# RAG from scratch: revision notes (Bustan Books)

A hands-on build of a tiny Retrieval-Augmented Generation (RAG) pipeline using only the Python standard library and pytest. No API key, no model download. Everything is deterministic, so tests give the same result on every machine.

**One-line summary:** cut documents into chunks, turn each chunk into a vector, find the chunks most similar to the question, give only those to a model, and return the answer with citations that our code has verified.

---

## 1. The big picture

```
data/docs/*.md
     |  ingest.load_chunks          read files, label chunks (returns#0, returns#1 ...)
     |      uses chunking.chunk_words    cut text into overlapping word windows
     v
store.InMemoryVectorStore.add       embed every chunk ONCE and remember (chunk, vector)
     ^
     |  embedding.HashingEmbedder   text -> vector of length 1

question
     |  rag.answer
     |    1. store.search           embed the question, score every chunk, take top k
     |    2. filter                 keep only score >= min_score (0.1)
     |    3. guard                  nothing kept -> "I don't know", model NOT called
     |    4. build_prompt           instruction + Context lines + Question
     |    5. llm.complete           FakeLLM now, a real model later
     |    6. verify citations       keep [id] only if it was in the prompt, once each
     v
Answer(text, citations)
```

Why each stage exists:

| Stage | Reason |
|---|---|
| Chunking | A whole document gives a blurry vector and too much text for a prompt. Small chunks match specific questions. |
| Overlap | A sentence cut at a chunk boundary still appears whole in the neighbouring chunk. |
| Embedding | Computers compare numbers, not words. |
| Similarity search | Finds the few chunks worth reading instead of sending everything. |
| Threshold + guard | Stops the model being asked to answer from unrelated text. |
| Citation check | The model can invent or repeat ids. Our code decides which are real. |

---

## 2. Files and what each one does

| File | Job | Key idea |
|---|---|---|
| `data/docs/*.md` | Knowledge base: shipping, returns, accounts | Each is about 130 words, so 3 chunks each, 9 in total |
| `app/chunking.py` | `chunk_words(text, size=60, overlap=10)` | Window moves forward by `size - overlap` (50) words |
| `app/embedding.py` | `HashingEmbedder.embed(text)` | Hashing trick: word -> bucket, count, normalise |
| `app/store.py` | `Chunk` and `InMemoryVectorStore` | Dot product of length-1 vectors = cosine similarity |
| `app/ingest.py` | `load_chunks(folder)` | `path.stem` gives the doc id, `enumerate` gives the position |
| `app/llm.py` | `LLM` protocol and `FakeLLM` | Protocol = "anything with `complete()`", so a spy or a real model fits |
| `app/rag.py` | `build_prompt` and `answer` | Guard before the model call, verified citations |
| `tests/test_rag.py` | 20 acceptance tests | The definition of done; never edit them to make them pass |

---

## 3. Chunking

```
words = text.split()                    # any whitespace, blanks vanish
step  = size - overlap                  # 60 - 10 = 50
start = 0, 50, 100 ...                  # stop when start + size >= len(words)
```

- 130 words gives chunks starting at words 0, 50 and 100, so **3 chunks**. Window 100 to 160 covers word 129, so we stop.
- Why `overlap < size` is required: otherwise `step` is 0 or negative and the window never moves forward (infinite loop). That is why `size <= 0`, `overlap < 0` and `overlap >= size` all raise `ValueError`.
- Blank text returns `[]`. Short text returns a single chunk.
- Interview edge cases: empty input, text shorter than one window, overlap equal to size, and not emitting an extra chunk made only of overlap words.

---

## 4. Embedding (the hashing trick)

**Is this a real technique?** Yes: *feature hashing*, as in scikit-learn's `HashingVectorizer`. It is a **bag of words** and matches **words, not meaning**.

| | Hashing embedder (ours) | Real embedding model |
|---|---|---|
| "refund" vs "money back" | 0.0 (no shared word) | Close (understands meaning) |
| Needs a model or API | No | Yes |
| Same results every run | Yes | Mostly |

Everything else in the pipeline stays the same when a real model replaces it, because it only has to provide `embed(text) -> list[float]`.

### Step by step (dim=8, real values from running the code)

Input: `"How do I get a Refund? Refund policy!"`

1. Lowercase and keep runs of letters or digits: `how, do, i, get, a, refund, refund, policy`
2. Drop stopwords (`how, do, i, a`): `get, refund, refund, policy`
3. Bucket = `md5(word) % dim`: **get -> 7, refund -> 5, policy -> 6**
4. Count into buckets: `[0, 0, 0, 0, 0, 2, 1, 1]`
5. Length = `sqrt(2*2 + 1*1 + 1*1) = sqrt(6) = 2.449`
6. Divide by the length: `[0, 0, 0, 0, 0, 0.816, 0.408, 0.408]`

### Why each choice

- **md5, never `hash()`:** Python's built-in string `hash()` changes on every start, so rankings and tests would change between runs.
- **Buckets:** no vocabulary is stored; the formula is the vocabulary.
- **Stopwords:** *the*, *is*, *how* appear everywhere and make unrelated texts look alike. Measured: "what is the password" vs "what is the shipping cost" scores **0.671 with stopwords kept and 0.0 with them removed**.
- **Normalising (the square root):** it is Pythagoras, the length of the vector. Dividing by it makes every vector length 1. Measured with query "refund policy":

| Chunk | Raw dot product | After normalising |
|---|---|---|
| "refund refund refund policy" (repetitive) | 4 (wins wrongly) | 0.894 |
| "refund policy" (exact match) | 2 | **1.0** (wins correctly) |

  Without normalising, a longer or more repetitive chunk wins just by having bigger numbers.
- **All stopwords gives all zeros:** guarded so we never divide by zero.

### Weakness: collisions

Different words can share a bucket and look related. Real collisions in our own docs at dim=256:

| Bucket | Words |
|---|---|
| 41 | reset, deletion |
| 195 | deleting, return |
| 43 | shipping, over, time |
| 63 | 30, original |
| 154 | because, contact, leaves |

That is why a similarity threshold exists, and why it is only a crude guard.

---

## 5. Similarity search

```
score = sum(a * b for a, b in zip(query_vector, chunk_vector))
```

- Both vectors have length 1, so the dot product **is** cosine similarity: 1.0 = same words, 0.0 = nothing in common.
- Sort key `(-score, chunk.id)`: the minus puts the highest score first, and equal scores fall back to the smaller id. Results never depend on insertion order.
- Chunks are embedded once, at `add` time. Only the question is embedded at search time.
- The question and chunks must use the **same** embedder.
- An empty store returns `[]` with no special case.

---

## 6. The answer function

Order of operations matters:

1. `store.search(question, k)` gives top-k `(chunk, score)`.
2. Keep only `score >= min_score` (0.1).
3. **If nothing is kept, return `Answer("I don't know based on the documents.", [])` before calling the model.**
4. Build the prompt from the kept chunks and call `llm.complete`.
5. Extract every `[id]` from the reply with `re.findall(r"\[([^\]]+)\]", reply)`. Keep an id only if it was in the prompt and only the first time it appears.

Example: reply `"... [accounts#0] [ghost#7] [accounts#0]"` becomes citations `["accounts#0"]`. The invented `ghost#7` and the repeat are removed. This is the part interviewers like most: the model's output is untrusted, so our code decides what counts as a citation.

Prompt shape (the instruction line must **not** start with `[`, or `FakeLLM` mistakes it for context):

```
Answer only from the context below and cite chunk ids in brackets.
Context:
[returns#0] <chunk text>
[returns#1] <chunk text>
Question: <the question>
```

---

## 7. Experiments and results

### Experiment A: real retrieval scores (read-only)

`min_score = 0.1`:

| Question | Top results (score) | Outcome |
|---|---|---|
| How do I reset my password? | accounts#0 **0.368** KEEP, accounts#1 0.082 drop, accounts#2 0.000 drop | Correct, cited `accounts#0` |
| How many days do I have to return a book? | returns#0 **0.401**, returns#1 **0.388**, accounts#1 0.156 (all kept) | Correct, but `accounts#1` is a likely collision that slipped through |
| Is there a student discount? | shipping#0 0.056 drop, others 0.000 | All dropped, so "I don't know" with no model call |
| What is the capital of France? | shipping#2 **0.120** KEEP | **Wrongly kept**, purely from a hash collision |

Lessons:
- The threshold separates good from bad matches for most questions.
- It is crude: France at 0.120 slips through, and a collision can make an unrelated chunk look relevant. A real embedding model has the same problem in a softer form. Module 5 covers choosing the threshold with numbers instead of by feel.

### Experiment B: remove the `min_score` check (break it on purpose)

Change in `answer`: `kept = [chunk for chunk, score in results]` (no threshold).

Result: **1 failed, 19 passed.**

```
FAILED tests/test_rag.py::test_no_good_chunk_means_no_model_call
assert 'should not be used' == "I don't know based on the documents."
```

Explanation: "Is there a student discount?" has a best score of only 0.056. With no threshold, that irrelevant chunk was sent to the model, and the spy's reply came back instead of "I don't know". Restoring the line gave **20 passed** again (23 for the whole suite).

Lesson: the threshold is what makes "I don't know" possible. Without it, every question reaches the model with whatever chunk happened to score highest.

### Experiments still to try (predictions, not yet measured)

| # | Change | What I expect (verify it!) |
|---|---|---|
| 1 | Use `hash()` instead of `md5` | Rankings or `test_answer_cites_a_retrieved_chunk` change between runs |
| 2 | Remove normalisation | Long or repetitive chunks win; the length-1 test fails |
| 3 | Change `size` / `overlap` | Chunk count is no longer 9; boundary words move |
| 4 | Raise or lower `min_score` | Different questions flip between answers and "I don't know" |
| 5 | Ask your own questions end to end | See which collisions cause odd matches |

---

## 8. Test map (20 tests)

| Group | Tests | What they prove |
|---|---|---|
| Chunker | 6 (one parametrised x4) | Size, overlap, short and empty text, 4 bad settings raise `ValueError` |
| Embedder | 3 | Deterministic and length 1, ignores case and stopwords, zero vector for all-stopwords |
| Store | 4 | Ranked highest first, ties broken by id, at most k, loader gives 9 chunks with correct ids |
| LLM and prompt | 3 | Cites the first context line, says "I don't know" without context, prompt has the question and tagged chunks |
| Answer | 4 | Cited answer, returns policy found, no model call when nothing is relevant, invented or duplicate citations rejected |

Commands (from the `rag-agent-service` folder):

```
.venv\Scripts\python.exe -m pytest tests\test_rag.py -q     # 20 passed
.venv\Scripts\python.exe -m pytest -q                       # 23 passed (adds the 3 greet tests)
```

---

## 9. Interview cheat sheet

- **Chunking with overlap:** step = size - overlap; validate the settings; stop when the window reaches the last word.
- **Why normalise:** so similarity reflects which words appear, not how many; it also turns cosine similarity into a plain dot product.
- **Why `hashlib.md5` and not `hash()`:** reproducibility across runs.
- **Deterministic ranking:** sort by `(-score, id)` so ties never depend on insertion order.
- **Embed chunks once, queries at search time, with the same embedder.**
- **Why a threshold and a guard:** avoid answering from unrelated text; say "I don't know" without calling the model.
- **Never trust model citations:** keep only ids that were in the prompt, deduplicated, in first-seen order.
- **Dependency injection:** `store`, `embedder` and `llm` are passed in, so tests can use a spy and a real model can replace the fake.
- **Limits of this design:** bag of words has no semantics (refund vs money back = 0), hash collisions cause false matches, and the threshold is a rough guard.
