# RAG from scratch: study notes

Read this top to bottom once. After that, use the headings as a revision checklist.

Everything here was built and measured on this project: the numbers in the examples are real outputs, not guesses. Anything I have not run yet is clearly marked **PREDICTION**.

---

## 1. What did we build? (plain English)

A small question-answering program for a fictional online bookshop, **Bustan Books**.

You ask: *"How do I reset my password?"*
It answers: a sentence copied from the shop's policy documents, plus a **citation** like `[accounts#0]` that says which piece of which document it came from.

If the documents cannot answer the question (for example *"Is there a student discount?"*), it says **"I don't know based on the documents."** and does not even call the model.

**Analogy: a librarian.**
1. The documents are books on a shelf.
2. We tear each book into short pages (**chunks**) and give each page a label (`returns#1`).
3. For each page we write a fingerprint made of numbers (**vector**).
4. When you ask a question, we make a fingerprint of the question and find the pages whose fingerprints are closest (**similarity search**).
5. We hand only those pages to a writer (the **model**) and ask it to answer from them.
6. We check that every label the writer mentions is a page we really handed over (**citation check**).

This whole idea is called **RAG: Retrieval-Augmented Generation**. *Retrieval* = find the pages. *Generation* = the model writes the answer.

---

## 2. Words you must know (glossary)

| Word | Meaning | Example from this project |
|---|---|---|
| **Chunk** | A short piece of a document (about 60 words) | `returns#1` |
| **Overlap** | Words repeated between neighbouring chunks, so a sentence cut at the edge still appears whole | 10 words |
| **Vector** | A list of numbers that stands for a text | `[0, 0, 0, 0, 0, 0.816, 0.408, 0.408]` |
| **Embedding / embedder** | The thing that turns text into a vector | `HashingEmbedder` |
| **Bucket** | One position (slot) in the vector | bucket 5 = the 6th number |
| **Stopword** | A very common word we ignore | *the, is, how* |
| **Cosine similarity** | How alike two vectors are. 1.0 = identical direction, 0.0 = nothing in common | 0.368 |
| **k** | How many top chunks to fetch | 3 |
| **min_score (threshold)** | Matches scoring below this are thrown away | 0.1 |
| **Citation** | The id of the chunk an answer came from | `[accounts#0]` |
| **Prompt** | The text we send to the model | instructions + chunks + question |
| **Spy / fake model** | A stand-in model used in tests, so no API key is needed | `FakeLLM`, `SpyLLM` |

---

## 3. One question, followed end to end (real numbers)

**Question:** `How do I reset my password?`

1. **Embed the question.** Lowercase, split into words: `how, do, i, reset, my, password`. Remove stopwords (`how, do, i, my`). Left: `reset, password`. Each goes into a bucket and the vector is scaled to length 1.
2. **Score every chunk.** Compare the question's vector with all 9 chunk vectors.
3. **Take the top 3 (k=3):**

   | Chunk | Score | Kept? (`>= 0.1`) |
   |---|---|---|
   | `accounts#0` | **0.368** | yes |
   | `accounts#1` | 0.082 | no (below 0.1) |
   | `accounts#2` | 0.000 | no |

4. **Build the prompt** with the kept chunk(s):
   ```
   Answer only from the context below and cite chunk ids in brackets.
   Context:
   [accounts#0] <text of that chunk>
   Question: How do I reset my password?
   ```
5. **Call the model.** `FakeLLM` copies the first sentence of the first context line and adds the id: `"<first sentence> [accounts#0]"`.
6. **Check citations.** `accounts#0` really was in the prompt, so it is kept. Final result: `citations == ["accounts#0"]`.

**Now the unanswerable question:** `Is there a student discount?`
The best chunk scores only **0.056**, below 0.1. Nothing is kept, so the answer is `"I don't know based on the documents."`, and the model is **never called**.

---

## 4. File by file

Each file below has: **Purpose**, **Example**, **Key points**, and **Common mistake**.

### 4.1 `data/docs/shipping.md`, `returns.md`, `accounts.md`

**Purpose:** the knowledge base: the only facts the system may answer from.
**Size:** about 130 words each, so each becomes exactly 3 chunks, giving 9 chunks in total.
**Example:** `returns.md` says printed books can be returned within 30 days; refunds return within 5 working days.
**Common mistake:** editing the text. The tests count chunks, so a missing paragraph changes the count away from 9.

---

### 4.2 `app/chunking.py`: cut text into overlapping pieces

**Purpose:** a model has limited space, and a whole document gives a blurry fingerprint. Small chunks match specific questions.

**Function:** `chunk_words(text, size=60, overlap=10)`

**Example** (tiny numbers so you can follow it): `chunk_words("one two three four five six", size=4, overlap=1)`
- 6 words; the window moves forward by `size - overlap = 3`.
- Window 1 starts at word 0: `one two three four`
- Window 2 starts at word 3: `four five six`  (it reaches the last word, so we stop)
- Result: `["one two three four", "four five six"]`. The word **four** is the overlap.

**With real sizes:** a 130-word text gives chunk starts at words 0, 50, 100, so **3 chunks**.

**Key points**
- `text.split()` splits on any whitespace and drops blanks, so `"   "` gives `[]`.
- It stops as soon as a window reaches the last word. Otherwise you would get an extra chunk that is only overlap.
- It raises `ValueError` if `size <= 0`, `overlap < 0` or `overlap >= size`.

**Why `overlap >= size` is an error:** the step would be 0 or negative, so the window would never move, which is an infinite loop.

**Common mistake:** forgetting the stop condition, or an off-by-one that creates a useless last chunk.

---

### 4.3 `app/embedding.py`: turn text into numbers

**Purpose:** computers can compare numbers, not words. This makes a vector so texts with shared words get similar vectors.

**Class:** `HashingEmbedder(dim=256)` with `embed(text)`.

**Technique:** the **hashing trick** (feature hashing). It is a real technique (scikit-learn's `HashingVectorizer`). It matches **words, not meaning**.

**Worked example** with `dim=8` (the real default is 256), input `"How do I get a Refund? Refund policy!"`:

| Step | Result |
|---|---|
| 1. Lowercase, keep letters and digits | `how, do, i, get, a, refund, refund, policy` |
| 2. Remove stopwords | `get, refund, refund, policy` |
| 3. Bucket = `md5(word) % 8` | get -> **7**, refund -> **5**, policy -> **6** |
| 4. Count in buckets | `[0, 0, 0, 0, 0, 2, 1, 1]` |
| 5. Length = `sqrt(2*2 + 1*1 + 1*1)` | `sqrt(6) = 2.449` |
| 6. Divide by length | `[0, 0, 0, 0, 0, 0.816, 0.408, 0.408]` |

#### Why bucket numbers?
We want a fixed-size list without keeping a dictionary of every word. `md5(word) % dim` always sends the same word to the same bucket. The formula **is** the vocabulary.

#### Why `md5` and never Python's `hash()`?
Python's `hash()` of a string changes every time Python starts. Your vectors, rankings and test results would differ between runs. `md5` is stable.

#### Why stopwords? (measured)
Words like *the, is, how* appear in nearly every sentence. If we count them, unrelated texts look similar:

| Texts | Score with stopwords kept | Score with stopwords removed |
|---|---|---|
| "what is the password" vs "what is the shipping cost" | **0.671** (looks related) | **0.0** (correct) |

#### Why the square root (normalising)? (measured)
The square root is just Pythagoras: it gives the **length** of the vector. Dividing by it makes every vector length exactly 1.
Without it, a longer or more repetitive text wins just because its numbers are bigger. Query `"refund policy"`:

| Chunk | Raw score (no normalising) | Score after normalising |
|---|---|---|
| "refund refund refund policy" (repeats a word) | **4** (wins wrongly) | 0.894 |
| "refund policy" (exact match) | 2 | **1.0** (wins correctly) |

After normalising, an exact match scores exactly 1.0, and similarity depends on **which** words appear, not **how many** words there are.

#### What if the text is only stopwords?
`embed("the and of")` is all zeros, and dividing by a length of 0 would crash. The code returns the zero vector instead.

#### Weakness 1: it does not understand meaning
"refund" vs "money back" scores **0.0**, because they share no word. A real embedding model would score them as close.

#### Weakness 2: collisions
Different words can land in the same bucket and look related by accident. Real collisions in our documents (dim=256):

| Bucket | Words sharing it |
|---|---|
| 41 | `reset`, `deletion` |
| 195 | `deleting`, `return` |
| 43 | `shipping`, `over`, `time` |
| 63 | `30`, `original` |
| 154 | `because`, `contact`, `leaves` |

This is why a threshold exists, and why it is only a rough guard.

**Common mistakes:** using `hash()`; forgetting to normalise; dividing by zero for stopword-only text.

---

### 4.4 `app/store.py`: remember chunks and find the closest ones

**Purpose:** a tiny "vector database". It stores each chunk next to its vector and, given a question, returns the best matches.

**Pieces**
- `Chunk(id, doc_id, text)`: one piece of a document. It is **frozen** (read-only), so nothing can silently change retrieved text.
- `InMemoryVectorStore(embedder)`: "in memory" simply means a Python list. The embedder is passed in, so you can swap it for a different one later.
- `add(chunks)`: embeds each chunk **once** and stores `(chunk, vector)`.
- `search(query, k=3)`: embeds the question, scores every chunk, returns the top `k` as `(chunk, score)`.

**How the score is computed:** multiply the two vectors bucket by bucket and add up (dot product). Both vectors have length 1, so this equals **cosine similarity**.

**Hand example (dim=8):** chunk "refund policy" is `[0.707 at bucket 5, 0.707 at bucket 6]`. Query "refund" is `[1.0 at bucket 5]`.
Score = `0.707 * 1.0 = 0.707`. A chunk with only bucket 7 filled scores `0.0`.

**Sorting:** key `(-score, chunk.id)`. The minus sign puts the highest score first, and equal scores fall back to the smaller id (`x#0` before `x#1`), so results never depend on the order you added chunks.

**Key points**
- The question must be embedded with the **same embedder** as the chunks.
- An empty store gives `[]` with no special code.

**Common mistake:** forgetting the tie-break, which makes results change with insertion order.

---

### 4.5 `app/ingest.py`: from files to labelled chunks

**Purpose:** reads the `.md` files, cuts them with `chunk_words`, and labels each chunk.

**Function:** `load_chunks(folder)`

**Example result for the three documents:** `accounts#0, accounts#1, accounts#2, returns#0, returns#1, returns#2, shipping#0, shipping#1, shipping#2` (9 chunks).

**Key points**
- `sorted(Path(folder).glob("*.md"))` gives a fixed order, because the operating system does not promise one.
- `path.stem` gives `returns` from `returns.md`.
- `enumerate` numbers the pieces 0, 1, 2.
- Explicit `encoding="utf-8"`, because Windows may default to another encoding.

**Common mistake:** using `path.name`, which gives ids like `returns.md#0` and fails the test.

---

### 4.6 `app/llm.py`: the model (an offline fake)

**Purpose:** defines what an "LLM" is for our pipeline, and provides a fake so tests run without an API key.

**Pieces**
- `LLM` is a **Protocol**: any object with `complete(prompt) -> str` counts as an LLM, with no inheritance. This lets a test use a spy and lets a real model client replace the fake later.
- `FakeLLM.complete(prompt)` finds the first line shaped like `[id] text` and returns its first sentence plus the id.

**Example**
```
prompt: "Context:\n[returns#1] Refunds take 5 days. Keep the receipt.\nQuestion: when?"
reply : "Refunds take 5 days. [returns#1]"
```
With no `[id] text` line, it returns exactly `I don't know based on the documents.`

**Why it is only a fake:** it does not understand anything. It just copies, which makes every test give the same answer on every machine.

**Common mistake:** letting the instruction line start with `[`, so the fake treats it as context.

---

### 4.7 `app/rag.py`: the conductor

**Purpose:** connects all the pieces and enforces the two safety rules.

**Pieces**
- `Answer(text, citations)`: the result container.
- `build_prompt(question, chunks)`: one instruction line, `Context:`, one `[id] text` line per chunk, then `Question: ...`.
- `answer(question, store, llm, k=3, min_score=0.1)`:

  1. Search the store for the top k.
  2. Keep only matches with score `>= min_score`.
  3. **If none are left, return "I don't know" before calling the model.**
  4. Otherwise build the prompt and call the model.
  5. Find every `[id]` in the reply. Keep an id only if it was in the prompt, and only the first time.

**Citation example:** the model replies `"... [accounts#0] [ghost#7] [accounts#0]"`.
Result: `["accounts#0"]`. The invented `ghost#7` and the repeat are removed. The **model's output is untrusted; our code decides what counts as a citation**.

**Common mistakes:** checking the threshold after calling the model; trusting whatever ids the model writes.

---

### 4.8 `tests/test_rag.py`: the 20 acceptance tests

**Purpose:** the definition of done. Do not edit them to make them pass; change the code instead.

| Group | What it proves |
|---|---|
| Chunker (6 tests) | Sizes and overlap, short and blank text, 4 bad settings raise `ValueError` |
| Embedder (3) | Deterministic and length 1; ignores case and stopwords; zero vector for stopword-only text |
| Store (4) | Highest score first; ties by id; at most k; loader gives 9 chunks with correct ids |
| Model and prompt (3) | Cites first context line; says "I don't know" without context; prompt has question and tagged chunks |
| Answer (4) | Cited answer; returns policy found; **no model call when nothing relevant**; fake citations rejected |

---

## 5. Experiments: what we did and what we learned

### Experiment 1: real retrieval scores (just looked, changed nothing)
**Goal:** see how scores behave against the 0.1 threshold.

| Question | Top matches | Result |
|---|---|---|
| How do I reset my password? | `accounts#0` **0.368** (keep), `accounts#1` 0.082 (drop), `accounts#2` 0.000 (drop) | Good |
| How many days do I have to return a book? | `returns#0` **0.401**, `returns#1` **0.388**, `accounts#1` 0.156 | Good; `accounts#1` is probably an accidental match that slipped through |
| Is there a student discount? | `shipping#0` **0.056** (drop), others 0.000 | "I don't know" (correct) |
| What is the capital of France? | `shipping#2` **0.120** (kept!) | **Wrongly kept**, purely from a hash collision |

**What it teaches:** the threshold separates good from bad for most questions, but it is crude. France scores 0.120 only by chance. A real embedding model has the same problem in a softer form. Later you will choose the threshold using data instead of by feel.

---

### Experiment 2: break it. Remove the threshold
**Change:** in `answer`, `kept = [chunk for chunk, score in results if score >= min_score]` became `kept = [chunk for chunk, score in results]`.

**What we saw:** `1 failed, 19 passed`.
```
FAILED tests/test_rag.py::test_no_good_chunk_means_no_model_call
assert 'should not be used' == "I don't know based on the documents."
```

**Why:** "Is there a student discount?" has a best score of just 0.056. Without the threshold that irrelevant chunk was sent to the model, and the spy's reply leaked out instead of "I don't know". We restored the line and got 20 passed (23 for the full suite).

**What it teaches:** the threshold is what makes "I don't know" possible. Without it, every question reaches the model with whatever chunk happened to score highest.

---

### Experiment 3: does normalising matter? (measured)
Query "refund policy" against two chunks:

| Chunk | Without normalising | With normalising |
|---|---|---|
| "refund refund refund policy" | 4 (wins) | 0.894 |
| "refund policy" (exact) | 2 | **1.0** (wins) |

**What it teaches:** without normalising, repetition beats a perfect match.

---

### Experiment 4: do stopwords matter? (measured)
"what is the password" vs "what is the shipping cost": **0.671** with stopwords, **0.0** without.

**What it teaches:** filler words create fake similarity.

---

### Experiment 5: does it understand meaning? (measured)
"refund" vs "money back" gives **0.0**. Same idea, no shared word.

**What it teaches:** the hashing embedder matches **words**, not **meaning**. That is the main reason real embedding models exist.

---

### Experiments still to try (**PREDICTIONS**, not measured yet)
Run each, compare with the prediction, then undo it.

| # | Change | How to try | Prediction |
|---|---|---|---|
| 6 | Use `hash()` instead of `hashlib.md5` in `embedding.py` | Run the tests twice | Results or rankings change between runs; some tests may fail |
| 7 | Remove the `/ length` normalising | Run the tests | The "length is 1.0" test fails; long chunks start winning |
| 8 | Change `size` or `overlap` in `load_chunks` | Print the chunk count | The count is no longer 9; boundary words move |
| 9 | Change `min_score` to 0.05 and to 0.3 | Re-run the sample questions | At 0.05 "student discount" may start getting answers; at 0.3 some good questions may become "I don't know" |
| 10 | Ask your own questions | Use `answer(...)` in a script | You will spot odd matches caused by collisions |

---

## 6. How to run things

From the `rag-agent-service` folder (Windows):

| Command | What it does | Expected |
|---|---|---|
| `.venv\Scripts\python.exe -m pytest tests\test_rag.py -q` | Runs only the 20 RAG tests | `20 passed` |
| `.venv\Scripts\python.exe -m pytest -q` | Runs everything, including the original 3 `greet` tests | `23 passed` |

---

## 7. Interview cheat sheet (say it in one sentence)

- **Chunking with overlap:** the window moves forward by `size - overlap`; validate the settings; stop when it reaches the last word.
- **Why normalise vectors:** so similarity reflects which words appear, not how many; it also turns cosine similarity into a plain dot product.
- **Why `md5`, not `hash()`:** `hash()` changes every run, so results would not be reproducible.
- **Deterministic ranking:** sort by `(-score, id)` so ties never depend on insertion order.
- **Embed chunks once, the query at search time, and with the same embedder.**
- **Why a threshold and the "I don't know" guard:** to avoid answering from unrelated text, and to skip the model call entirely.
- **Never trust model citations:** keep only ids that were in the prompt, once each, in first-seen order.
- **Why pass `store`, `embedder` and `llm` in:** tests can use a spy, and a real model can replace the fake without changing the pipeline.
- **Limits of this design:** no understanding of meaning, hash collisions create false matches, and the threshold is a rough guard.
