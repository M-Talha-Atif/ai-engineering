import math
from pathlib import Path

import pytest

from app.chunking import chunk_words
from app.embedding import HashingEmbedder
from app.ingest import load_chunks
from app.llm import FakeLLM
from app.rag import answer, build_prompt
from app.store import Chunk, InMemoryVectorStore

DOCS = Path(__file__).resolve().parent.parent / "data" / "docs"
IDK = "I don't know based on the documents."


class SpyLLM:
    """Records every prompt and replies with a fixed text."""

    def __init__(self, reply: str):
        self.reply = reply
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.reply


@pytest.fixture
def store():
    s = InMemoryVectorStore(HashingEmbedder())
    s.add(load_chunks(str(DOCS)))
    return s


def test_chunks_have_the_right_size_and_overlap():
    words = [f"w{i}" for i in range(130)]
    chunks = chunk_words(" ".join(words), size=60, overlap=10)
    assert len(chunks) == 3
    assert chunks[0].split() == words[0:60]
    assert chunks[1].split()[0] == "w50"
    assert chunks[2].split()[-1] == "w129"


def test_short_and_empty_text():
    assert chunk_words("only four words here") == ["only four words here"]
    assert chunk_words("   ") == []


@pytest.mark.parametrize("size, overlap", [(60, 60), (60, 70), (0, 0), (10, -1)])
def test_bad_sizes_raise_value_error(size, overlap):
    with pytest.raises(ValueError):
        chunk_words("some text to split", size=size, overlap=overlap)


def test_embedding_is_deterministic_and_normalised():
    e = HashingEmbedder(dim=256)
    v1 = e.embed("Refunds go back to the original payment method")
    v2 = e.embed("Refunds go back to the original payment method")
    assert v1 == v2
    assert len(v1) == 256
    assert math.isclose(math.sqrt(sum(x * x for x in v1)), 1.0)


def test_embedding_ignores_case_and_stopwords():
    e = HashingEmbedder()
    assert e.embed("The REFUND") == e.embed("refund")


def test_only_stopwords_gives_a_zero_vector():
    assert HashingEmbedder(dim=8).embed("the and of") == [0.0] * 8


def test_search_ranks_by_cosine_highest_first():
    s = InMemoryVectorStore(HashingEmbedder())
    s.add([
        Chunk("a#0", "a", "express shipping takes two days"),
        Chunk("b#0", "b", "password reset link"),
        Chunk("c#0", "c", "shipping to post office boxes"),
    ])
    results = s.search("how long does express shipping take", k=3)
    assert [c.id for c, _ in results][0] == "a#0"
    scores = [score for _, score in results]
    assert scores == sorted(scores, reverse=True)


def test_ties_are_broken_by_chunk_id():
    s = InMemoryVectorStore(HashingEmbedder())
    s.add([Chunk("x#1", "x", "gift cards"), Chunk("x#0", "x", "gift cards")])
    assert [c.id for c, _ in s.search("gift cards", k=2)] == ["x#0", "x#1"]


def test_search_returns_at_most_k(store):
    assert len(store.search("return a book", k=2)) == 2
    assert InMemoryVectorStore(HashingEmbedder()).search("anything") == []


def test_load_chunks_ids_and_doc_ids():
    chunks = load_chunks(str(DOCS))
    ids = [c.id for c in chunks]
    assert len(chunks) == 9
    assert {c.doc_id for c in chunks} == {"accounts", "returns", "shipping"}
    assert [i for i in ids if i.startswith("returns#")] == ["returns#0", "returns#1", "returns#2"]
    assert all(c.id.split("#")[0] == c.doc_id for c in chunks)


def test_fake_llm_answers_from_the_first_context_line():
    prompt = "Context:\n[returns#1] Refunds take 5 days. Keep the receipt.\nQuestion: when?"
    assert FakeLLM().complete(prompt) == "Refunds take 5 days. [returns#1]"


def test_fake_llm_without_context_says_it_does_not_know():
    assert FakeLLM().complete("Question: anything?") == IDK


def test_build_prompt_has_question_and_tagged_chunks():
    chunks = [Chunk("returns#0", "returns", "Return within 30 days.")]
    prompt = build_prompt("Can I return a book?", chunks)
    assert "Can I return a book?" in prompt
    assert "[returns#0] Return within 30 days." in prompt.splitlines()


def test_answer_cites_a_retrieved_chunk(store):
    result = answer("How do I reset my password?", store, FakeLLM())
    assert result.citations == ["accounts#0"]
    assert result.text.endswith("[accounts#0]")


def test_answer_finds_the_returns_policy(store):
    result = answer("How many days do I have to return a book?", store, FakeLLM())
    assert result.citations and result.citations[0].startswith("returns#")


def test_no_good_chunk_means_no_model_call(store):
    spy = SpyLLM("should not be used")
    result = answer("Is there a student discount?", store, spy)
    assert result.text == IDK
    assert result.citations == []
    assert spy.prompts == []


def test_citations_must_be_retrieved_chunks(store):
    spy = SpyLLM("Reset it from the sign-in page [accounts#0] [ghost#7] [accounts#0]")
    result = answer("How do I reset my password?", store, spy, k=2)
    assert result.citations == ["accounts#0"]
    context_lines = [ln for ln in spy.prompts[0].splitlines() if ln.startswith("[")]
    assert len(context_lines) <= 2
