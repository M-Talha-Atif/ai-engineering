import pytest

from app.evaluate import build_store, evaluate, load_golden
from app.ingest import load_chunks

K = 3  # we evaluate the top 3 chunks, the same k the app retrieves with

# Floors sit a little below the scores on the day the golden set was made
# (recall 0.958, MRR 0.917): low enough to ignore harmless wobble, high enough
# that losing even one question fails.
RECALL_FLOOR = 0.90
MRR_FLOOR = 0.85

# Tags every test in this file as "eval", so `pytest -m eval` runs just these
# and `pytest -m "not eval"` skips them.
pytestmark = pytest.mark.eval


# scope="module": build once and share across this file's tests. Safe because
# nothing here modifies the store or the golden rows.
@pytest.fixture(scope="module")
def store():
    return build_store("data/docs")


@pytest.fixture(scope="module")
def golden():
    return load_golden("data/golden.jsonl")


def test_golden_set_is_well_formed(golden):
    # Guards the answer key itself. A bad label looks like a retrieval bug.
    assert len(golden) >= 10  # too few questions makes the averages meaningless

    ids = [row["id"] for row in golden]
    assert len(ids) == len(set(ids)), "golden ids must be unique"

    # Every chunk id our documents really produce right now.
    known = {chunk.id for chunk in load_chunks("data/docs")}

    for row in golden:
        assert row["question"].strip(), row["id"]  # no blank questions
        # An empty relevant list would score 0 forever; that is a labelling mistake.
        assert row["relevant"], f"{row['id']} has no relevant chunks"
        # Labels must point at chunks that exist. After changing a document,
        # chunk size or overlap, this test tells you to re-label.
        missing = set(row["relevant"]) - known
        assert not missing, f"{row['id']} points at unknown chunks {missing}"


def test_recall_does_not_drop(store, golden):
    scores = evaluate(store, golden, k=K)
    # The message after the comma prints the scores when the test fails.
    assert scores["recall_at_k"] >= RECALL_FLOOR, scores


def test_mrr_does_not_drop(store, golden):
    scores = evaluate(store, golden, k=K)
    assert scores["mrr"] >= MRR_FLOOR, scores
