import pytest

from app.metrics import mean, precision_at_k, recall_at_k, reciprocal_rank

# A ranked result list, best first: c1 is rank 1 ... c10 is rank 10.
RANKED = [f"c{i}" for i in range(1, 11)]
# The chunks a correct system should find. They sit at ranks 2, 3, 6 and 9.
RELEVANT = {"c2", "c3", "c6", "c9"}


# One test function, run once per (k, expected) pair.
# recall@k = relevant found in top k / all relevant (4).
#   k=1: top is [c1]             -> 0 found -> 0/4  = 0.0
#   k=3: top is [c1, c2, c3]     -> 2 found -> 2/4  = 0.5
#   k=5: top is [c1..c5]         -> 2 found -> 2/4  = 0.5
#   k=10: everything             -> 4 found -> 4/4  = 1.0
# pytest.approx compares floats safely (0.1 + 0.2 is not exactly 0.3).
@pytest.mark.parametrize("k, expected", [(1, 0.0), (3, 0.5), (5, 0.5), (10, 1.0)])
def test_recall_at_k(k, expected):
    assert recall_at_k(RANKED, RELEVANT, k) == pytest.approx(expected)


# precision@k = relevant found in top k / k  (divide by k, not by 4).
#   k=1: 0/1 = 0.0    k=3: 2/3    k=5: 2/5 = 0.4    k=10: 4/10 = 0.4
@pytest.mark.parametrize("k, expected", [(1, 0.0), (3, 2 / 3), (5, 0.4), (10, 0.4)])
def test_precision_at_k(k, expected):
    assert precision_at_k(RANKED, RELEVANT, k) == pytest.approx(expected)


# Reciprocal rank only cares about the FIRST relevant hit: 1 / its rank.
def test_reciprocal_rank_uses_the_first_relevant_hit():
    assert reciprocal_rank(RANKED, RELEVANT) == pytest.approx(0.5)         # c2 is rank 2 -> 1/2
    assert reciprocal_rank(["c2", "c1"], RELEVANT) == pytest.approx(1.0)   # rank 1 -> 1/1
    assert reciprocal_rank(["c1", "c4"], RELEVANT) == 0.0                  # no hit -> 0


# MRR = the mean of reciprocal ranks over several questions.
# (0.5 + 1.0 + 0.25) / 3 = 0.583
def test_mrr_over_three_queries():
    rrs = [reciprocal_rank(RANKED, RELEVANT), 1.0, 0.25]
    assert mean(rrs) == pytest.approx(0.583, abs=0.001)


# The retriever returned only 2 chunks but we asked about k=5.
# Both are relevant, so recall = 2/4 = 0.5.
# Precision is 2/5 = 0.4, NOT 2/2 = 1.0: dividing by k punishes returning too little.
# This is the most common mistake, and this test catches it.
def test_k_larger_than_the_list_still_divides_by_k():
    assert recall_at_k(["c2", "c3"], RELEVANT, 5) == pytest.approx(0.5)
    assert precision_at_k(["c2", "c3"], RELEVANT, 5) == pytest.approx(0.4)


# Nothing is relevant, so nothing can be found. Return 0.0, don't crash on 0/0.
def test_empty_relevant_set_scores_zero():
    assert recall_at_k(RANKED, set(), 3) == 0.0
    assert precision_at_k(RANKED, set(), 3) == 0.0
    assert reciprocal_rank(RANKED, set()) == 0.0


# "Top 0" or "top -1" is meaningless. Raise an error instead of returning a
# quiet 0 that would hide a bug in the caller.
@pytest.mark.parametrize("k", [0, -1])
def test_k_must_be_positive(k):
    with pytest.raises(ValueError):
        recall_at_k(RANKED, RELEVANT, k)
    with pytest.raises(ValueError):
        precision_at_k(RANKED, RELEVANT, k)


# An empty golden set is a bug. Failing loudly beats reporting a fake 0.
def test_mean_of_nothing_is_an_error():
    with pytest.raises(ValueError):
        mean([])
