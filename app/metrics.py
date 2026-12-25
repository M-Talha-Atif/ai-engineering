def _check_k(k: int) -> None:
    # Shared guard. "Top 0" or "top -1" is a caller bug, so fail loudly
    # instead of quietly returning 0.
    if k < 1:
        raise ValueError("k must be at least 1")


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    # "Of everything we SHOULD find, how much did we find in the top k?"
    _check_k(k)
    if not relevant:
        return 0.0  # nothing to find; also avoids dividing by zero below

    # Keep only the first k ids. A set counts each id once, so a repeated
    # id cannot inflate the score.
    top_k = set(retrieved[:k])

    # `&` is the overlap of two sets: ids that are in the top k AND relevant.
    # Example: top_k {c1, c2, c3} & relevant {c2, c3, c6, c9} = {c2, c3} -> 2 hits
    hits = len(top_k & relevant)

    # 2 hits out of 4 relevant = 0.5
    return hits / len(relevant)


def precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    # "Of the k chunks we returned, how many were actually relevant?"
    _check_k(k)
    if not relevant:
        return 0.0

    hits = len(set(retrieved[:k]) & relevant)

    # Divide by k, NOT by len(retrieved). If we returned only 2 chunks but
    # were asked for k=5, we are scored out of 5, so returning too little is
    # punished. Example: 2 hits / 5 = 0.4 (dividing by 2 would wrongly give 1.0).
    return hits / k


def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    # "How near the top is the FIRST relevant chunk?" Score = 1 / rank.
    # rank 1 -> 1.0, rank 2 -> 0.5, rank 4 -> 0.25, never found -> 0.0
    for rank, chunk_id in enumerate(retrieved, start=1):  # start=1: ranks begin at 1, not 0
        if chunk_id in relevant:
            return 1 / rank  # stop at the first hit; later hits don't matter
    return 0.0


def mean(values: list[float]) -> float:
    # Plain average. An empty list means the golden set is empty, which is a
    # bug, so raise instead of reporting a misleading 0.
    if not values:
        raise ValueError("mean of an empty list")
    return sum(values) / len(values)
