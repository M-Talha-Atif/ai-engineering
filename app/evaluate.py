import json

from app.embedding import HashingEmbedder
from app.ingest import load_chunks
from app.metrics import mean, precision_at_k, recall_at_k, reciprocal_rank
from app.store import InMemoryVectorStore


def load_golden(path: str) -> list[dict]:
    # Read the golden file: one JSON object per line.
    rows = []
    with open(path, encoding="utf-8") as f:  # utf-8 so Windows reads it the same way
        for line in f:
            line = line.strip()
            if line:  # skip blank lines instead of crashing on them
                # json.loads turns '{"id": "q01", ...}' into a Python dict.
                rows.append(json.loads(line))
    return rows


def build_store(folder: str = "data/docs") -> InMemoryVectorStore:
    # Build the same store the app uses. If this changes (for example a
    # different embedder), the eval scores change too, which is the point.
    store = InMemoryVectorStore(HashingEmbedder())
    store.add(load_chunks(folder))
    return store


def evaluate(store, golden: list[dict], k: int = 3) -> dict[str, float]:
    # One score per question goes into each list; we average them at the end.
    recalls, precisions, rrs = [], [], []

    for row in golden:
        # Search returns (chunk, score) pairs, best first. We only need the
        # ids, because the golden set labels chunks by id.
        retrieved = [chunk.id for chunk, _ in store.search(row["question"], k=k)]

        # Relevant ids as a set: fast membership check, repeats count once.
        relevant = set(row["relevant"])

        recalls.append(recall_at_k(retrieved, relevant, k))
        precisions.append(precision_at_k(retrieved, relevant, k))
        # `retrieved` is already only the top k, so this is MRR at k.
        rrs.append(reciprocal_rank(retrieved, relevant))

    # Average over all questions. mean() raises if the golden set is empty.
    return {
        "recall_at_k": mean(recalls),
        "precision_at_k": mean(precisions),
        "mrr": mean(rrs),
    }


if __name__ == "__main__":
    # Runs only with `python -m app.evaluate`, not when tests import this file.
    scores = evaluate(build_store(), load_golden("data/golden.jsonl"), k=3)
    for name, value in scores.items():
        print(f"{name}: {value:.3f}")  # three decimals
