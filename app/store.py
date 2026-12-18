from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    # One piece of a document. Example:
    #   Chunk(id="returns#1", doc_id="returns", text="Refunds go back to ...")
    # frozen=True makes it read-only, so no later step can silently change
    # retrieved text. The id is what citations will point to.
    id: str
    doc_id: str
    text: str


class InMemoryVectorStore:
    # A tiny "vector database": it remembers each chunk next to its vector
    # and, given a question, returns the most similar chunks.
    # "In memory" just means a plain Python list; nothing is saved to disk.

    def __init__(self, embedder):
        # The embedder is passed in, not created here, so we can swap it
        # (a test double now, a real model later) without touching this class.
        self.embedder = embedder
        # Each item is (chunk, its vector), e.g.
        #   (Chunk("returns#1", ...), [0.0, 0.0, 0.816, ...])
        self.items: list[tuple[Chunk, list[float]]] = []

    def add(self, chunks: list[Chunk]) -> None:
        # Embed every chunk ONCE, when it is added, so searching later only has
        # to embed the question, not re-embed all the chunks.
        for chunk in chunks:
            self.items.append((chunk, self.embedder.embed(chunk.text)))

    def search(self, query: str, k: int = 3) -> list[tuple[Chunk, float]]:
        # The question MUST be embedded with the same embedder as the chunks;
        # vectors from different embedders cannot be compared.
        query_vector = self.embedder.embed(query)

        scored = []
        for chunk, vector in self.items:
            # Dot product: multiply bucket by bucket, then add up. Both vectors
            # have length 1, so this equals cosine similarity.
            # Example: query [0, .707, .707] and chunk [0, .707, .707]
            #   -> 0*0 + .707*.707 + .707*.707 = 1.0 (same words)
            score = sum(a * b for a, b in zip(query_vector, vector))
            scored.append((chunk, score))

        # Sort by a two-part key. The minus on the score flips it so the
        # highest score comes first, while the chunk id (smaller first) breaks
        # ties. Result: the order never depends on insertion order.
        # Example: scores 0.5 for "x#1" and "x#0" -> "x#0" comes first.
        scored.sort(key=lambda pair: (-pair[1], pair[0].id))

        # Keep only the top k. An empty store gives [] with no special case.
        return scored[:k]
