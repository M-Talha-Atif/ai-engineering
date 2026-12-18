import re
from dataclasses import dataclass

from app.store import Chunk

# The exact "don't know" text, defined once so every path uses the same string.
IDK = "I don't know based on the documents."


@dataclass
class Answer:
    # What answer() returns: the reply text plus the chunk ids it is allowed
    # to cite, e.g. Answer("Refunds take 5 days. [returns#1]", ["returns#1"])
    text: str
    citations: list[str]


def build_prompt(question: str, chunks: list[Chunk]) -> str:
    # The instruction line must NOT start with "[", or FakeLLM would mistake it
    # for a context line.
    lines = ["Answer only from the context below and cite chunk ids in brackets.", "Context:"]
    # One tagged line per retrieved chunk: "[returns#1] Refunds go back to ..."
    for chunk in chunks:
        lines.append(f"[{chunk.id}] {chunk.text}")
    lines.append(f"Question: {question}")
    return "\n".join(lines)


def answer(question: str, store, llm, k: int = 3, min_score: float = 0.1) -> Answer:
    # `store` and `llm` are passed in (not created here), so tests can use a
    # spy model that records the prompts it receives.

    # 1. Retrieve: top k (chunk, score) pairs, best first.
    results = store.search(question, k=k)

    # 2. Filter: drop weak matches. Hash collisions can give unrelated chunks a
    #    small accidental score (e.g. ~0.06), so we only trust scores >= min_score.
    kept = [chunk for chunk, score in results if score >= min_score]

    # 3. Guard: nothing relevant -> say so and return BEFORE calling the model.
    #    Calling it anyway would invite an answer made from unrelated text.
    if not kept:
        return Answer(IDK, [])

    # 4. Generate: build the prompt from the kept chunks only, then ask the model.
    prompt = build_prompt(question, kept)
    reply = llm.complete(prompt)

    # 5. Verify citations ourselves; never trust the model. Keep an id only if
    #    it was really in the prompt, and only the first time it appears.
    #    Reply "[accounts#0] [ghost#7] [accounts#0]" -> ["accounts#0"]
    #    (ghost#7 was never retrieved, and the repeat is dropped).
    allowed = {chunk.id for chunk in kept}
    citations = []
    for chunk_id in re.findall(r"\[([^\]]+)\]", reply):
        if chunk_id in allowed and chunk_id not in citations:
            citations.append(chunk_id)

    return Answer(reply, citations)
