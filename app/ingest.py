from pathlib import Path

from app.chunking import chunk_words
from app.store import Chunk


def load_chunks(folder: str, size: int = 60, overlap: int = 10) -> list[Chunk]:
    # Reads every .md file in `folder`, cuts each into overlapping word
    # chunks and labels each chunk, e.g. returns.md -> returns#0, returns#1, ...
    chunks = []

    # glob("*.md") lists the Markdown files. sorted() fixes the order
    # (accounts, returns, shipping) because the OS gives no order guarantee,
    # and we want the same chunks in the same order on every run.
    for path in sorted(Path(folder).glob("*.md")):
        # stem = file name without extension: "returns.md" -> "returns".
        # (path.name would wrongly give ids like "returns.md#0".)
        doc_id = path.stem

        # Explicit utf-8 because Windows may default to another encoding.
        text = path.read_text(encoding="utf-8")

        # enumerate gives each piece its position 0, 1, 2, ...
        # Example id: doc_id "returns" + "#" + position 1 -> "returns#1".
        # Each file is about 130 words: with size 60 and overlap 10 that is 3 chunks.
        for position, piece in enumerate(chunk_words(text, size, overlap)):
            chunks.append(Chunk(id=f"{doc_id}#{position}", doc_id=doc_id, text=piece))

    return chunks
