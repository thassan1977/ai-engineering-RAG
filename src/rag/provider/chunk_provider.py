from rag.model.chunk import Chunk
from rag.model.document import Document
from rag.utils.tokenizer import Tokenizer

CHUNK_SIZE = 50
CHUNK_OVERLAP = 20


class ChunkProvider:
    chunk_size: int
    chunk_overlap: int
    tokenizer: Tokenizer

    def __init__(
        self, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP, tokenizer: Tokenizer | None = None
    ):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap must be non-negative")
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be less than chunk_size")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.tokenizer = tokenizer or Tokenizer()  # Use default tokenizer if null

    def get_chunks(self, document: Document) -> list[Chunk]:
        if document is None:
            raise ValueError("Document cannot be null")

        if document.content is None or document.content.strip() == "":
            raise ValueError("Document content cannot be None or empty")

        spans = self.tokenizer.tokenize_with_spans(document.content)
        if not spans:
            raise ValueError("document has no tokens after tokenization")

        step = self.chunk_size - self.chunk_overlap
        chunks: list[Chunk] = []

        for start in range(0, len(spans), step):
            chunk_spans = spans[start : start + self.chunk_size]

            if not chunk_spans:
                break

            start_char = chunk_spans[0][1]
            end_char = chunk_spans[-1][2]

            chunks.append(
                Chunk(
                    id=f"{document.id}_{len(chunks)}",
                    doc_id=document.id,
                    text=document.content[start_char:end_char],
                    section_path="",
                    character_offsets=(start_char, end_char),
                    token_count=len(chunk_spans),
                )
            )

            if start + self.chunk_size >= len(spans):
                break
        return chunks
