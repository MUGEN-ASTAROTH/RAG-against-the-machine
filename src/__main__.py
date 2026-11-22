from src.chunking.document_chunker import DocumentChunker
from pathlib import Path

chunker = DocumentChunker()
chunks = chunker.chunk(Path("test.txt"))
for chunk in chunks:
    print(chunk.content)
    print("*" * 300)
