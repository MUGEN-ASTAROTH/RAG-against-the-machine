from src.chunking.factory import ChunkManager
from pathlib import Path
import pickle
# chunker = DocumentChunker()
# chunks = chunker.chunk(Path("test.txt"))
# for chunk in chunks:
#     print(chunk.content)
#     print("*" * 300)
# import os

# mtime = os.path.getmtime("test.txt")
# print(mtime)
# from pathlib import Path

# directory = Path("data/raw")

# for item in directory.rglob("*"):
#     print(item)
m = ChunkManager(
    Path("data/raw"),
    Path("data/clean")
)
print(m.run())
