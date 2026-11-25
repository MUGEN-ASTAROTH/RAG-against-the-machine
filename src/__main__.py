from src.chunking.manager import ChunkManager
from pathlib import Path
from src.indexing.bm25 import BM25Index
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
bm = BM25Index()
m.run()
bm.build(m.all_chunks)
ret = bm.search("What activation formats does the fused batched MoE layer return in vLLM?", 5)
for chunk, score in ret:
    print(chunk.file_path, score)
    print('*' * 300)
