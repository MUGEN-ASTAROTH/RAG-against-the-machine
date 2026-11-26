from src.chunking.manager import ChunkManager
from pathlib import Path
from src.indexing.vector import VectorIndex
import time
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
start = time.perf_counter()
m = ChunkManager(
    Path("data/raw"),
    Path("data/clean")
)
bm = VectorIndex()
m.run()
# print(len(diff.added_files), len(diff.removed_files), len(diff.changed_files))
bm.build(m.all_chunks)
ret = bm.search("What activation formats does the fused batched MoE layer return in vLLM?", 5)
end = time.perf_counter()
for score, chunk in ret:
    print(score, chunk.content)
    print('*' * 300)

runtime = end - start

print(f"Runtime: {runtime:.6f} seconds")
