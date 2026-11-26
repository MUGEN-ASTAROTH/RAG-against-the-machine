from src.chunking.manager import ChunkManager
from src.indexing.bm25 import BM25Index
from src.indexing.vector import VectorIndex

from pathlib import Path
import threading
import queue


class Worker:
    def __init__(self):
        self.tasks = None

        self._thread = threading.Thread(
            target=self._run
        )

    def _run(self):
        while self.target is None:
            threading.Event().wait(0.1)

        while not self._tasks.empty():
            func, args, kwargs = self._tasks.get()

            func(*args, **kwargs)

            self._tasks.task_done()

    def start(self):
        self._thread.start()

    def set_tasks(self, tasks):
        self._tasks = tasks


class IndexManager:
    def __init__(self, raw_dir, max_chunk_size):
        self._raw_dir = raw_dir
        self._processed_dir = Path("data/processed")
        self._max_chunk_size = max_chunk_size
        self._raw_dir.mkdir(parents=True, exist_ok=True)
        self._processed_dir.mkdir(parents=True, exist_ok=True)
        self._chunker = ChunkManager(self._raw_dir, self._processed_dir, self._max_chunk_size)
        self._indexers = [BM25Index(), VectorIndex()]

    def _index_corpus(self):
        diff = self._chunker.run()
        for indexer in self._indexers:
            worker = Worker()
            worker.set_tasks(self._apply_diff(indexer, diff))

    def _apply_diff(self, indexer, diff):
        tasks = queue.Queue()
        if indexer.load():
            removed_chunks = {}
            added_chunks = {}
            chunks_map = indexer.chunk_map
            added = diff.added_files
            removed = diff.changed_files | diff.removed_files
            for path, chunks in chunks_map.items():
                if path in removed:
                    removed_chunks.update(chunks)
                elif path in added:
                    added_chunks.update(chunks)
            tasks.put((indexer.remove_documents, (removed_chunks), {}))
            tasks.put((indexer.add_documents, (added_chunks), {}))
        else:
            tasks.put((indexer.build, (self._chunker.all_chunks), {}))
        tasks.put((indexer.save, (), {}))
        return tasks
