"""
ChromaDB vector store wrapper.

Handles collection creation, document upsert, and similarity search.

- Embedding model version is stamped in collection metadata; mismatch
  raises a clear RuntimeError instead of returning silently wrong results.
- search() raises EmptyRAGError when no results are found so callers
  can react instead of silently receiving empty context.
- ChromaDB queries are wrapped in a configurable timeout via a
  watchdog thread (ChromaDB has no native query timeout).
"""

import threading
import chromadb
from rag.embeddings.ollama_embedder import OllamaEmbedder

# Timeout (seconds) for a single ChromaDB query. Override via subclass or env.
CHROMA_QUERY_TIMEOUT = 30


class EmptyRAGError(Exception):
    """Raised when a similarity search returns no documents."""
    pass


class ChromaStore:
    def __init__(
        self,
        persist_dir: str,
        collection_name: str,
        embedder: OllamaEmbedder,
        for_rebuild: bool = False,
    ):
        """
        for_rebuild: open the collection even if it was built with another
        embedding model, because the caller is about to rebuild() it.
        """
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection_name = collection_name
        self.embedder = embedder

        # ── Stamp embed model name in collection metadata ──
        # If the collection already exists with a different model, raise immediately
        # rather than returning plausible-but-wrong embeddings silently.
        existing = self._open_collection()
        stored_model = existing.metadata.get("embed_model", "")
        if stored_model and stored_model != embedder.model and not for_rebuild:
            raise RuntimeError(
                f"Embedding model mismatch: ChromaDB collection '{collection_name}' "
                f"was built with '{stored_model}' but the current embedder is "
                f"'{embedder.model}'. Run 'python main.py --ingest' to rebuild the index."
            )
        self.collection = existing

    def _open_collection(self):
        return self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine", "embed_model": self.embedder.model},
        )

    def rebuild(self, documents: list[dict]) -> int:
        """
        Replace the whole collection. Everything is embedded before the old
        collection is dropped, so a failing embedder leaves it untouched.
        """
        embeddings = self.embedder.embed_batch([d["text"] for d in documents])
        self.client.delete_collection(self.collection_name)
        self.collection = self._open_collection()
        return self._write(documents, embeddings)

    def upsert_documents(self, documents: list[dict]) -> int:
        """
        Insert or update documents.
        Each dict must have 'text' and 'metadata' keys.
        Returns count of documents upserted.
        """
        return self._write(documents, self.embedder.embed_batch([d["text"] for d in documents]))

    def _write(self, documents: list[dict], embeddings: list[list[float]]) -> int:
        ids = []
        texts = []
        metadatas = []

        for i, doc in enumerate(documents):
            # Category included: two folders may hold files of the same name
            doc_id = f"{doc['metadata'].get('category', '')}/{doc['metadata'].get('source', f'doc-{i}')}"
            if "chunk" in doc["metadata"]:
                doc_id = f"{doc_id}#{doc['metadata']['chunk']}"
            ids.append(doc_id)
            texts.append(doc["text"])
            metadatas.append(doc["metadata"])

        batch = self.client.get_max_batch_size()
        for k in range(0, len(ids), batch):
            self.collection.upsert(
                ids=ids[k:k + batch],
                documents=texts[k:k + batch],
                embeddings=embeddings[k:k + batch],
                metadatas=metadatas[k:k + batch],
            )
        return len(ids)

    def search(self, query: str, top_k: int = 5, category: str | None = None) -> list[dict]:
        """
        Similarity search, optionally within one category. Returns list of:
          {"text": ..., "score": ..., "metadata": ...}

        Raises EmptyRAGError if no results are found.
        Raises TimeoutError if ChromaDB does not respond within
        CHROMA_QUERY_TIMEOUT seconds.
        """
        query_embedding = self.embedder.embed(query)

        # ── Watchdog timeout ──
        result_holder: list = []
        exc_holder: list = []

        def _do_query():
            try:
                result_holder.append(
                    self.collection.query(
                        query_embeddings=[query_embedding],
                        n_results=top_k,
                        where={"category": category} if category else None,
                        include=["documents", "metadatas", "distances"],
                    )
                )
            except Exception as e:
                exc_holder.append(e)

        thread = threading.Thread(target=_do_query, daemon=True)
        thread.start()
        thread.join(timeout=CHROMA_QUERY_TIMEOUT)

        if thread.is_alive():
            raise TimeoutError(
                f"ChromaDB query timed out after {CHROMA_QUERY_TIMEOUT}s. "
                "Check disk I/O or increase CHROMA_QUERY_TIMEOUT."
            )
        if exc_holder:
            raise exc_holder[0]

        results = result_holder[0]
        output = []
        for idx in range(len(results["ids"][0])):
            output.append(
                {
                    "text": results["documents"][0][idx],
                    "score": 1.0 - results["distances"][0][idx],  # cosine distance → similarity
                    "metadata": results["metadatas"][0][idx],
                }
            )

        # ── Signal empty results explicitly ──
        if not output:
            raise EmptyRAGError(
                f"No documents found in ChromaDB for query: {query!r}. "
                "Run 'python main.py --ingest' if the collection is empty."
            )

        return output

    @property
    def count(self) -> int:
        return self.collection.count()
