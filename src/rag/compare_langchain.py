"""The same hybrid search built with LangChain, for comparison only (NFR-1, ADR 0011).

The app never uses this. The evaluation does, when the optional packages are installed with
`uv sync --group compare`; importing this module without them fails.

It searches the chunks that are already saved, so nothing is built twice. Three parts of LangChain
are used: a retriever over our Chroma collection, BM25Retriever, and EnsembleRetriever, which
merges the two lists with the same Reciprocal Rank Fusion formula as `rag.retrieve.rrf_merge`.
"""

from collections.abc import Callable
from pathlib import Path

from langchain_chroma import Chroma
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langsmith import tracing_context

from rag.chunk import context_line
from rag.index import SearchData, open_client
from rag.keyword import split_words
from rag.llm.base import Embedder
from rag.retrieve import RRF_K, TOP_K, SearchResult, to_result

ID_KEY = "chunk_id"  # where EnsembleRetriever looks to see that two documents are the same chunk


class EmbedderAdapter(Embeddings):
    """Lets LangChain use our own embedder, so embedding calls stay in `rag.llm` (FR-12).

    LangChain calls `embed_query` for questions only, and our embedder adds the bge prefix there.
    """

    def __init__(self, embedder: Embedder) -> None:
        self._embedder = embedder

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embedder.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._embedder.embed_query(text)


def add_chunk_ids(documents: list[Document]) -> list[Document]:
    """Copy each document's id into its metadata, the only place EnsembleRetriever can read it."""
    return [
        Document(
            id=doc.id, page_content=doc.page_content, metadata={**doc.metadata, ID_KEY: doc.id}
        )
        for doc in documents
    ]


def keyword_documents(chunks: dict[str, tuple[str, dict]]) -> list[Document]:
    """The documents for LangChain's BM25, from each chunk's id, text and metadata.

    Our keyword search also reads the context line, which Chroma does not store, so it is added
    back here. Then the comparison is about LangChain's BM25 and merging, not about the input.
    """
    documents = []
    for id_, (text, metadata) in chunks.items():
        context = context_line(metadata["chapter"], metadata.get("section"), metadata.get("title"))
        documents.append(Document(id=id_, page_content=f"{context}\n{text}", metadata=metadata))
    return add_chunk_ids(documents)


def build_langchain_search(
    data: SearchData, embedder: Embedder, index_dir: Path, k: int = TOP_K
) -> Callable[[str], list[SearchResult]]:
    """Set up LangChain's hybrid search over the chunks in `data`, and return it as a function.

    `index_dir` is the folder `data` was opened from. The results have no score, because
    EnsembleRetriever does not return any.
    """
    stored = data.collection.get(include=["documents", "metadatas"])
    chunks = {
        id_: (text, metadata)
        for id_, text, metadata in zip(
            stored["ids"], stored["documents"], stored["metadatas"], strict=True
        )
    }

    store = Chroma(
        client=open_client(index_dir),
        collection_name=data.collection.name,
        embedding_function=EmbedderAdapter(embedder),
        create_collection_if_not_exists=False,  # only ever read the existing one
    )
    by_meaning = store.as_retriever(search_kwargs={"k": k}) | add_chunk_ids

    by_keyword = BM25Retriever.from_documents(
        keyword_documents(chunks), preprocess_func=split_words, k=k
    )

    ensemble = EnsembleRetriever(
        retrievers=[by_meaning, by_keyword], weights=[0.5, 0.5], c=RRF_K, id_key=ID_KEY
    )

    def search(question: str) -> list[SearchResult]:
        # LangChain can send every call to its LangSmith website if the computer is set up for it.
        with tracing_context(enabled=False):
            found = ensemble.invoke(question)[:k]
        return [
            to_result(doc.metadata[ID_KEY], *chunks[doc.metadata[ID_KEY]], None) for doc in found
        ]

    return search
