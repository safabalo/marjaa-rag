import re
import sys
import unicodedata
from typing import Literal

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from rank_bm25 import BM25Okapi

from marjaa import config
from marjaa.ingest import get_embeddings

Mode = Literal["vector", "bm25", "hybrid"]
CANDIDATES = 20


def tokenize(text: str) -> list[str]:
    # "Crédit," becomes "credit": lowercase, no accents, no punctuation
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.findall(r"\w+", text)


def fuse(rankings: list[list[Document]], k: int = 60) -> list[Document]:
    scores: dict[str, float] = {}
    docs: dict[str, Document] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc.id] = scores.get(doc.id, 0) + 1 / (k + rank)
            docs[doc.id] = doc
    return [docs[i] for i in sorted(scores, key=scores.get, reverse=True)]


class Retriever:
    def __init__(self, embeddings: Embeddings | None = None):
        if not config.INDEX_FILE.exists():
            raise RuntimeError("Index absent. Lancez : uv run python -m marjaa.ingest")
        self.store = InMemoryVectorStore.load(str(config.INDEX_FILE), embeddings or get_embeddings())
        self.docs = [
            Document(id=d["id"], page_content=d["text"], metadata=d["metadata"])
            for d in self.store.store.values()
        ]
        self.bm25 = BM25Okapi([tokenize(d.page_content) for d in self.docs])

    def keyword_search(self, question: str, k: int) -> list[Document]:
        scores = self.bm25.get_scores(tokenize(question))
        best = sorted(range(len(self.docs)), key=lambda i: scores[i], reverse=True)[:k]
        return [self.docs[i] for i in best if scores[i] > 0]  # 0 = no useful match

    def search(self, question: str, k: int = config.TOP_K, mode: Mode = "hybrid") -> list[Document]:
        if mode == "vector":
            return self.store.similarity_search(question, k=k)
        if mode == "bm25":
            return self.keyword_search(question, k)
        vector = self.store.similarity_search(question, k=CANDIDATES)
        return fuse([vector, self.keyword_search(question, CANDIDATES)])[:k]


if __name__ == "__main__":
    question = " ".join(sys.argv[1:])
    retriever = Retriever()
    for mode in ["vector", "bm25", "hybrid"]:
        print(f"\n--- {mode} ---")
        for doc in retriever.search(question, mode=mode):
            print(f"{doc.metadata['document']}, article {doc.metadata['article']}")