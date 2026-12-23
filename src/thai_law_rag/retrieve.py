"""Find the sections of law that answer a question.

Three retrievers over the same sections:
- bm25:   keyword match on Thai words (PyThaiNLP tokenizer). Strong on legal terms and section numbers.
- dense:  multilingual sentence embeddings (fastembed, ONNX, no PyTorch). Strong on paraphrases,
          e.g. "เจ้าของหอ" for "ผู้ประกอบกิจการหอพัก". The default: best on the evaluation set.
- hybrid: Reciprocal Rank Fusion of the two rankings.

Usage: uv run law-index [--model MODEL]   # precompute passage embeddings into data/index/
"""

import argparse
import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cache

import numpy as np
from pythainlp.corpus import thai_stopwords
from pythainlp.tokenize import word_tokenize
from rank_bm25 import BM25Okapi

from thai_law_rag.config import DEFAULT_EMBEDDING_MODEL, INDEX_DIR, LAWS_BY_SLUG
from thai_law_rag.corpus import Section, load_sections
from thai_law_rag.text import normalize

METHODS = ("bm25", "dense", "hybrid")
PASSAGE_CHARS = 400  # MiniLM reads ~128 tokens, so long sections are embedded in pieces
RRF_K = 60
CANDIDATES = 50  # how deep each ranking goes into the fusion

# Some embedding models are trained with instruction prefixes.
PREFIXES = {
    "intfloat/multilingual-e5-large": ("query: ", "passage: "),
    "google/embeddinggemma-300m": ("task: search result | query: ", "title: none | text: "),
}

_TOKEN_RE = re.compile(r"\w", re.UNICODE)


@cache
def _stopwords() -> frozenset[str]:
    # Words that are frequent in Thai but carry no meaning for search. Keep negations,
    # "ห้าม" and the like: they change the meaning of a legal question.
    keep = {"ไม่", "ห้าม", "มิ", "ต้อง", "ได้", "เว้นแต่"}
    return frozenset(thai_stopwords()) - keep


def tokenize(text: str) -> list[str]:
    tokens = word_tokenize(normalize(text).lower(), engine="newmm", keep_whitespace=False)
    stop = _stopwords()
    return [t for t in tokens if _TOKEN_RE.search(t) and t not in stop]


def section_label(s: Section) -> str:
    law = LAWS_BY_SLUG[s.law].short
    return f"{law} มาตรา {s.number}" if s.number[0].isdigit() else f"{law} ({s.number})"


def search_text(s: Section) -> str:
    """What the retrievers see: the law's name and chapter give context the section text lacks."""
    return f"{section_label(s)}\n{s.chapter}\n{s.text}"


def split_passages(text: str, size: int = PASSAGE_CHARS) -> list[str]:
    """Greedy split on line breaks (paragraphs and numbered items), then on spaces for long lines."""
    pieces: list[str] = []
    for line in text.split("\n"):
        while len(line) > size:
            cut = line.rfind(" ", 0, size)
            cut = cut if cut > size // 2 else size
            pieces.append(line[:cut])
            line = line[cut:].lstrip()
        pieces.append(line)
    passages, current = [], ""
    for piece in pieces:
        if current and len(current) + len(piece) + 1 > size:
            passages.append(current)
            current = piece
        else:
            current = f"{current}\n{piece}" if current else piece
    if current:
        passages.append(current)
    return passages


@dataclass
class Hit:
    section: Section
    score: float
    rank: int


def _model_file(model: str) -> str:
    return re.sub(r"[^\w.-]", "_", model)


class DenseIndex:
    def __init__(self, sections: list[Section], model: str = DEFAULT_EMBEDDING_MODEL):
        self.model_name = model
        self.query_prefix, self.passage_prefix = PREFIXES.get(model, ("", ""))
        self.passages: list[str] = []
        self.owner: list[int] = []  # passage -> section index
        for i, s in enumerate(sections):
            head = section_label(s)
            for p in split_passages(s.text):
                self.passages.append(f"{head}\n{p}")
                self.owner.append(i)
        self.owner_arr = np.array(self.owner)
        self.n_sections = len(sections)
        self.vectors = self._load_or_embed()

    @property
    def path(self):
        return INDEX_DIR / f"{_model_file(self.model_name)}.npz"

    @cache  # noqa: B019 - one index per process, the cache lives as long as it does
    def _model(self):
        from fastembed import TextEmbedding

        return TextEmbedding(self.model_name)

    def _embed(self, texts: Iterable[str]) -> np.ndarray:
        vectors = np.array(list(self._model().embed(list(texts), batch_size=32)), dtype=np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def _load_or_embed(self) -> np.ndarray:
        if self.path.exists():
            saved = np.load(self.path, allow_pickle=False)
            if saved["passages"].tolist() == self.passages:
                return saved["vectors"]
        vectors = self._embed(self.passage_prefix + p for p in self.passages)
        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.path, vectors=vectors, passages=np.array(self.passages))
        return vectors

    def scores(self, query: str) -> np.ndarray:
        """Cosine similarity of each section: the best of its passages."""
        q = self._embed([self.query_prefix + normalize(query)])[0]
        passage_scores = self.vectors @ q
        section_scores = np.full(self.n_sections, -1.0, dtype=np.float32)
        np.maximum.at(section_scores, self.owner_arr, passage_scores)
        return section_scores


class Retriever:
    def __init__(self, sections: list[Section] | None = None, model: str = DEFAULT_EMBEDDING_MODEL):
        self.sections = sections if sections is not None else load_sections()
        self.bm25 = BM25Okapi([tokenize(search_text(s)) for s in self.sections])
        self.model = model
        self._dense: DenseIndex | None = None

    @property
    def dense(self) -> DenseIndex:
        if self._dense is None:  # loading the model is slow, only do it when asked
            self._dense = DenseIndex(self.sections, self.model)
        return self._dense

    def _scores(self, query: str, method: str) -> np.ndarray:
        if method == "bm25":
            return np.asarray(self.bm25.get_scores(tokenize(query)), dtype=np.float32)
        if method == "dense":
            return self.dense.scores(query)
        if method == "hybrid":
            fused = np.zeros(len(self.sections), dtype=np.float32)
            for m in ("bm25", "dense"):
                order = np.argsort(-self._scores(query, m), kind="stable")[:CANDIDATES]
                fused[order] += 1.0 / (RRF_K + np.arange(1, len(order) + 1))
            return fused
        raise ValueError(f"unknown method {method!r}, expected one of {METHODS}")

    def search(self, query: str, k: int = 5, method: str = "dense", laws: Iterable[str] | None = None) -> list[Hit]:
        scores = self._scores(query, method)
        if laws:
            allowed = set(laws)
            mask = np.array([s.law in allowed for s in self.sections])
            scores = np.where(mask, scores, -np.inf)
        order = np.argsort(-scores, kind="stable")[:k]
        return [Hit(self.sections[i], float(scores[i]), r + 1) for r, i in enumerate(order) if np.isfinite(scores[i])]


def load_retriever(model: str = DEFAULT_EMBEDDING_MODEL) -> tuple[Retriever, str | None]:
    """Build a retriever and warm up the embedding model.

    The model is downloaded from Hugging Face on first use. When that fails (offline, hub down),
    return the retriever anyway with the error message, so callers can fall back to BM25.
    """
    retriever = Retriever(model=model)
    try:
        retriever.search("โหลดโมเดล", method="dense")
    except Exception as exc:  # network, hub outage, corrupt cache: BM25 still works
        retriever._dense = None
        return retriever, f"{type(exc).__name__}: {exc}"
    return retriever, None


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute passage embeddings")
    parser.add_argument("--model", default=DEFAULT_EMBEDDING_MODEL)
    args = parser.parse_args()
    retriever = Retriever(model=args.model)
    index = retriever.dense
    print(f"{len(index.passages)} passages from {index.n_sections} sections -> {index.path.name}")
    for hit in retriever.search("เก็บข้อมูลส่วนบุคคลโดยไม่ขอความยินยอมได้ไหม"):
        print(f"{hit.rank}. {section_label(hit.section)}  ({hit.score:.4f})")


if __name__ == "__main__":
    main()
