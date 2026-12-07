"""BM25 index over Wikipedia paragraphs, built with LangChain's BM25Retriever.

Build it once (scripts/build_bm25_index.py), save it to disk, then any agent can load it
and call `search(query, k)`, which returns paragraphs as the project's `Context` objects
(the same type as `question.context`), so they can go straight into the existing prompts.
"""

import bz2
import json
import pickle
import re
import tarfile
from collections.abc import Iterable, Iterator
from pathlib import Path

from langchain_community.retrievers import BM25Retriever

from ..hotpotqa import Context, HotpotQADataset

STOPWORDS = frozenset(
    "a an and are as at be but by for from has have he her his i in is it its of on or "
    "she that the their they this to was were what when where which who whom why will with".split()
)
TOKEN_RE = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    """Lowercase, split into words, drop common stopwords.

    LangChain's default just splits on spaces, so "Drescher," and "drescher" would not
    match. Kept as a top-level function so the saved index can be pickled and reloaded.
    """
    return [token for token in TOKEN_RE.findall(text.lower()) if token not in STOPWORDS]


def _to_context(article: dict) -> Context | None:
    """One line of the HotpotQA Wikipedia dump -> Context(title, sentences)."""
    title = article.get("title", "").strip()
    text = article.get("text") or []
    # Intro-paragraph dump: text = [sentence, ...]. Full dump: text = [[sentence, ...], ...]
    if text and isinstance(text[0], list):
        text = next((paragraph for paragraph in text if paragraph), [])
    sentences = [sentence for sentence in text if sentence.strip()]
    if not title or not sentences:
        return None
    return Context(title=title, sentences=sentences)


def iter_wikipedia(path: Path, max_docs: int | None = None) -> Iterator[Context]:
    """Stream paragraphs from the HotpotQA Wikipedia intro-paragraph dump.

    `path` can be the downloaded .tar.bz2 file itself (read without unpacking), the
    folder it unpacks to (every small .bz2 file holds one JSON article per line), or an
    uncompressed .tsv/.jsonl file with one JSON article per line (the Hugging Face mirror).
    """

    def from_lines(raw: bytes) -> Iterator[Context]:
        for line in bz2.decompress(raw).splitlines():
            if line.strip():
                context = _to_context(json.loads(line))
                if context is not None:
                    yield context

    def all_contexts() -> Iterator[Context]:
        if path.suffix in {".tsv", ".jsonl", ".json"}:
            # Uncompressed copy of the same dump (e.g. the Hugging Face mirror
            # LovinYou/enwiki-20171001-pages-meta-current-withlinks-abstracts): one JSON article per line
            with path.open(encoding="utf-8") as file:
                for line in file:
                    if line.strip():
                        context = _to_context(json.loads(line))
                        if context is not None:
                            yield context
        elif path.is_dir():
            for file in sorted(path.rglob("*.bz2")):
                yield from from_lines(file.read_bytes())
        else:
            with tarfile.open(path, "r|bz2") as archive:
                for member in archive:
                    if member.isfile() and member.name.endswith(".bz2"):
                        yield from from_lines(archive.extractfile(member).read())

    for count, context in enumerate(all_contexts()):
        if max_docs is not None and count >= max_docs:
            return
        yield context


def iter_dataset_paragraphs(dataset: HotpotQADataset) -> Iterator[Context]:
    """Every distinct paragraph found in a dataset file's `context` fields.

    A small corpus for quick testing only: real results should use the Wikipedia dump.
    """
    seen: set[str] = set()
    for question in dataset:
        for context in question.context:
            if context.title not in seen:
                seen.add(context.title)
                yield context


class BM25Index:
    def __init__(self, retriever: BM25Retriever) -> None:
        self.retriever = retriever

    @classmethod
    def build(cls, paragraphs: Iterable[Context]) -> "BM25Index":
        texts, metadatas = [], []
        for context in paragraphs:
            # The title is part of the indexed text: titles carry a lot of signal in HotpotQA
            texts.append(f"{context.title}. {' '.join(s.strip() for s in context.sentences)}")
            metadatas.append({"title": context.title, "sentences": context.sentences})
        retriever = BM25Retriever.from_texts(texts, metadatas=metadatas, preprocess_func=tokenize)
        return cls(retriever)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as file:
            pickle.dump(self.retriever, file, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: Path) -> "BM25Index":
        with path.open("rb") as file:
            return cls(pickle.load(file))

    def __len__(self) -> int:
        return len(self.retriever.docs)

    def search(self, query: str, k: int = 10) -> list[Context]:
        """Top-k paragraphs for the query, best first."""
        self.retriever.k = k
        documents = self.retriever.invoke(query)
        return [
            Context(title=doc.metadata["title"], sentences=doc.metadata["sentences"])
            for doc in documents
        ]
