"""BM25 index over Wikipedia paragraphs, built with the bm25s library.

Build it once (scripts/build_bm25_index.py), save it to disk, then any agent can load it
and call `search(query, k)`, which returns paragraphs as the project's `Context` objects
(the same type as `question.context`), so they can go straight into the existing prompts.

bm25s precomputes every BM25 score into a sparse matrix, so a search only touches the
paragraphs that contain a query word: milliseconds over 5M paragraphs, where LangChain's
BM25Retriever (rank_bm25) loops over every paragraph in Python for every query word.
"""

import bz2
import json
import re
import tarfile
import threading
from collections.abc import Iterable, Iterator
from pathlib import Path

import bm25s
import numpy as np
from bm25s.tokenization import Tokenized

from ..hotpotqa import Context, HotpotQADataset

STOPWORDS = frozenset(
    "a an and are as at be but by for from has have he her his i in is it its of on or "
    "she that the their they this to was were what when where which who whom why will with".split()
)
TOKEN_RE = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    """Lowercase, split into words, drop common stopwords.

    Splitting on spaces alone would make "Drescher," and "drescher" different words.
    Used both when building the index and for every query, so the two always match.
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
    """A BM25 index saved as a folder:

      bm25s/            the bm25s score matrix and vocabulary
      paragraphs.jsonl  one {"title", "sentences"} paragraph per line, in index order
      offsets.npy       byte offset of each line, so a paragraph is read only when returned

    Paragraph texts stay on disk, so loading takes seconds and little memory.
    """

    # Same BM25 parameters as rank_bm25's defaults, which the previous LangChain index used
    K1 = 1.5
    B = 0.75

    def __init__(self, path: Path) -> None:
        self.path = path
        self.retriever = bm25s.BM25.load(path / "bm25s", mmap=True, show_progress=False)
        self.offsets = np.load(path / "offsets.npy")
        self._paragraphs_file = (path / "paragraphs.jsonl").open("rb")
        # seek + readline on the shared file must not interleave when agents run in threads
        self._file_lock = threading.Lock()

    @classmethod
    def build(cls, paragraphs: Iterable[Context], path: Path) -> "BM25Index":
        """Index the paragraphs, save the index to the `path` folder and return it loaded."""
        path.mkdir(parents=True, exist_ok=True)
        vocab: dict[str, int] = {}
        token_ids: list[list[int]] = []
        offsets: list[int] = []
        with (path / "paragraphs.jsonl").open("wb") as out:
            for context in paragraphs:
                # The title is part of the indexed text: titles carry a lot of signal in HotpotQA
                text = f"{context.title}. {' '.join(s.strip() for s in context.sentences)}"
                # Token ids from one shared vocabulary keep memory low for millions of paragraphs
                token_ids.append([vocab.setdefault(token, len(vocab)) for token in tokenize(text)])
                offsets.append(out.tell())
                line = json.dumps({"title": context.title, "sentences": context.sentences})
                out.write(line.encode("utf-8") + b"\n")

        retriever = bm25s.BM25(k1=cls.K1, b=cls.B)
        retriever.index(Tokenized(ids=token_ids, vocab=vocab), show_progress=True)
        retriever.save(path / "bm25s", show_progress=False)
        np.save(path / "offsets.npy", np.array(offsets, dtype=np.int64))
        return cls(path)

    @classmethod
    def load(cls, path: Path) -> "BM25Index":
        return cls(path)

    def __len__(self) -> int:
        return len(self.offsets)

    def paragraph(self, doc_id: int) -> Context:
        with self._file_lock:
            self._paragraphs_file.seek(int(self.offsets[doc_id]))
            line = self._paragraphs_file.readline()
        record = json.loads(line)
        return Context(title=record["title"], sentences=record["sentences"])

    def search(self, query: str, k: int = 10) -> list[Context]:
        """Top-k paragraphs for the query, best first. Paragraphs sharing no word with
        the query are never returned, so the list can be shorter than k."""
        tokens = tokenize(query)
        if not tokens or k <= 0:
            return []
        doc_ids, scores = self.retriever.retrieve(
            [tokens], k=min(k, len(self)), show_progress=False
        )
        return [
            self.paragraph(int(doc_id))
            for doc_id, score in zip(doc_ids[0], scores[0])
            if score > 0
        ]
