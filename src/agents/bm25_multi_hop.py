import re

from .multi_hop import MultiHopAgent
from ..core import LLM
from ..hotpotqa import Context, Question
from ..retrieval import BM25Index

PARENTHETICAL_RE = re.compile(r"\s*\([^)]*\)\s*$")


def normalise_title(title: str) -> str:
    return PARENTHETICAL_RE.sub("", title).strip().lower()


# MultiHopAgent, but each hop's candidates come from a BM25 search over Wikipedia:
#   hop 1: the question
#   later hops: the bridge entity, alone and with the question (title matches first),
#   or with no bridge entity, the question + first sentence of each paragraph read
class BM25MultiHopAgent(MultiHopAgent):
    def __init__(
        self,
        llm: LLM,
        index: BM25Index,
        k: int = 10,
        use_bridge_entity: bool = True,
        num_hops: int = 2,
        paragraphs_per_hop: int = 1,
    ) -> None:
        super().__init__(
            llm,
            use_bridge_entity=use_bridge_entity,
            num_hops=num_hops,
            paragraphs_per_hop=paragraphs_per_hop,
        )
        self.index = index
        self.k = k

    def search(self, query: str, exclude: set[str]) -> list[Context]:
        # Top-k paragraphs, skipping titles in `exclude`
        results = self.index.search(query, k=self.k + len(exclude))
        return [ctx for ctx in results if ctx.title not in exclude][: self.k]

    def candidates_for_hop(
        self,
        question: Question,
        hop: int,
        retrieved: list[Context],
        bridge_entity: str | None,
    ) -> tuple[list[Context], list[str]]:
        read = {ctx.title for ctx in retrieved}

        if hop == 0 or not retrieved:
            query = question.question
            return self.search(query, read), [query]

        if bridge_entity:
            queries = [bridge_entity, f"{question.question} {bridge_entity}"]
            # Interleave both result lists, dropping duplicates
            merged: list[Context] = []
            seen: set[str] = set()
            for pair in zip(*(self.search(q, read) for q in queries)):
                for ctx in pair:
                    if ctx.title not in seen:
                        seen.add(ctx.title)
                        merged.append(ctx)
            # The bridge entity's own article goes first
            target = normalise_title(bridge_entity)
            merged.sort(key=lambda ctx: normalise_title(ctx.title) != target)
            return merged[: self.k], queries

        # No bridge entity: add what has been read to the query
        first_sentences = " ".join(ctx.sentences[0] for ctx in retrieved if ctx.sentences)
        query = f"{question.question} {first_sentences}"
        return self.search(query, read), [query]

    def fallback_paragraphs(self, question: Question) -> list[Context]:
        return self.index.search(question.question, k=self.k)
