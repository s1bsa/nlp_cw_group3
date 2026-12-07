import re

from .multi_hop import MultiHopAgent
from ..core import LLM
from ..hotpotqa import Context, Question
from ..retrieval import BM25Index

PARENTHETICAL_RE = re.compile(r"\s*\([^)]*\)\s*$")


def normalise_title(title: str) -> str:
    """'Ed Wood (film)' -> 'ed wood', so a bridge entity can match its article's title."""
    return PARENTHETICAL_RE.sub("", title).strip().lower()


class BM25MultiHopAgent(MultiHopAgent):
    """Multi-hop with our own retrieval: every hop runs a fresh BM25 search over Wikipedia,
    and the LLM picks the next paragraph(s) from the results.

      - Hop 1: search with the question.
      - Later hops with a bridge entity: search with the bridge entity on its own (finds
        its article by title) and with question + bridge entity (adds context); results
        are merged, and paragraphs whose title matches the bridge entity go first.
      - Later hops without a bridge entity (the use_bridge_entity=False ablation): search
        with the question plus the first sentence of each paragraph read so far.

    MultiHopAgent picks from the dataset's 10 paragraphs; this agent changes only where
    the candidates come from, so the two compare retrieval. Prompts and the answer step
    are shared.
    """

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
        """Top-k paragraphs for the query, skipping titles in `exclude`."""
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
            # Interleave the two result lists (entity-only first), dropping duplicates
            merged: list[Context] = []
            seen: set[str] = set()
            for pair in zip(*(self.search(q, read) for q in queries)):
                for ctx in pair:
                    if ctx.title not in seen:
                        seen.add(ctx.title)
                        merged.append(ctx)
            # The bridge entity's own article is the most likely next paragraph
            target = normalise_title(bridge_entity)
            merged.sort(key=lambda ctx: normalise_title(ctx.title) != target)  # stable sort
            return merged[: self.k], queries

        # No bridge entity: expand the question with what has been read so far
        first_sentences = " ".join(ctx.sentences[0] for ctx in retrieved if ctx.sentences)
        query = f"{question.question} {first_sentences}"
        return self.search(query, read), [query]

    def fallback_paragraphs(self, question: Question) -> list[Context]:
        return self.index.search(question.question, k=self.k)
