from .single_hop import SingleHopAgent
from ..core import LLM
from ..hotpotqa import Context, Question
from ..retrieval import BM25Index


class BM25SingleHopAgent(SingleHopAgent):
    """Single-hop RAG with our own retrieval: one BM25 search with the question,
    then the same answer prompt as SingleHopAgent over the top-k paragraphs.

    SingleHopAgent reads the dataset's own top-10 paragraphs (question.context);
    this agent replaces them with our BM25 results, so the two compare retrievers.
    """

    def __init__(self, llm: LLM, index: BM25Index, k: int = 10) -> None:
        super().__init__(llm)
        self.index = index
        self.k = k

    def paragraphs(self, question: Question) -> list[Context]:
        paragraphs = self.index.search(question.question, k=self.k)
        self.traces[question.id] = {"retrieved": [ctx.title for ctx in paragraphs]}
        return paragraphs
