from .single_hop import SingleHopAgent
from ..core import LLM
from ..hotpotqa import Context, Question
from ..retrieval import BM25Index


# SingleHopAgent, but the paragraphs come from one BM25 search instead of question.context
class BM25SingleHopAgent(SingleHopAgent):
    def __init__(self, llm: LLM, index: BM25Index, k: int = 10) -> None:
        super().__init__(llm)
        self.index = index
        self.k = k

    def paragraphs(self, question: Question) -> list[Context]:
        paragraphs = self.index.search(question.question, k=self.k)
        self.traces[question.id] = {"retrieved": [ctx.title for ctx in paragraphs]}
        return paragraphs
