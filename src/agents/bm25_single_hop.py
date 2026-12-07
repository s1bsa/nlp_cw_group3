from typing import Any

from .schemas import AnswerWithFactsOutput
from .single_hop import SYSTEM_PROMPT, SingleHopAgent
from ..core import LLM
from ..hotpotqa import Question, Prediction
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
        # Retrieved titles per question, for retrieval recall and error analysis
        self.traces: dict[str, dict[str, Any]] = {}

    def answer(self, question: Question) -> Prediction:
        paragraphs = self.index.search(question.question, k=self.k)
        self.traces[question.id] = {"retrieved": [ctx.title for ctx in paragraphs]}

        response = self.llm.generate(
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Paragraphs:\n\n{self.format_paragraphs(paragraphs)}\n\n"
                        f"Question: {question.question}"
                    ),
                },
            ],
            response_format=AnswerWithFactsOutput,
        )
        return Prediction(
            answer=response.answer.strip(),
            supporting_facts=self.filter_facts(response.supporting_facts, paragraphs),
        )
