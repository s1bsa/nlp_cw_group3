from abc import ABC, abstractmethod
from typing import Any

from .formatting import filter_facts
from .schemas import AnswerWithFactsOutput
from ..core import LLM
from ..hotpotqa import Context, Question, Prediction

class Agent(ABC):
    def __init__(self, llm: LLM) -> None:
        self.llm = llm
        # Per-question record of what the agent did (retrieved titles, hops...) for error analysis
        self.traces: dict[str, dict[str, Any]] = {}

    @abstractmethod
    def answer(self, question: Question) -> Prediction:
        pass

    def answer_from(self, paragraphs: list[Context], system: str, user: str) -> Prediction:
        """The final answer step every retrieval agent shares: ask for the answer and its
        supporting facts, then drop facts that do not exist in the given paragraphs."""
        response = self.llm.ask(system, user, AnswerWithFactsOutput)
        return Prediction(
            answer=response.answer.strip(),
            supporting_facts=filter_facts(response.supporting_facts, paragraphs),
        )
