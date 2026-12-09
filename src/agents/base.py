from abc import ABC, abstractmethod
from typing import Any

from .formatting import filter_facts
from .schemas import AnswerWithFactsOutput
from ..core import LLM
from ..hotpotqa import Context, Question, Prediction

class Agent(ABC):
    def __init__(self, llm: LLM) -> None:
        self.llm = llm
        # Per-question record of retrieval steps, for error analysis
        self.traces: dict[str, dict[str, Any]] = {}

    @abstractmethod
    def answer(self, question: Question) -> Prediction:
        pass

    # Shared final step: answer + supporting facts, dropping facts not in the paragraphs
    def answer_from(self, paragraphs: list[Context], system: str, user: str) -> Prediction:
        response = self.llm.ask(system, user, AnswerWithFactsOutput)
        return Prediction(
            answer=response.answer.strip(),
            supporting_facts=filter_facts(response.supporting_facts, paragraphs),
        )
