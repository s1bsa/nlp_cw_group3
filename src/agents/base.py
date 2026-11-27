from abc import ABC, abstractmethod

from ..core import LLM
from ..hotpotqa import Question, Prediction

class Agent(ABC):
    def __init__(self, llm: LLM) -> None:
        self.llm = llm

    @abstractmethod
    def answer(self, question: Question) -> Prediction:
        pass
