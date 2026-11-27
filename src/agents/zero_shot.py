from .base import Agent
from .schemas import AnswerOutput
from ..core import LLM
from ..hotpotqa import Question, Prediction

class ZeroShotAgent(Agent):
    def __init__(self, llm: LLM) -> None:
        super().__init__(llm)

    def answer(self, question: Question) -> Prediction:
        response = self.llm.generate(
            messages=[
                {
                    "role": "system",
                    "content": "Answer the question concisely. Return only the answer",
                },
                {
                    "role": "user",
                    "content": question.question,
                }
            ],
            response_format=AnswerOutput,
        )
        return Prediction(answer=response.answer)