from .base import Agent
from ..hotpotqa import Question

class ZeroShotAgent(Agent):

    def answer(self, question: Question) -> str:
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
            ]
        )
        return response