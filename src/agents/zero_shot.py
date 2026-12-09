from .base import Agent
from .schemas import AnswerOutput
from ..hotpotqa import Question, Prediction

SYSTEM_PROMPT = "Answer the question concisely. Return only the answer"


# No paragraphs: the LLM answers from its own knowledge
class ZeroShotAgent(Agent):
    def answer(self, question: Question) -> Prediction:
        response = self.llm.ask(SYSTEM_PROMPT, question.question, AnswerOutput)
        return Prediction(answer=response.answer.strip())
