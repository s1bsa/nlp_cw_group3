from pydantic import BaseModel

from .base import Agent
from ..core import LLM
from ..hotpotqa import Question, Prediction

SYSTEM_PROMPT = """You answer multi-hop questions from the HotpotQA benchmark using only your own knowledge.

## The input
You get a question only. No Wikipedia paragraphs are provided.

## How the questions work
- Bridge questions need two steps: first identify an intermediate entity (e.g. "the director of film X"), then recall a fact about that entity (e.g. "where was that director born").
- Comparison questions compare two entities on the same attribute (e.g. "Which was founded first, A or B?" or "Are A and B both American?").

## Steps (write them in `reasoning`, at most 3 short sentences)
1. Name the entity or entities the question is really about.
2. Follow the chain to the fact that answers the question.
3. Check the answer is the type the question asks for (person, date, number, place, yes/no, one of the two named entities).

## answer
- Give the shortest exact answer, e.g. "1957", "Phil Spector", "New York City". Do not add explanation or end with a full stop.
- Match the granularity asked: "which city" -> only the city, "what year" -> only the year.
- For "which of A or B" questions, answer with the entity's name exactly as written in the question.
- Answer "yes" or "no" ONLY if the question is a yes/no question (it starts with Is/Are/Was/Were/Do/Does/Did/Can/Could/Has/Have). Otherwise never answer yes/no.
- Never answer "unknown", "not sure" or similar: a specific guess is always better."""


class ClosedBookOutput(BaseModel):
    reasoning: str
    answer: str


class ClosedBookAgent(Agent):
    """Closed-book baseline: the LLM answers from its own knowledge, with no paragraphs.

    Uses the same answer rules and short reasoning step as SingleHopAgent, so the only
    difference between the two is whether paragraphs are given (a clean ablation).
    Closed-book cannot cite sentences, so supporting_facts is None and only the
    answer metrics (EM / F1) are meaningful.
    """

    def __init__(self, llm: LLM) -> None:
        super().__init__(llm)

    def answer(self, question: Question) -> Prediction:
        response = self.llm.generate(
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Question: {question.question}"},
            ],
            response_format=ClosedBookOutput,
        )
        return Prediction(answer=response.answer.strip().rstrip("."))
