from .base import Agent
from .formatting import format_paragraphs
from .prompts import ANSWER_RULES, SUPPORTING_FACTS_COMMON, SUPPORTING_FACTS_HEADER
from ..hotpotqa import Context, Question, Prediction

SYSTEM_PROMPT = """You answer multi-hop questions from the HotpotQA benchmark using Wikipedia paragraphs.

## The input
You get a question and up to 10 paragraphs, each with a title and numbered sentences like "[0] ...".
The paragraphs were retrieved automatically: most are distractors, and the ones you need may be missing.

## How the questions work
- Bridge questions need two steps: first identify an intermediate entity (e.g. "the director of film X"), then find a fact about that entity in another paragraph (e.g. "where was that director born").
- Comparison questions compare two entities on the same attribute (e.g. "Which was founded first, A or B?" or "Are A and B both American?").

## Steps (write them in `reasoning`, at most 3 short sentences)
1. Name the entity or entities the question is really about, and the paragraph for each.
2. Follow the chain to the sentence that states the answer.
3. Check the answer is the type the question asks for (person, date, number, place, yes/no, one of the two named entities).

""" + ANSWER_RULES + """

""" + SUPPORTING_FACTS_HEADER + """
- Bridge: the sentence linking the question to the intermediate entity AND the sentence giving the answer. These are normally in two different paragraphs.
""" + SUPPORTING_FACTS_COMMON


def user_prompt(question: Question, paragraphs: list[Context]) -> str:
    """The single-hop user message (also used by MultiHopAgent's fallback)."""
    return f"Paragraphs:\n\n{format_paragraphs(paragraphs)}\n\nQuestion: {question.question}"


class SingleHopAgent(Agent):
    """Read once: pass all of the question's paragraphs to the LLM in a single call,
    which returns the answer and the supporting sentences.

    The paragraphs are the dataset's own (question.context); subclasses override
    `paragraphs` to retrieve them another way (e.g. BM25SingleHopAgent).
    """

    def paragraphs(self, question: Question) -> list[Context]:
        return question.context

    def answer(self, question: Question) -> Prediction:
        paragraphs = self.paragraphs(question)
        return self.answer_from(paragraphs, SYSTEM_PROMPT, user_prompt(question, paragraphs))
