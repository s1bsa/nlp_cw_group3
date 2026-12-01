from .base import Agent
from .schemas import AnswerWithFactsOutput
from ..core import LLM
from ..hotpotqa import Context, Question, Prediction, SupportingFact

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

## answer
- Copy the shortest exact span from the paragraph that answers the question, keeping its wording, e.g. "3,677 seated", "from 1986 to 2013", "Phil Spector". Do not paraphrase, add explanation, or end with a full stop.
- Match the granularity asked: "which city" -> only the city, "what year" -> only the year.
- For "which of A or B" questions, answer with the entity's name exactly as written in the question.
- Answer "yes" or "no" ONLY if the question is a yes/no question (it starts with Is/Are/Was/Were/Do/Does/Did/Can/Could/Has/Have). Otherwise never answer yes/no.
- If the paragraphs do not contain the answer, answer from your own knowledge. Never answer "unknown", "not mentioned" or similar: a specific guess is always better.

## supporting_facts
List the sentences a reader needs to verify the answer, as (title, sentence_index) pairs:
- Bridge: the sentence linking the question to the intermediate entity AND the sentence giving the answer. These are normally in two different paragraphs.
- Comparison: for each of the two entities, the sentence stating the compared attribute.
- Usually 2-3 sentences in total. Do not include background sentences that are not needed.
- Titles must match a paragraph title exactly, and sentence_index must exist in that paragraph."""


class SingleHopAgent(Agent):
    """Read once: pass all of the question's context paragraphs to the LLM in a
    single call, which returns the answer and the supporting sentences.
    """

    def __init__(self, llm: LLM) -> None:
        super().__init__(llm)

    @staticmethod
    def format_paragraphs(paragraphs: list[Context]) -> str:
        blocks = []
        for ctx in paragraphs:
            lines = [f"Title: {ctx.title}"]
            lines += [f"[{i}] {sentence.strip()}" for i, sentence in enumerate(ctx.sentences)]
            blocks.append("\n".join(lines))
        return "\n\n".join(blocks)

    @staticmethod
    def filter_facts(facts: list[SupportingFact], paragraphs: list[Context]) -> list[SupportingFact]:
        """Drop hallucinated facts (unknown titles / out-of-range sentence indices) and duplicates."""
        sizes = {ctx.title: len(ctx.sentences) for ctx in paragraphs}
        seen: set[tuple[str, int]] = set()
        valid = []
        for fact in facts:
            key = (fact.title, fact.sentence_index)
            if fact.title in sizes and fact.sentence_index < sizes[fact.title] and key not in seen:
                seen.add(key)
                valid.append(fact)
        return valid

    def answer(self, question: Question) -> Prediction:
        paragraphs = question.context
        user_prompt = (
            f"Paragraphs:\n\n{self.format_paragraphs(paragraphs)}\n\n"
            f"Question: {question.question}"
        )
        response = self.llm.generate(
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            response_format=AnswerWithFactsOutput,
        )
        return Prediction(
            answer=response.answer.strip(),
            supporting_facts=self.filter_facts(response.supporting_facts, paragraphs),
        )
