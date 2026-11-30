from .base import Agent
from .schemas import AnswerWithFactsOutput
from ..core import LLM
from ..hotpotqa import Context, Question, Prediction, SupportingFact

SYSTEM_PROMPT = """You answer questions using ONLY the provided Wikipedia paragraphs.

Each paragraph has a title and numbered sentences like "[0] ...".

Rules:
- The answer must be as short as possible: an entity, name, date, number or short phrase, usually copied verbatim from the paragraphs. Do not write a full sentence.
- If the question is a yes/no question, answer exactly "yes" or "no".
- supporting_facts must list every sentence needed to justify the answer, as (title, sentence_index) pairs. The title must match a paragraph title exactly and sentence_index must be one of that paragraph's sentence numbers.
- If the paragraphs do not contain the answer, give your best guess anyway."""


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
