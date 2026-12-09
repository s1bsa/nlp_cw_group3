from typing import Any

from .base import Agent
from .formatting import format_candidates, format_paragraphs
from .prompts import ANSWER_RULES, SUPPORTING_FACTS_COMMON, SUPPORTING_FACTS_HEADER
from .schemas import BridgeEntityOutput, ParagraphSelection
from .single_hop import SYSTEM_PROMPT as SINGLE_HOP_ANSWER_PROMPT, user_prompt as single_hop_user_prompt
from ..core import LLM
from ..hotpotqa import Context, Question, Prediction

# Task description shared by all three prompts
TASK_DESCRIPTION = """## How the questions work
Every question needs facts from two Wikipedia paragraphs:
- Bridge questions describe an entity indirectly (e.g. "the director of Film X", "the band that released Album Y"). The first paragraph is about an entity named in the question and names the hidden one: the bridge entity. The second paragraph is the Wikipedia article about the bridge entity and holds the answer.
- Comparison questions compare two entities named in the question on the same attribute (e.g. "Which was founded first, A or B?", "Are A and B both American?"). One paragraph is needed for each entity."""

SELECT_PROMPT = """You choose which Wikipedia paragraphs to read next, one hop at a time, to answer a question from the HotpotQA benchmark.

""" + TASK_DESCRIPTION + """

## The input
- The question and the current hop number.
- The paragraphs already read in earlier hops, if any.
- Possibly a bridge entity: the entity whose paragraph should be read next.
- Candidate paragraphs, each shown as "(id) Title" followed by its numbered sentences. Most candidates are distractors: they share words with the question but are about the wrong entity.

## How to choose
- Hop 1: choose the paragraph whose title is an entity named in the question. For a bridge question, that is the entity the chain starts from. For a comparison question, either of the two entities.
- Later hop with a bridge entity: choose the paragraph whose title IS that entity, allowing small differences such as a middle name or a suffix like "(film)". A paragraph that only mentions the entity in passing is a worse choice.
- Later hop without a bridge entity: work out from the paragraphs already read which entity must be looked up next (the hidden entity of a bridge question, or the second entity of a comparison), then choose its paragraph.
- Judge by the title first, then check the sentences confirm it is the right entity (e.g. the right person among people with similar names).
- Never choose a paragraph about an entity that has already been read.

## Output
- reasoning: at most 2 short sentences: which entity you are looking for, and which candidate is about it.
- paragraph_ids: the ids of the {k} best paragraph(s), best first. Use only ids from the candidate list."""

BRIDGE_PROMPT = """You answer a question from the HotpotQA benchmark one hop at a time. You have read some Wikipedia paragraphs. Name the entity whose Wikipedia article must be read next.

""" + TASK_DESCRIPTION + """

## Rules
- Bridge question: the next entity is the hidden entity that the question describes indirectly, as named in the paragraphs read so far.
- Comparison question: the next entity is whichever of the two named entities is not covered by the paragraphs read so far.
- The next entity is an intermediate step, NOT the final answer. For "Where was the director of Film X born?" it is the director's name, not a place.
- Write it as the title of its Wikipedia article: the full proper name as written in the paragraphs (e.g. "Steven Spielberg", not "Spielberg", "he" or "the director").
- It must not be an entity whose paragraph has already been read.
- If the paragraphs read so far already contain everything needed to answer, return an empty bridge_entity.

## Output
- reasoning: at most 2 short sentences: the question type, and what is still missing.
- bridge_entity: the entity name only."""

ANSWER_PROMPT = """You answer questions from the HotpotQA benchmark using Wikipedia paragraphs that were selected one hop at a time.

""" + TASK_DESCRIPTION + """

## The input
- The question.
- The retrieval chain: for each hop, the paragraph(s) selected and, if any, the bridge entity that led to them.
- The selected paragraphs, each with a title and numbered sentences like "[0] ...". They were chosen on purpose and normally hold the answer, but a selection can be wrong: if a paragraph is about the wrong entity, ignore it.

## Steps (write them in `reasoning`, at most 3 short sentences)
1. Follow the chain: which sentence in which paragraph leads to the next entity.
2. Find the sentence that states the answer.
3. Check the answer is the type the question asks for (person, date, number, place, yes/no, one of the two named entities).

""" + ANSWER_RULES + """

""" + SUPPORTING_FACTS_HEADER + """
- Each hop contributes a fact, so normally cite at least one sentence from EACH selected paragraph. Skip a paragraph only if it turned out to be about the wrong entity.
- Bridge: the sentence in the first paragraph that names the bridge entity, AND the sentence in the bridge entity's paragraph that gives the answer.
""" + SUPPORTING_FACTS_COMMON


# Picks paragraphs from question.context hop by hop, then answers from them.
# With use_bridge_entity, later hops first name a bridge entity to look up; that is the
# only difference between the two settings, so they form a clean ablation.
class MultiHopAgent(Agent):
    def __init__(
        self,
        llm: LLM,
        use_bridge_entity: bool = True,
        num_hops: int = 2,
        paragraphs_per_hop: int = 1,
    ) -> None:
        super().__init__(llm)
        self.use_bridge_entity = use_bridge_entity
        self.num_hops = num_hops
        self.paragraphs_per_hop = paragraphs_per_hop

    # Returns (bridge entity, or None if nothing more is needed; reasoning)
    def extract_bridge_entity(
        self, question: Question, retrieved: list[Context]
    ) -> tuple[str | None, str]:
        response = self.llm.ask(
            BRIDGE_PROMPT,
            f"Question: {question.question}\n\nParagraphs read so far:\n\n{format_paragraphs(retrieved)}",
            BridgeEntityOutput,
        )
        entity = response.bridge_entity.strip()
        return entity or None, response.reasoning

    # Returns (candidates for this hop, search queries used). Here: unread context
    # paragraphs, no queries. Subclasses override this to retrieve differently.
    def candidates_for_hop(
        self,
        question: Question,
        hop: int,
        retrieved: list[Context],
        bridge_entity: str | None,
    ) -> tuple[list[Context], list[str]]:
        read = {ctx.title for ctx in retrieved}
        return [ctx for ctx in question.context if ctx.title not in read], []

    # Used if no hop selected anything
    def fallback_paragraphs(self, question: Question) -> list[Context]:
        return question.context

    # Returns (selected paragraphs, reasoning)
    def select(
        self,
        question: Question,
        hop: int,
        candidates: list[Context],
        retrieved: list[Context],
        bridge_entity: str | None,
    ) -> tuple[list[Context], str]:
        parts = [
            f"Question: {question.question}",
            f"Hop: {hop + 1} of {self.num_hops}",
        ]
        if retrieved:
            parts.append(f"Paragraphs already read:\n\n{format_paragraphs(retrieved)}")
        if bridge_entity:
            parts.append(f"Bridge entity to look up next: {bridge_entity}")
        # Full paragraphs: the first sentence alone can't tell similar names apart
        parts.append(f"Candidate paragraphs:\n\n{format_candidates(candidates)}")

        response = self.llm.ask(
            SELECT_PROMPT.format(k=self.paragraphs_per_hop),
            "\n\n".join(parts),
            ParagraphSelection,
        )
        # Keep valid, unique ids in order, up to paragraphs_per_hop
        valid: list[int] = []
        for i in response.paragraph_ids:
            if 0 <= i < len(candidates) and i not in valid:
                valid.append(i)
        return [candidates[i] for i in valid[: self.paragraphs_per_hop]], response.reasoning

    @staticmethod
    def format_chain(hops: list[dict[str, Any]]) -> str:
        lines = []
        for number, hop in enumerate(hops, start=1):
            via = f" (looking up bridge entity: {hop['bridge_entity']})" if hop["bridge_entity"] else ""
            titles = ", ".join(hop["selected"]) or "nothing selected"
            lines.append(f"Hop {number}{via}: {titles}")
        return "\n".join(lines)

    def answer(self, question: Question) -> Prediction:
        retrieved: list[Context] = []
        hops: list[dict[str, Any]] = []

        for hop in range(self.num_hops):
            bridge_entity, bridge_reasoning = None, None
            if self.use_bridge_entity and hop > 0 and retrieved:
                bridge_entity, bridge_reasoning = self.extract_bridge_entity(question, retrieved)

            candidates, queries = self.candidates_for_hop(question, hop, retrieved, bridge_entity)
            if not candidates:
                break
            selected, select_reasoning = self.select(question, hop, candidates, retrieved, bridge_entity)
            retrieved.extend(selected)
            hops.append({
                "bridge_entity": bridge_entity,
                "bridge_reasoning": bridge_reasoning,
                "queries": queries,
                "candidates": [ctx.title for ctx in candidates],
                "selected": [ctx.title for ctx in selected],
                "select_reasoning": select_reasoning,
            })

        self.traces[question.id] = {"hops": hops, "used_fallback": not retrieved}

        if retrieved:
            return self.answer_from(
                retrieved,
                ANSWER_PROMPT,
                f"Question: {question.question}\n\n"
                f"Retrieval chain:\n{self.format_chain(hops)}\n\n"
                f"Paragraphs:\n\n{format_paragraphs(retrieved)}",
            )
        # Nothing selected: fall back to single-hop
        paragraphs = self.fallback_paragraphs(question)
        return self.answer_from(
            paragraphs, SINGLE_HOP_ANSWER_PROMPT, single_hop_user_prompt(question, paragraphs)
        )
