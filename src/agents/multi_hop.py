from typing import Any

from .base import Agent
from .schemas import AnswerWithFactsOutput, BridgeEntityOutput, ParagraphSelection
from .single_hop import SYSTEM_PROMPT as SINGLE_HOP_ANSWER_PROMPT, SingleHopAgent
from ..core import LLM
from ..hotpotqa import Context, Question, Prediction

# Shared description of HotpotQA, so all three steps reason about the task the same way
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

## answer
- Copy the shortest exact span from the paragraph that answers the question, keeping its wording, e.g. "3,677 seated", "from 1986 to 2013", "Phil Spector". Do not paraphrase, add explanation, or end with a full stop.
- Match the granularity asked: "which city" -> only the city, "what year" -> only the year.
- For "which of A or B" questions, answer with the entity's name exactly as written in the question.
- Answer "yes" or "no" ONLY if the question is a yes/no question (it starts with Is/Are/Was/Were/Do/Does/Did/Can/Could/Has/Have). Otherwise never answer yes/no.
- If the paragraphs do not contain the answer, answer from your own knowledge. Never answer "unknown", "not mentioned" or similar: a specific guess is always better.

## supporting_facts
List the sentences a reader needs to verify the answer, as (title, sentence_index) pairs:
- Each hop contributes a fact, so normally cite at least one sentence from EACH selected paragraph. Skip a paragraph only if it turned out to be about the wrong entity.
- Bridge: the sentence in the first paragraph that names the bridge entity, AND the sentence in the bridge entity's paragraph that gives the answer.
- Comparison: for each of the two entities, the sentence stating the compared attribute.
- Usually 2-3 sentences in total. Do not include background sentences that are not needed.
- Titles must match a paragraph title exactly, and sentence_index must exist in that paragraph."""


class MultiHopAgent(Agent):
    """Hop-by-hop retrieval where the LLM picks paragraphs from the question's context.

    For each hop:
      - (hops after the first, if use_bridge_entity) the LLM names a bridge entity
        from the paragraphs retrieved so far;
      - the LLM selects the next paragraph(s) from those not yet retrieved, given the
        question, the hop number, the paragraphs retrieved so far and, if enabled,
        the bridge entity.
    Finally the LLM answers from the retrieved paragraphs, given the retrieval chain.

    The only difference between use_bridge_entity=True and False is the explicit
    bridge entity passed to the selection step, so the two settings form a clean ablation.
    """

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
        # Per-question record of each hop (bridge entities, selections, reasoning) for error analysis
        self.traces: dict[str, dict[str, Any]] = {}

    def extract_bridge_entity(
        self, question: Question, retrieved: list[Context]
    ) -> tuple[str | None, str]:
        """Returns (bridge entity or None if nothing more is needed, the model's reasoning)."""
        response = self.llm.generate(
            messages=[
                {"role": "system", "content": BRIDGE_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Question: {question.question}\n\n"
                        f"Paragraphs read so far:\n\n{SingleHopAgent.format_paragraphs(retrieved)}"
                    ),
                },
            ],
            response_format=BridgeEntityOutput,
        )
        entity = response.bridge_entity.strip()
        return entity or None, response.reasoning

    def candidates_for_hop(
        self,
        question: Question,
        hop: int,
        retrieved: list[Context],
        bridge_entity: str | None,
    ) -> tuple[list[Context], list[str]]:
        """Paragraphs the LLM may choose from at this hop, and the search queries used.

        Here: the question's own context paragraphs not read yet (no search, so no queries).
        Subclasses override this to retrieve candidates another way (e.g. BM25MultiHopAgent).
        """
        read = {ctx.title for ctx in retrieved}
        return [ctx for ctx in question.context if ctx.title not in read], []

    def fallback_paragraphs(self, question: Question) -> list[Context]:
        """Paragraphs to answer from if no hop selected anything."""
        return question.context

    def select(
        self,
        question: Question,
        hop: int,
        candidates: list[Context],
        retrieved: list[Context],
        bridge_entity: str | None,
    ) -> tuple[list[Context], str]:
        """Returns (selected candidate paragraphs, the model's reasoning)."""
        # Show candidates in full (they are short): the first sentence alone often
        # cannot tell apart entities with similar names
        listing = "\n\n".join(
            f"({i}) " + SingleHopAgent.format_paragraphs([ctx]).removeprefix("Title: ")
            for i, ctx in enumerate(candidates)
        )
        parts = [
            f"Question: {question.question}",
            f"Hop: {hop + 1} of {self.num_hops}",
        ]
        if retrieved:
            parts.append(f"Paragraphs already read:\n\n{SingleHopAgent.format_paragraphs(retrieved)}")
        if bridge_entity:
            parts.append(f"Bridge entity to look up next: {bridge_entity}")
        parts.append(f"Candidate paragraphs:\n\n{listing}")

        response = self.llm.generate(
            messages=[
                {"role": "system", "content": SELECT_PROMPT.format(k=self.paragraphs_per_hop)},
                {"role": "user", "content": "\n\n".join(parts)},
            ],
            response_format=ParagraphSelection,
        )
        # Keep only valid, unrepeated ids, in the order given, capped at paragraphs_per_hop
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
            system_prompt = ANSWER_PROMPT
            user_prompt = (
                f"Question: {question.question}\n\n"
                f"Retrieval chain:\n{self.format_chain(hops)}\n\n"
                f"Paragraphs:\n\n{SingleHopAgent.format_paragraphs(retrieved)}"
            )
            paragraphs = retrieved
        else:
            # Selection failed entirely: fall back to single-hop over the fallback paragraphs,
            # with the single-hop prompt, which is written for ~10 unfiltered paragraphs
            paragraphs = self.fallback_paragraphs(question)
            system_prompt = SINGLE_HOP_ANSWER_PROMPT
            user_prompt = (
                f"Paragraphs:\n\n{SingleHopAgent.format_paragraphs(paragraphs)}\n\n"
                f"Question: {question.question}"
            )

        response = self.llm.generate(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_format=AnswerWithFactsOutput,
        )
        return Prediction(
            answer=response.answer.strip(),
            supporting_facts=SingleHopAgent.filter_facts(response.supporting_facts, paragraphs),
        )
