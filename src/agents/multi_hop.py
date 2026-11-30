from typing import Any

from .base import Agent
from .schemas import AnswerWithFactsOutput, BridgeEntityOutput, ParagraphSelection
from .single_hop import SYSTEM_PROMPT as ANSWER_PROMPT, SingleHopAgent
from ..core import LLM
from ..hotpotqa import Context, Question, Prediction

SELECT_PROMPT = """You choose which Wikipedia paragraphs to read next in order to answer a multi-hop question.

Candidate paragraphs are listed as "(id) Title: first sentence".
Return the ids of the {k} most useful paragraph(s) to read next, most useful first.
Only use ids from the candidate list."""

BRIDGE_PROMPT = """You are answering a multi-hop question one step at a time.

Read the paragraphs retrieved so far and name the bridge entity: the entity mentioned in them that must be looked up next to answer the question. For a comparison question, name the other entity being compared that has not been covered yet.
Return only the entity name."""


class MultiHopAgent(Agent):
    """Hop-by-hop retrieval where the LLM picks paragraphs from the question's context.

    For each hop:
      - (hops after the first, if use_bridge_entity) the LLM names a bridge entity
        from the paragraphs retrieved so far;
      - the LLM selects the next paragraph(s) from those not yet retrieved, given the
        question, the paragraphs retrieved so far and, if enabled, the bridge entity.
    Finally the LLM answers from the retrieved paragraphs only.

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
        # Per-question record of each hop (bridge entities, selected titles) for error analysis
        self.traces: dict[str, dict[str, Any]] = {}

    def extract_bridge_entity(self, question: Question, retrieved: list[Context]) -> str | None:
        response = self.llm.generate(
            messages=[
                {"role": "system", "content": BRIDGE_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Paragraphs retrieved so far:\n\n{SingleHopAgent.format_paragraphs(retrieved)}\n\n"
                        f"Question: {question.question}"
                    ),
                },
            ],
            response_format=BridgeEntityOutput,
        )
        entity = response.bridge_entity.strip()
        return entity or None

    def select(
        self,
        question: Question,
        candidate_ids: list[int],
        retrieved: list[Context],
        bridge_entity: str | None,
    ) -> list[int]:
        listing = "\n".join(
            f"({i}) {question.context[i].title}: "
            f"{question.context[i].sentences[0].strip() if question.context[i].sentences else ''}"
            for i in candidate_ids
        )
        parts = [f"Question: {question.question}"]
        if retrieved:
            parts.append(f"Paragraphs read so far:\n\n{SingleHopAgent.format_paragraphs(retrieved)}")
        if bridge_entity:
            parts.append(f"Bridge entity to look up next: {bridge_entity}")
        parts.append(f"Candidate paragraphs:\n{listing}")

        response = self.llm.generate(
            messages=[
                {"role": "system", "content": SELECT_PROMPT.format(k=self.paragraphs_per_hop)},
                {"role": "user", "content": "\n\n".join(parts)},
            ],
            response_format=ParagraphSelection,
        )
        # Keep only valid, unseen ids, in the order given, capped at paragraphs_per_hop
        valid = []
        for i in response.paragraph_ids:
            if i in candidate_ids and i not in valid:
                valid.append(i)
        return valid[: self.paragraphs_per_hop]

    def answer(self, question: Question) -> Prediction:
        candidate_ids = list(range(len(question.context)))
        retrieved: list[Context] = []
        hops: list[dict[str, Any]] = []

        for hop in range(self.num_hops):
            if not candidate_ids:
                break
            bridge_entity = None
            if self.use_bridge_entity and hop > 0 and retrieved:
                bridge_entity = self.extract_bridge_entity(question, retrieved)

            selected = self.select(question, candidate_ids, retrieved, bridge_entity)
            for i in selected:
                candidate_ids.remove(i)
                retrieved.append(question.context[i])
            hops.append({
                "bridge_entity": bridge_entity,
                "selected": [question.context[i].title for i in selected],
            })

        # If selection failed entirely, fall back to reading the whole context
        paragraphs = retrieved or question.context
        self.traces[question.id] = {"hops": hops, "used_fallback": not retrieved}

        response = self.llm.generate(
            messages=[
                {"role": "system", "content": ANSWER_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Paragraphs:\n\n{SingleHopAgent.format_paragraphs(paragraphs)}\n\n"
                        f"Question: {question.question}"
                    ),
                },
            ],
            response_format=AnswerWithFactsOutput,
        )
        return Prediction(
            answer=response.answer.strip(),
            supporting_facts=SingleHopAgent.filter_facts(response.supporting_facts, paragraphs),
        )
