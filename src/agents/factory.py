from enum import StrEnum
from functools import cache
from pathlib import Path
from typing import Any

from ..core import LLM, Settings
from ..retrieval import BM25Index
from .base import Agent
from .bm25_multi_hop import BM25MultiHopAgent
from .bm25_single_hop import BM25SingleHopAgent
from .multi_hop import MultiHopAgent
from .single_hop import SingleHopAgent
from .zero_shot import ZeroShotAgent

class AgentName(StrEnum):
    ZERO_SHOT = "zero_shot"

    SINGLE_HOP = "single_hop"
    MULTI_HOP = "multi_hop"

    BM25_SINGLE_HOP = "bm25_single_hop"
    BM25_MULTI_HOP = "bm25_multi_hop"


AGENTS: dict[AgentName, type[Agent]] = {
    AgentName.ZERO_SHOT: ZeroShotAgent,
    AgentName.SINGLE_HOP: SingleHopAgent,
    AgentName.MULTI_HOP: MultiHopAgent,
    AgentName.BM25_SINGLE_HOP: BM25SingleHopAgent,
    AgentName.BM25_MULTI_HOP: BM25MultiHopAgent,
}

NEEDS_INDEX = frozenset({AgentName.BM25_SINGLE_HOP, AgentName.BM25_MULTI_HOP})


@cache
def load_index(path: Path) -> BM25Index:
    return BM25Index(path)


def build_agent(name: AgentName, parameters: dict[str, Any], settings: Settings) -> Agent:
    llm = LLM(settings=settings)
    if name in NEEDS_INDEX:
        parameters = {**parameters, "index": load_index(settings.BM25_INDEX_PATH)}
    return AGENTS[name](llm, **parameters)
