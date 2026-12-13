from typing import Any
from pydantic import BaseModel, ConfigDict

from ..agents.factory import AgentName

class Experiment(BaseModel):
    model_config = ConfigDict(frozen=True)

    experiment_name: str
    agent: AgentName

    parameters: dict[str, Any] = {}