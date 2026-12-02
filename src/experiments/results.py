import json
from datetime import datetime
from pathlib import Path

from ..agents import Agent
from ..core import Settings


class ResultsWriter:
    def __init__(self, output: Path) -> None:
        self.output = output

    def write(self, metrics: dict[str, float], agent: Agent, settings: Settings, num_predictions: int) -> Path:
        timestamp = datetime.now()
        agent_name = type(agent).__name__

        record = {
            "timestamp": timestamp.isoformat(timespec="seconds"),
            "agent": agent_name,
            "model": settings.MODEL,
            "temperature": settings.TEMPERATURE,
            "max_tokens": settings.MAX_TOKENS,
            "num_predictions": num_predictions,
            "metrics": metrics,
        }

        self.output.mkdir(parents=True, exist_ok=True)
        path = self.output / f"{timestamp:%Y%m%d-%H%M%S}_{agent_name}_{settings.MODEL}.json"

        with path.open("x", encoding="utf-8") as file:
            json.dump(record, file, indent=2)

        return path
