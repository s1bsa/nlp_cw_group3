import json
from datetime import datetime
from pathlib import Path

from ..agents import Agent
from .experiment import Experiment
from .metrics import EvaluationResult


class ResultsWriter:
    def __init__(self, experiment: Experiment, output: Path) -> None:
        self.experiment = experiment
        self.output = output

    def write(self, result: EvaluationResult, agent: Agent, failed: list[str] | None = None) -> Path:
        timestamp = datetime.now()
        agent_name = type(agent).__name__

        record = {
            "timestamp": timestamp.isoformat(timespec="seconds"),
            "experiment": self.experiment.experiment_name,
            "agent": agent_name,
            "parameters": self.experiment.parameters,
            "model": agent.llm.model,
            "temperature": agent.llm.temperature,
            "max_tokens": agent.llm.max_tokens,
            "num_predictions": len(result.per_question),
            "failed": failed or [],
            "metrics": result.summary.model_dump(),
            "per_question": {
                question_id: {
                    **entry.model_dump(),
                    "trace": agent.traces.get(question_id)
                }
                for question_id, entry in result.per_question.items()
            },
        }

        self.output.mkdir(parents=True, exist_ok=True)
        path = self.output / f"{timestamp:%Y%m%d-%H%M%S}_{self.experiment.experiment_name}_{agent.llm.model}.json"

        with path.open("x", encoding="utf-8") as file:
            json.dump(record, file, indent=2)

        return path
