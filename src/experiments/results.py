import json
from datetime import datetime
from pathlib import Path

from ..agents import Agent
from .experiment import Experiment
from ..hotpotqa import Prediction
from .metrics import EvaluationResult


class ResultsWriter:
    def __init__(self, experiment: Experiment, output: Path) -> None:
        self.experiment = experiment
        self.output = output
        self.timestamp = datetime.now()

    def write_predictions(self, predictions: dict[str, Prediction]) -> Path:
        record = {
            "answer": {qid: p.answer for qid, p in predictions.items()},
            "sp": {
                qid: [[f.title, f.sentence_index] for f in (p.supporting_facts or [])]
                for qid, p in predictions.items()
            },
        }

        self.output.mkdir(parents=True, exist_ok=True)
        path = self.output / f"{self.timestamp:%Y%m%d-%H%M%S}_{self.experiment.experiment_name}_predictions.json"

        with path.open("x", encoding="utf-8") as file:
            json.dump(record, file, indent=2)

        return path
        

    def write(self, result: EvaluationResult, agent: Agent, failed: list[str] | None = None) -> Path:
        agent_name = type(agent).__name__

        record = {
            "timestamp": self.timestamp.isoformat(timespec="seconds"),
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
        path = self.output / f"{self.timestamp:%Y%m%d-%H%M%S}_{self.experiment.experiment_name}_per_question.json"

        with path.open("x", encoding="utf-8") as file:
            json.dump(record, file, indent=2)

        return path
