from pathlib import Path

import ujson as json

from ..hotpotqa import Prediction

class Cache:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def load(self):
        results = {}

        if not self.path.exists():
            return results

        with self.path.open("rb") as file:
            content = file.read()

        if content and not content.endswith(b"\n"):
            content = content[:content.rfind(b"\n") + 1]

            with self.path.open("wb") as file:
                file.write(content)

        for line in content.splitlines():
            try:
                data = json.loads(line)

                question_id = data["question_id"]
                prediction = Prediction.model_validate(data["prediction"])
                trace = data.get("trace")

                results[question_id] = {
                    "prediction": prediction,
                    "trace": trace
                }

            except (json.JSONDecodeError, KeyError, ValueError, TypeError):
                continue

        return results

    def add(self, question_id, prediction, trace):
        record = {
            "question_id": question_id,
            "prediction": prediction.model_dump(),
            "trace": trace
        }

        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record) + "\n")