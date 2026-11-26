from pathlib import Path
from collections.abc import Iterator

import ujson

from .models import Question

class HotpotQADataset:
    def __init__(self, path: Path) -> None:
        self.path = path

        with path.open(encoding="utf-8") as file:
            data = ujson.load(file)

        self.dataset : list[Question] = [
            Question.model_validate(item)
            for item in data
        ]

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> Question:
        return self.dataset[index]

    def __iter__(self) -> Iterator[Question]:
        return iter(self.dataset)