from tqdm import tqdm

from ..agents import Agent
from ..hotpotqa import HotpotQADataset, Prediction

class Runner:

    def __init__(self, dataset: HotpotQADataset, agent: Agent) -> None:
        self.dataset = dataset
        self.agent = agent

    def run(self, max_questions: int | None = None) -> dict[str, Prediction]:
        predictions = {}
        for index, question in enumerate(tqdm(self.dataset)):
            if max_questions is not None and index >= max_questions:
                break
            predictions[question.id] = self.agent.answer(question)
        return predictions