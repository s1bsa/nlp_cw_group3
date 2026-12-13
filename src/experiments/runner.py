from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import islice

from tqdm import tqdm

from ..agents import Agent
from ..hotpotqa import HotpotQADataset, Prediction

class Runner:

    def __init__(self, dataset: HotpotQADataset, agent: Agent, num_workers: int = 1) -> None:
        self.dataset = dataset
        self.agent = agent
        self.num_workers = num_workers
        self.failed = []

    def run(self, max_questions: int | None = None) -> dict[str, Prediction]:
        questions = list(islice(self.dataset, max_questions))
        predictions: dict[str, Prediction] = {}
        self.failed = []

        executor = ThreadPoolExecutor(max_workers=self.num_workers)
        futures = {executor.submit(self.agent.answer, question): question for question in questions}
        try:
            for future in tqdm(as_completed(futures), total=len(futures), desc="Running predictions"):
                question = futures[future]
                try:
                    predictions[question.id] = future.result()
                except Exception as error:
                    tqdm.write(f"Failed on {question.id}: {type(error).__name__}: {error}")
                    self.failed.append(question.id)
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

        predicts_facts = any(p.supporting_facts is not None for p in predictions.values())
        for question_id in self.failed:
            predictions[question_id] = Prediction(answer="", supporting_facts=[] if predicts_facts else None)

        return {question.id: predictions[question.id] for question in questions}
