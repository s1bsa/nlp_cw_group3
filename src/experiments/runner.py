from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import islice

from tqdm import tqdm

from ..agents import Agent
from .cache import Cache
from ..hotpotqa import HotpotQADataset, Prediction

class Runner:

    def __init__(self, dataset: HotpotQADataset, agent: Agent, cache: Cache, num_workers: int = 1) -> None:
        self.dataset = dataset
        self.agent = agent
        self.cache = cache
        self.num_workers = num_workers
        self.failed = []

    def run(self, max_questions: int | None = None) -> dict[str, Prediction]:
        questions = list(islice(self.dataset, max_questions))
        predictions: dict[str, Prediction] = {}

        cached = self.cache.load()
        for question in questions:
            if question.id in cached:
                predictions[question.id] = cached[question.id]["prediction"]
                if cached[question.id]["trace"] is not None:
                    self.agent.traces[question.id] = cached[question.id]["trace"]

        todo = [question for question in questions if question.id not in predictions]
    
        executor = ThreadPoolExecutor(max_workers=self.num_workers)
        futures = {executor.submit(self.agent.answer, question): question for question in todo}
        try:
            for future in tqdm(as_completed(futures), total=len(questions), initial=len(predictions), desc="Running predictions"):
                question = futures[future]
                try:
                    prediction = future.result()
                    predictions[question.id] = prediction
                    self.cache.add(question.id, prediction, self.agent.traces.get(question.id))
                except Exception as error:
                    tqdm.write(f"Failed on {question.id}: {type(error).__name__}: {error}")
                    self.failed.append(question.id)
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

        predicts_facts = any(p.supporting_facts is not None for p in predictions.values())
        for question_id in self.failed:
            predictions[question_id] = Prediction(answer="", supporting_facts=[] if predicts_facts else None)

        return {question.id: predictions[question.id] for question in questions}
