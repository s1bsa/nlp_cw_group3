import argparse

from src.agents import ZeroShotAgent, SingleHopAgent, MultiHopAgent
from src.core import LLM, Settings
from src.experiments import HotpotQAEvaluator, ResultsWriter, Runner
from src.hotpotqa import HotpotQADataset

def main(num_predictions: int | None = None, num_workers: int = 1) -> None:
    settings = Settings()
    dataset = HotpotQADataset(settings.DATASET_PATH)

    num_predictions = num_predictions if num_predictions is not None else len(dataset)

    llm = LLM(settings)
    zero_shot = ZeroShotAgent(llm)
    single_hop = SingleHopAgent(llm)
    multi_hop = MultiHopAgent(llm, use_bridge_entity=True, num_hops=2, paragraphs_per_hop=1)
    agent = multi_hop  # you can swap agents

    runner = Runner(dataset, agent, num_workers=num_workers)
    predictions = runner.run(num_predictions)
    if runner.failed:
        print(f"{len(runner.failed)} questions failed and were scored as empty answers: {runner.failed}")

    evaluator = HotpotQAEvaluator(dataset)
    result = evaluator.evaluate(predictions)

    writer = ResultsWriter(settings.RESULTS_PATH)
    path = writer.write(result, agent, failed=runner.failed)
    print(f"Saved results to {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, help="Number of questions to run")
    parser.add_argument("--workers", type=int, default=1, help="Questions answered in parallel")
    args = parser.parse_args()
    main(num_predictions=args.n, num_workers=args.workers)
