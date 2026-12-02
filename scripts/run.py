import argparse

from src.agents import ZeroShotAgent
from src.core import LLM, Settings
from src.experiments import HotpotQAEvaluator, ResultsWriter, Runner
from src.hotpotqa import HotpotQADataset

def main(num_predictions: int | None = None) -> None:
    settings = Settings()

    dataset = HotpotQADataset(settings.DATASET_PATH)

    num_predictions = num_predictions if num_predictions is not None else len(dataset)

    llm = LLM(settings)
    zero_shot = ZeroShotAgent(llm)

    runner = Runner(dataset, zero_shot)
    predictions = runner.run(num_predictions)

    evaluator = HotpotQAEvaluator(dataset)
    results = evaluator.evaluate(predictions)

    writer = ResultsWriter(settings.RESULTS_PATH)
    path = writer.write(results, zero_shot, settings, num_predictions)
    print(f"Saved results to {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, help="Number of questions to run")
    args = parser.parse_args()
    main(num_predictions=args.n)