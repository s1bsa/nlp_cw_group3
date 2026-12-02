from src.agents import ZeroShotAgent
from src.core import LLM, Settings
from src.experiments import HotpotQAEvaluator, Runner
from src.hotpotqa import HotpotQADataset

def main() -> None:
    settings = Settings()

    dataset = HotpotQADataset(settings.DATASET_PATH)

    llm = LLM(settings)
    zero_shot = ZeroShotAgent(llm)

    runner = Runner(dataset, zero_shot)
    predictions = runner.run(2)
    print(predictions)

    evaluator = HotpotQAEvaluator(dataset)
    results = evaluator.evaluate(predictions)
    print(results)


if __name__ == "__main__":
    main()