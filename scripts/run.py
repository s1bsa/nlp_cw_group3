from src.agents import ZeroShotAgent
from src.core import LLM, Settings
from src.experiments import Runner
from src.hotpotqa import HotpotQADataset

def main() -> None:
    settings = Settings()

    dataset = HotpotQADataset(settings.DATASET_PATH)

    llm = LLM(settings)
    zero_shot = ZeroShotAgent(llm)

    runner = Runner(dataset, zero_shot)
    predictions = runner.run(2)
    print(predictions)


if __name__ == "__main__":
    main()