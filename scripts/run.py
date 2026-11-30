from src.agents.zero_shot import ZeroShotAgent
from src.agents import SingleHopAgent
from src.core import LLM, Settings
from src.experiments import Runner
from src.hotpotqa import HotpotQADataset

def main() -> None:
    settings = Settings()

    dataset = HotpotQADataset(settings.DATASET_PATH)

    llm = LLM(settings)
    zero_shot = ZeroShotAgent(llm)
    single_hop = SingleHopAgent(llm)
    agent = single_hop  # you can swap agents

    runner = Runner(dataset, agent)
    predictions = runner.run(2)
    print(predictions)


if __name__ == "__main__":
    main()
