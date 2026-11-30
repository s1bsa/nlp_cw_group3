from src.agents.zero_shot import ZeroShotAgent
from src.agents import SingleHopAgent
from src.agents.multi_hop import MultiHopAgent
from src.core import LLM, Settings
from src.experiments import Runner
from src.hotpotqa import HotpotQADataset

def main() -> None:
    settings = Settings()

    dataset = HotpotQADataset(settings.DATASET_PATH)

    llm = LLM(settings)
    zero_shot = ZeroShotAgent(llm)
    single_hop = SingleHopAgent(llm)
    multi_hop = MultiHopAgent(llm, use_bridge_entity=True, num_hops=2, paragraphs_per_hop=1)
    agent = single_hop  # you can swap agents

    runner = Runner(dataset, agent)
    predictions = runner.run(2)
    print(predictions)


if __name__ == "__main__":
    main()
