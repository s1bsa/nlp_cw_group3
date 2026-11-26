from src.agents import ZeroShotAgent
from src.core import LLM, Settings
from src.hotpotqa import HotpotQADataset

def main() -> None:
    settings = Settings()

    dataset = HotpotQADataset(settings.DATASET_PATH)
    question = dataset[0]

    print(f"Question: {question.question}")
    print(f"Answer: {question.answer}")

    llm = LLM(settings)
    zero_shot = ZeroShotAgent(llm)

    agent_answer = zero_shot.answer(question)
    print(f"Agent's answer: {agent_answer}")


if __name__ == "__main__":
    main()