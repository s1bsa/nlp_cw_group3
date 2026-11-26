from src.core import LLM, Settings
from src.hotpotqa import HotpotQADataset

def main() -> None:
    settings = Settings()

    dataset = HotpotQADataset(settings.DATASET_PATH)
    question = dataset[0]

    print(f"Question: {question.question}")
    print(f"Answer: {question.answer}")

    llm = LLM(settings)
    response = llm.generate(messages=[
        {
            "role": "system",
            "content": "Answer the question concisely",
        },
        {
            "role": "user",
            "content": question.question
        }
    ])

    print(f"LLM's answer: {response}")



if __name__ == "__main__":
    main()