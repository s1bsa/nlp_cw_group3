from src.core import Settings
from src.hotpotqa import HotpotQADataset

def main() -> None:
    settings = Settings()

    dataset = HotpotQADataset(settings.DATASET_PATH)
    question = dataset[0]

    print(question.id)
    print(question.question)
    print(question.answer)



if __name__ == "__main__":
    main()