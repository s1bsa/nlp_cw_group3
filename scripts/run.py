from pathlib import Path

from src.hotpotqa import HotpotQADataset

def main() -> None:
    path = Path("./data/hotpot_dev_fullwiki_v1.json")
    dataset = HotpotQADataset(path)

    question = dataset[0]

    print(question.id)
    print(question.question)
    print(question.answer)

if __name__ == "__main__":
    main()