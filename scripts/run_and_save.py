from src.agents.zero_shot import ZeroShotAgent
from src.agents import SingleHopAgent, BM25SingleHopAgent, BM25MultiHopAgent
from src.retrieval import BM25Index
from pathlib import Path
from src.agents.multi_hop import MultiHopAgent
from src.core import LLM, Settings
from src.hotpotqa import HotpotQADataset, Prediction
import json

NUM_QUESTIONS = 100
BM25_INDEX_PATH = Path("data/bm25_index.pkl")  


def save_predictions(predictions: dict[str, Prediction], file_name: str) -> None:
    output = {
        "answer": {qid: p.answer for qid, p in predictions.items()},
        "sp": {
            qid: [[f.title, f.sentence_index] for f in (p.supporting_facts or [])]
            for qid, p in predictions.items()
        },
    }
    with open(file_name, "w", encoding="utf-8") as f:
        json.dump(output, f)


def main() -> None:
    settings = Settings()

    dataset = HotpotQADataset(settings.DATASET_PATH)

    llm = LLM(settings)
    # Agents are built only when chosen, so the BM25 index (slow, large) only loads when needed
    agents = {
        "zero_shot": lambda: ZeroShotAgent(llm),
        "single_hop": lambda: SingleHopAgent(llm),
        "bm25_single_hop": lambda: BM25SingleHopAgent(llm, BM25Index.load(BM25_INDEX_PATH), k=10),
        "multi_hop": lambda: MultiHopAgent(llm, use_bridge_entity=True, num_hops=2, paragraphs_per_hop=1),
        "bm25_multi_hop": lambda: BM25MultiHopAgent(llm, BM25Index.load(BM25_INDEX_PATH), k=10, use_bridge_entity=True, num_hops=2, paragraphs_per_hop=1,),
    }
    agent_name = "bm25_multi_hop"  # you can swap agents
    agent = agents[agent_name]()
    file_name = f"predictions_{agent_name}.json"


    predictions: dict[str, Prediction] = {}
    failed: list[str] = []
    for index, question in enumerate(dataset):
        if index >= NUM_QUESTIONS:
            break
        try:
            predictions[question.id] = agent.answer(question)
        except Exception as error:
            # Record an empty prediction so one failure doesn't stop the run (it scores 0)
            print(f"Failed on {question.id}: {error}")
            predictions[question.id] = Prediction(answer="", supporting_facts=[])
            failed.append(question.id)

        # Save after every question so progress survives a crash or Ctrl+C
        save_predictions(predictions, file_name)
        print(f"{index + 1}/{NUM_QUESTIONS} done ({len(failed)} failed)")

    if failed:
        print(f"\n{len(failed)} questions failed and were scored as empty answers: {failed}")

    # Gold file for the same questions only
    with open(settings.DATASET_PATH, encoding="utf-8") as f:
        gold = json.load(f)
    subset = [q for q in gold if q["_id"] in predictions]
    with open("gold_subset.json", "w", encoding="utf-8") as f:
        json.dump(subset, f)


if __name__ == "__main__":
    main()
