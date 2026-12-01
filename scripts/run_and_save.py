from src.agents.zero_shot import ZeroShotAgent
from src.agents import SingleHopAgent
from src.agents.multi_hop import MultiHopAgent
from src.core import LLM, Settings
from src.hotpotqa import HotpotQADataset, Prediction
import json
import time

NUM_QUESTIONS = 100
SLEEP_SECONDS = 1.0  # pause between questions to stay under the API rate limit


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
    file_name = "predictions_single_hop.json"
    zero_shot = ZeroShotAgent(llm)
    single_hop = SingleHopAgent(llm)
    multi_hop = MultiHopAgent(llm, use_bridge_entity=True, num_hops=2, paragraphs_per_hop=1)
    agent = single_hop  # you can swap agents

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
        time.sleep(SLEEP_SECONDS)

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
