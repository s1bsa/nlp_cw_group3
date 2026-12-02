from ..hotpotqa import HotpotQADataset, Prediction, SupportingFact
from .hotpot_official import update_answer, update_sp

METRIC_KEYS = (
    "em", "f1", "prec", "recall",
    "sp_em", "sp_f1", "sp_prec", "sp_recall",
    "joint_em", "joint_f1", "joint_prec", "joint_recall",
)


class HotpotQAEvaluator:
    def __init__(self, dataset: HotpotQADataset) -> None:
        self.dataset = dataset
        self.gold = {question.id: question for question in dataset}

    @staticmethod
    def _pairs(facts: list[SupportingFact]) -> list[tuple[str, int]]:
        return [(fact.title, fact.sentence_index) for fact in facts]

    def evaluate(self, predictions: dict[str, Prediction]) -> dict[str, float]:
        if not predictions:
            raise ValueError("No predictions to evaluate")

        unknown = predictions.keys() - self.gold.keys()
        if unknown:
            raise ValueError(f"Predictions for IDs not in the dataset: {sorted(unknown)}")

        metrics = dict.fromkeys(METRIC_KEYS, 0.0)

        for question_id, prediction in predictions.items():
            question = self.gold[question_id]

            em, prec, recall = update_answer(metrics, prediction.answer, question.answer)

            if prediction.supporting_facts is None:
                continue

            sp_em, sp_prec, sp_recall = update_sp(
                metrics,
                self._pairs(prediction.supporting_facts),
                self._pairs(question.supporting_facts),
            )

            joint_prec = prec * sp_prec
            joint_recall = recall * sp_recall
            if joint_prec + joint_recall > 0:
                joint_f1 = 2 * joint_prec * joint_recall / (joint_prec + joint_recall)
            else:
                joint_f1 = 0.0

            metrics["joint_em"] += em * sp_em
            metrics["joint_f1"] += joint_f1
            metrics["joint_prec"] += joint_prec
            metrics["joint_recall"] += joint_recall

        total = len(self.dataset)
        return {key: value / total for key, value in metrics.items()}
