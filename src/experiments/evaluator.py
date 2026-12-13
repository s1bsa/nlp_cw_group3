from ..hotpotqa import HotpotQADataset, Prediction, Question, SupportingFact
from .hotpot_official import update_answer, update_sp
from .metrics import ANSWER_KEYS, METRIC_KEYS, SP_KEYS, EvaluationResult, QuestionResult, Scores


class HotpotQAEvaluator:
    def __init__(self, dataset: HotpotQADataset) -> None:
        self.dataset = dataset
        self.gold = {question.id: question for question in dataset}

    @staticmethod
    def _pairs(facts: list[SupportingFact]) -> list[tuple[str, int]]:
        return [(fact.title, fact.sentence_index) for fact in facts]

    def evaluate(
        self,
        predictions: dict[str, Prediction]
    ) -> EvaluationResult:
        if not predictions:
            raise ValueError("No predictions to evaluate")

        unknown = predictions.keys() - self.gold.keys()
        if unknown:
            raise ValueError(f"Predictions for IDs not in the dataset: {sorted(unknown)}")

        per_question = {
            question_id: self.question_result(prediction, self.gold[question_id])
            for question_id, prediction in predictions.items()
        }
        summary = self.summarise({question_id: entry.scores for question_id, entry in per_question.items()})

        return EvaluationResult(summary=summary, per_question=per_question)

    def question_result(self, prediction: Prediction, question: Question) -> QuestionResult:
        return QuestionResult(
            question=question.question,
            type=question.type,
            level=question.level,
            gold_answer=question.answer,
            predicted_answer=prediction.answer,
            predicted_supporting_facts=prediction.supporting_facts,
            scores=self.score_prediction(prediction, question),
        )

    def score_prediction(self, prediction: Prediction, question: Question) -> Scores:
        scores = {key: 0.0 for key in ANSWER_KEYS + SP_KEYS}

        em, prec, recall = update_answer(scores, prediction.answer, question.answer)

        if prediction.supporting_facts is None:
            return Scores.model_validate({key: scores[key] for key in ANSWER_KEYS})

        sp_em, sp_prec, sp_recall = update_sp(
            scores,
            self._pairs(prediction.supporting_facts),
            self._pairs(question.supporting_facts),
        )

        joint_prec = prec * sp_prec
        joint_recall = recall * sp_recall
        joint_f1 = 2 * joint_prec * joint_recall / (joint_prec + joint_recall) if joint_prec + joint_recall > 0 else 0.0

        scores["joint_em"] = float(em) * sp_em
        scores["joint_f1"] = joint_f1
        scores["joint_prec"] = joint_prec
        scores["joint_recall"] = joint_recall

        return Scores.model_validate(scores)

    @staticmethod
    def summarise(per_question: dict[str, Scores]) -> Scores:
        summary ={}
        for key in METRIC_KEYS:

            values = [getattr(scores, key) for scores in per_question.values()]
            present = [value for value in values if value is not None]

            if not present:
                summary[key] = None
            elif len(present) < len(values):
                raise ValueError(
                    f"'{key}' is scored for some questions but not others: "
                    "predict supporting facts for every question or for none"
                )
            else:
                summary[key] = sum(present) / len(present)

        return Scores.model_validate(summary)
