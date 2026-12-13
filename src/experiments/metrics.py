from pydantic import BaseModel, ConfigDict

from ..hotpotqa import SupportingFact

ANSWER_KEYS = ("em", "f1", "prec", "recall")
SP_KEYS = ("sp_em", "sp_f1", "sp_prec", "sp_recall")
JOINT_KEYS = ("joint_em", "joint_f1", "joint_prec", "joint_recall")

METRIC_KEYS = ANSWER_KEYS + SP_KEYS + JOINT_KEYS

class Scores(BaseModel):
    model_config = ConfigDict(frozen=True)

    em: float
    f1: float
    prec: float
    recall: float

    sp_em: float | None = None
    sp_f1: float | None = None
    sp_prec: float | None = None
    sp_recall: float | None = None

    joint_em: float | None = None
    joint_f1: float | None = None
    joint_prec: float | None = None
    joint_recall: float | None = None


class QuestionResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    question: str
    type: str
    level: str
    gold_answer: str
    predicted_answer: str
    predicted_supporting_facts: list[SupportingFact] | None
    scores: Scores


class EvaluationResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    summary: Scores
    per_question: dict[str, QuestionResult]
