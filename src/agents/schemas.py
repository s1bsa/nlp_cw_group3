from pydantic import BaseModel

from ..hotpotqa import SupportingFact

class AnswerOutput(BaseModel):
    answer: str

class AnswerWithFactsOutput(BaseModel):
    answer: str
    supporting_facts: list[SupportingFact]
