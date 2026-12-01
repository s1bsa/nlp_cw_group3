from pydantic import BaseModel

from ..hotpotqa import SupportingFact

class AnswerOutput(BaseModel):
    answer: str

class AnswerWithFactsOutput(BaseModel):
    answer: str
    supporting_facts: list[SupportingFact]

class ParagraphSelection(BaseModel):
    paragraph_ids: list[int]

class BridgeEntityOutput(BaseModel):
    bridge_entity: str

class AnswerWithFactsOutput(BaseModel):
    reasoning: str
    answer: str
    supporting_facts: list[SupportingFact]