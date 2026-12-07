from pydantic import BaseModel

from ..hotpotqa import SupportingFact

class AnswerOutput(BaseModel):
    answer: str

# `reasoning` comes first in each schema so the model reasons before it commits to an answer

class ParagraphSelection(BaseModel):
    reasoning: str
    paragraph_ids: list[int]

class BridgeEntityOutput(BaseModel):
    reasoning: str
    bridge_entity: str

class AnswerWithFactsOutput(BaseModel):
    reasoning: str
    answer: str
    supporting_facts: list[SupportingFact]