from typing import Annotated, Any, Literal
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

class SupportingFact(BaseModel):
    title: str
    sentence_index: int = Field(ge=0)

    @model_validator(mode="before")
    @classmethod
    def _from_pair(cls, data: Any) -> Any:
        if isinstance(data, (list, tuple)):
            title, sentence_index = data
            return {"title": title, "sentence_index": sentence_index}
        return data

class Context(BaseModel):
    title: str
    sentences: list[str]

    @model_validator(mode="before")
    @classmethod
    def _from_pair(cls, data: Any) -> Any:
        if isinstance(data, (list, tuple)):
            title, sentences = data
            return {"title": title, "sentences": sentences}
        return data

class Question(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    id: Annotated[str, StringConstraints(pattern="^[0-9a-fA-F]{24}$")] = Field(alias="_id")
    answer: str
    question: str
    supporting_facts: list[SupportingFact]
    context: list[Context]
    type: Literal["comparison", "bridge"]
    level: Literal["easy", "medium", "hard"]

class Prediction(BaseModel):
    answer: str
    supporting_facts: list[SupportingFact] | None = None
