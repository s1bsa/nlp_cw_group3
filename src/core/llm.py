from typing import TypeVar

from pydantic import BaseModel
from mistralai.client import Mistral

from .config import Settings

T = TypeVar("T", bound=BaseModel)

class LLM:
    def __init__(self, settings: Settings) -> None:
        self.client = Mistral(settings.API_KEY.get_secret_value())
        self.model = settings.MODEL
        self.temperature = settings.TEMPERATURE
        self.max_tokens = settings.MAX_TOKENS

    def generate(self, messages: list[dict[str, str]], response_format: type[T]) -> T:
        response = self.client.chat.parse(
            model=self.model,
            messages=messages,
            response_format=response_format,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        parsed = response.choices[0].message.parsed
        if parsed is None:
            raise ValueError("LLM returned no structured output")
        return parsed
    