from typing import TypeVar

from pydantic import BaseModel
from mistralai.client import Mistral
from mistralai.client.utils import BackoffStrategy, RetryConfig

from .config import Settings

T = TypeVar("T", bound=BaseModel)

class LLM:

    CONFIG = RetryConfig(
        strategy="backoff",
        backoff=BackoffStrategy(
            initial_interval=1_000,
            max_interval=60_000,
            exponent=2.0,
            max_elapsed_time=300_000,
        ),
        retry_connection_errors=True,
    )

    def __init__(self, settings: Settings) -> None:
        self.client = Mistral(
            api_key=settings.API_KEY.get_secret_value(),
            retry_config=self.CONFIG,
        )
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
    