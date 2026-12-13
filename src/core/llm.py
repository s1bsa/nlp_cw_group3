from typing import TypeVar

from pydantic import BaseModel
from mistralai.client import Mistral
from mistralai.client.utils import BackoffStrategy, RetryConfig

from .config import Settings

T = TypeVar("T", bound=BaseModel)

class LLM:

    def __init__(self, settings: Settings) -> None:
        self.client = Mistral(
            api_key=settings.API_KEY.get_secret_value(),
            retry_config=RetryConfig(
                strategy="backoff",
                backoff=BackoffStrategy(
                    initial_interval=settings.INITIAL_INTERVAL,
                    max_interval=settings.MAX_INTERVAL,
                    exponent=settings.BACKOFF_EXPONENT,
                    max_elapsed_time=settings.MAX_ELAPSED_TIME,
                ),
                retry_connection_errors=True,
            )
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

    def ask(self, system: str, user: str, response_format: type[T]) -> T:
        """One system prompt + one user message: the shape of every call the agents make."""
        return self.generate(
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            response_format=response_format,
        )
    