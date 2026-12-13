from typing import TypeVar

from pydantic import BaseModel
from mistralai.client import Mistral
from mistralai.client.utils import BackoffStrategy, RetryConfig

from .config import Settings

T = TypeVar("T", bound=BaseModel)

# Retry rate limits (429) and server errors (5xx) with exponential backoff:
# wait 1s, 2s, 4s, ... (capped at 60s per wait), give up after 5 minutes in total.
# If the API sends a Retry-After header, the SDK waits exactly that long instead.
RETRY_CONFIG = RetryConfig(
    strategy="backoff",
    backoff=BackoffStrategy(
        initial_interval=1_000,   # ms
        max_interval=60_000,      # ms
        exponent=2.0,
        max_elapsed_time=300_000, # ms
    ),
    retry_connection_errors=True,
)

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

    def ask(self, system: str, user: str, response_format: type[T]) -> T:
        """One system prompt + one user message: the shape of every call the agents make."""
        return self.generate(
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            response_format=response_format,
        )
    