from mistralai.client import Mistral

from .config import Settings

class LLM:
    def __init__(self, settings: Settings) -> None:
        self.client = Mistral(settings.API_KEY.get_secret_value())
        self.model = settings.MODEL
        self.temperature = settings.TEMPERATURE
        self.max_tokens = settings.MAX_TOKENS

    def generate(self, messages: list[dict[str, str]]) -> str:
        response = self.client.chat.complete(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return response.choices[0].message.content
    