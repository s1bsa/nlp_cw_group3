from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
    )

    API_KEY: SecretStr
    MODEL: str

    TEMPERATURE: float = 0.0
    MAX_TOKENS: int = 256

    DATASET_PATH: Path = Path("./data/hotpot_dev_fullwiki_v1.json")
    RESULTS_PATH: Path = Path("./results")