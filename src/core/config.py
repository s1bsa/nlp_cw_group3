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
    MAX_TOKENS: int = 1024

    INITIAL_INTERVAL: int = 1_000
    MAX_INTERVAL: int = 60_000
    BACKOFF_EXPONENT: float = 1.5
    MAX_ELAPSED_TIME: int = 300_000

    DATASET_PATH: Path = Path("./data/hotpot_dev_fullwiki_v1.json")
    BM25_INDEX_PATH: Path = Path("./data/bm25_index")
    RESULTS_PATH: Path = Path("./results")