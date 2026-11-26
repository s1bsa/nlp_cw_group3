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

    DATASET_PATH: Path = Path("./data/hotpot_dev_fullwiki_v1.json")