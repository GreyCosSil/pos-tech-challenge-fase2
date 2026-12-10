from pathlib import Path
from typing import Any

import yaml
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configurações de ambiente carregadas do arquivo .env."""

    mlflow_tracking_uri: str = "sqlite:///mlflow.db"
    mlflow_experiment_name: str = "ecommerce-purchase-propensity"
    mlflow_model_name: str = "purchase-propensity-rf"
    random_seed: int = 42

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


def load_params(config_path: Path = Path("configs/params.yaml")) -> dict[str, Any]:
    """Lê os parâmetros do pipeline a partir de um arquivo YAML."""
    with config_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)
