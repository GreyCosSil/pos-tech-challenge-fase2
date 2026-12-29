import sys
from pathlib import Path

import mlflow

from propensity.config import Settings, load_params
from propensity.data.preprocess import DataPreprocessor
from propensity.models.train import ModelTrainer


def run_preprocess() -> None:
    """Executa o estágio de pré-processamento."""
    cfg = load_params()
    prep = DataPreprocessor(
        target_col=cfg["base"]["target_col"],
        test_size=cfg["preprocess"]["test_size"],
        random_seed=cfg["base"]["random_seed"],
    )
    raw_df = prep.load_data(Path(cfg["preprocess"]["raw_data_path"]))
    processed_df = prep.clean_and_encode(raw_df)
    prep.split_and_save(
        processed_df,
        Path(cfg["preprocess"]["train_output_path"]),
        Path(cfg["preprocess"]["test_output_path"]),
    )


def run_train() -> None:
    """Executa o estágio de treinamento e registro no MLflow."""
    settings = Settings()
    cfg = load_params()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)

    trainer = ModelTrainer(
        params=cfg["train"],
        model_name=settings.mlflow_model_name,
        seed=cfg["base"]["random_seed"],
    )
    trainer.run(
        Path(cfg["preprocess"]["train_output_path"]),
        Path(cfg["preprocess"]["test_output_path"]),
        cfg["base"]["target_col"],
    )


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    if stage == "preprocess":
        run_preprocess()
    elif stage == "train":
        run_train()
    else:
        run_preprocess()
        run_train()
