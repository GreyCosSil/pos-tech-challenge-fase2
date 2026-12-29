from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


class ModelTrainer:
    """Treina o classificador, registra métricas no MLflow e gerencia o Model
    Registry.
    """

    def __init__(self, params: dict[str, Any], model_name: str, seed: int) -> None:
        self.params = params
        self.model_name = model_name
        self.seed = seed

    def _split_features_target(
        self, df: pd.DataFrame, target_col: str
    ) -> tuple[pd.DataFrame, pd.Series]:
        return df.drop(columns=[target_col]), df[target_col]

    def _build_model(self) -> RandomForestClassifier:
        return RandomForestClassifier(
            n_estimators=self.params["n_estimators"],
            max_depth=self.params["max_depth"],
            min_samples_split=self.params["min_samples_split"],
            random_state=self.seed,
            class_weight="balanced",
        )

    def _evaluate(
        self, model: RandomForestClassifier, x_test: pd.DataFrame, y_test: pd.Series
    ) -> dict[str, float]:
        preds = model.predict(x_test)
        probs = model.predict_proba(x_test)[:, 1]
        return {
            "accuracy": float(accuracy_score(y_test, preds)),
            "precision": float(precision_score(y_test, preds)),
            "recall": float(recall_score(y_test, preds)),
            "f1_score": float(f1_score(y_test, preds)),
            "roc_auc": float(roc_auc_score(y_test, probs)),
        }

    def run(self, train_path: Path, test_path: Path, target_col: str) -> None:
        """Executa o treino completo com tracking e registro condicional no MLflow."""
        x_train, y_train = self._split_features_target(
            pd.read_csv(train_path), target_col
        )
        x_test, y_test = self._split_features_target(pd.read_csv(test_path), target_col)

        with mlflow.start_run() as run:
            model = self._build_model()
            model.fit(x_train, y_train)
            metrics = self._evaluate(model, x_test, y_test)

            mlflow.log_params(self.params)
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(
                sk_model=model,
                artifact_path="model",
                registered_model_name=self.model_name,
            )
            self._promote_if_eligible(run.info.run_id, metrics["f1_score"])

    def _promote_if_eligible(self, run_id: str, f1: float) -> None:
        """Atribui o alias 'champion' no Model Registry se atingir o threshold."""
        if f1 < self.params["f1_promotion_threshold"]:
            return
        client = MlflowClient()
        versions = client.search_model_versions(f"run_id='{run_id}'")
        if versions:
            client.set_registered_model_alias(
                name=self.model_name, alias="champion", version=versions[0].version
            )
