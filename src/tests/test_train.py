from types import SimpleNamespace
from unittest.mock import patch

from propensity.models.train import ModelTrainer


def make_trainer() -> ModelTrainer:
    return ModelTrainer(
        params={"f1_promotion_threshold": 0.6},
        model_name="purchase-propensity-rf",
        seed=42,
    )


def test_does_not_promote_model_below_f1_threshold() -> None:
    with patch("propensity.models.train.MlflowClient") as client_factory:
        make_trainer()._promote_if_eligible("run-id", 0.59)

    client_factory.assert_not_called()


def test_promotes_model_when_f1_threshold_is_met() -> None:
    with patch("propensity.models.train.MlflowClient") as client_factory:
        client = client_factory.return_value
        client.search_model_versions.return_value = [SimpleNamespace(version="3")]

        make_trainer()._promote_if_eligible("run-id", 0.6)

    client.search_model_versions.assert_called_once_with("run_id='run-id'")
    client.set_registered_model_alias.assert_called_once_with(
        name="purchase-propensity-rf", alias="champion", version="3"
    )


def test_does_not_set_alias_when_no_model_version_is_found() -> None:
    with patch("propensity.models.train.MlflowClient") as client_factory:
        client = client_factory.return_value
        client.search_model_versions.return_value = []

        make_trainer()._promote_if_eligible("run-id", 0.6)

    client.set_registered_model_alias.assert_not_called()
