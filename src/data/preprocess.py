from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


class DataPreprocessor:
    """Executa limpeza, codificação e divisão estratificada dos dados."""

    def __init__(self, target_col: str, test_size: float, random_seed: int) -> None:
        self.target_col = target_col
        self.test_size = test_size
        self.random_seed = random_seed

    def load_data(self, path: Path) -> pd.DataFrame:
        """Carrega o dataset bruto em CSV."""
        return pd.read_csv(path)

    def clean_and_encode(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove duplicatas e aplica One-Hot Encoding nas variáveis categóricas."""
        cleaned = df.dropna().drop_duplicates().copy()
        cleaned[self.target_col] = cleaned[self.target_col].astype(int)
        categorical_cols = cleaned.select_dtypes(include=["object", "bool"]).columns
        categorical_cols = [c for c in categorical_cols if c != self.target_col]
        return pd.get_dummies(cleaned, columns=categorical_cols, drop_first=True)

    def split_and_save(
        self, df: pd.DataFrame, train_path: Path, test_path: Path
    ) -> None:
        """Divide em treino/teste de forma estratificada e persiste em CSV."""
        train_df, test_df = train_test_split(
            df,
            test_size=self.test_size,
            random_state=self.random_seed,
            stratify=df[self.target_col],
        )
        train_path.parent.mkdir(parents=True, exist_ok=True)
        train_df.to_csv(train_path, index=False)
        test_df.to_csv(test_path, index=False)
