import pandas as pd
from pathlib import Path
from typing import Tuple, Optional
from dataclasses import dataclass


@dataclass
class DataLoader:
    train_path: Path
    test_path: Path
    target_column: str
    id_column: str
    
    def load_train_data(self) -> pd.DataFrame:
        df = pd.read_csv(self.train_path)
        return df
    
    def load_test_data(self) -> pd.DataFrame:
        df = pd.read_csv(self.test_path)
        return df
    
    def load_all_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        train_df = self.load_train_data()
        test_df = self.load_test_data()
        return train_df, test_df
    
    def split_features_target(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        X = df.drop(columns=[self.target_column, self.id_column])
        y = df[self.target_column].map({'Y': 1, 'N': 0})
        return X, y
    
    def get_test_ids(self, test_df: pd.DataFrame) -> pd.Series:
        return test_df[self.id_column]
    
    def prepare_data(self) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
        train_df, test_df = self.load_all_data()
        
        X_train, y_train = self.split_features_target(train_df)
        
        X_test = test_df.drop(columns=[self.id_column])
        test_ids = self.get_test_ids(test_df)
        
        return X_train, y_train, X_test, test_ids
    
    @staticmethod
    def get_data_info(df: pd.DataFrame) -> dict:
        info = {
            'shape': df.shape,
            'columns': df.columns.tolist(),
            'dtypes': df.dtypes.to_dict(),
            'missing_values': df.isnull().sum().to_dict(),
            'missing_percentage': (df.isnull().sum() / len(df) * 100).to_dict()
        }
        return info
    
    @staticmethod
    def print_data_summary(df: pd.DataFrame, name: str = "Dataset") -> None:
        print(f"\n{'='*50}")
        print(f"{name} Summary")
        print(f"{'='*50}")
        print(f"Shape: {df.shape}")
        print(f"\nMissing Values:")
        missing = df.isnull().sum()
        missing_pct = (missing / len(df) * 100).round(2)
        for col in df.columns:
            if missing[col] > 0:
                print(f"  {col}: {missing[col]} ({missing_pct[col]}%)")
        print(f"\nData Types:")
        print(df.dtypes)
