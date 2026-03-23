import sys
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Any

from loan_prediction.config import Config
from loan_prediction.data_loader import DataLoader
from loan_prediction.feature_engineer import FeatureEngineer
from loan_prediction.preprocessor import Preprocessor
from loan_prediction.model_trainer import ModelTrainer, create_train_test_split


class LoanPredictionPipeline:
    
    def __init__(self, config: Config = None):
        self.config = config or Config()
        self.data_loader = None
        self.feature_engineer = None
        self.preprocessor = None
        self.model_trainer = None
        
        self.X_train_raw = None
        self.X_val_raw = None
        self.y_train = None
        self.y_val = None
        self.X_test_raw = None
        self.test_ids = None
        
        self._initialize_components()
    
    def _initialize_components(self):
        self.data_loader = DataLoader(
            train_path=self.config.get_train_path(),
            test_path=self.config.get_test_path(),
            target_column=self.config.TARGET_COLUMN,
            id_column=self.config.ID_COLUMN
        )
        
        self.feature_engineer = FeatureEngineer()
        
        self.preprocessor = Preprocessor(
            numerical_features=self.config.NUMERICAL_FEATURES,
            categorical_features=self.config.CATEGORICAL_FEATURES,
            onehot_features=self.config.ONEHOT_FEATURES,
            ordinal_features=self.config.ORDINAL_FEATURES,
            ordinal_categories=self.config.ORDINAL_CATEGORIES
        )
        
        self.model_trainer = ModelTrainer(
            random_state=self.config.RANDOM_STATE,
            cv_folds=self.config.CV_FOLDS,
            primary_scoring=self.config.PRIMARY_SCORING,
            verbose=1
        )
    
    def load_data(self) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
        print("\n" + "="*60)
        print("Step 1: Loading Data")
        print("="*60)
        
        X_train_raw, y_train_raw, X_test_raw, self.test_ids = self.data_loader.prepare_data()
        
        print(f"Training samples: {len(X_train_raw)}")
        print(f"Test samples: {len(X_test_raw)}")
        print(f"Target distribution:\n{y_train_raw.value_counts(normalize=True)}")
        
        self.X_train_raw, self.X_val_raw, self.y_train, self.y_val = create_train_test_split(
            X_train_raw,
            y_train_raw,
            test_size=self.config.TEST_SIZE,
            random_state=self.config.RANDOM_STATE,
            stratify=True
        )
        
        self.X_test_raw = X_test_raw
        
        print(f"\nTraining set size: {len(self.X_train_raw)}")
        print(f"Validation set size: {len(self.X_val_raw)}")
        
        return self.X_train_raw, self.y_train, self.X_val_raw, self.y_val
    
    def build_full_pipeline(self) -> Any:
        from sklearn.pipeline import Pipeline
        
        full_pipeline = Pipeline(steps=[
            ('feature_engineer', self.feature_engineer),
            ('preprocessor', self.preprocessor)
        ])
        
        return full_pipeline
    
    def train_models(self) -> None:
        print("\n" + "="*60)
        print("Step 2: Model Training with Cross-Validation & Hyperparameter Tuning")
        print("="*60)
        
        print("\nFeature Engineering Features:")
        feature_info = self.feature_engineer.get_derived_features_info()
        for name, desc in feature_info.items():
            print(f"  - {name}: {desc}")
        
        print("\nPreprocessing Strategy:")
        print(f"  Numerical features (Median imputation + StandardScaler): {self.config.NUMERICAL_FEATURES}")
        print(f"  OneHot features (Mode imputation + OneHotEncoder): {self.config.ONEHOT_FEATURES}")
        print(f"  Ordinal features (Mode imputation + OrdinalEncoder): {self.config.ORDINAL_FEATURES}")
        
        print("\nNote: Preprocessor is fitted ONLY on training data within each CV fold to prevent data leakage.")
        
        full_pipeline = self.build_full_pipeline()
        
        self.model_trainer.train_all_models(
            preprocessor=full_pipeline,
            X_train=self.X_train_raw,
            y_train=self.y_train,
            X_test=self.X_val_raw,
            y_test=self.y_val,
            models=None,
            param_grids=self.config.MODEL_PARAMS
        )
    
    def evaluate_models(self) -> pd.DataFrame:
        print("\n" + "="*60)
        print("Step 3: Model Evaluation")
        print("="*60)
        
        results_summary = self.model_trainer.get_results_summary()
        
        print("\nModel Comparison Summary:")
        print(results_summary.to_string(index=False))
        
        self.model_trainer.print_detailed_results()
        
        return results_summary
    
    def generate_predictions(self) -> pd.DataFrame:
        print("\n" + "="*60)
        print("Step 4: Generating Test Predictions")
        print("="*60)
        
        predictions = self.model_trainer.predict(self.X_test_raw)
        
        output_df = pd.DataFrame({
            'Loan_ID': self.test_ids,
            'Loan_Status': predictions
        })
        
        output_df['Loan_Status'] = output_df['Loan_Status'].map({1: 'Y', 0: 'N'})
        
        print(f"\nPrediction distribution:")
        print(output_df['Loan_Status'].value_counts())
        
        return output_df
    
    def save_predictions(self, predictions: pd.DataFrame, output_path: Path = None) -> None:
        if output_path is None:
            output_path = self.config.get_output_path()
        
        predictions.to_csv(output_path, index=False)
        print(f"\nPredictions saved to: {output_path}")
    
    def run(self, save_output: bool = True) -> dict:
        print("\n" + "#"*60)
        print("# Loan Prediction Pipeline - Refactored Version")
        print("#"*60)
        
        self.load_data()
        
        self.train_models()
        
        results_summary = self.evaluate_models()
        
        predictions = self.generate_predictions()
        
        if save_output:
            self.save_predictions(predictions)
        
        feature_importance = self.model_trainer.get_feature_importance()
        if feature_importance is not None:
            print("\n" + "="*60)
            print("Top 10 Important Features:")
            print("="*60)
            print(feature_importance.head(10).to_string(index=False))
        
        print("\n" + "#"*60)
        print("# Pipeline Completed Successfully!")
        print("#"*60)
        
        return {
            'results_summary': results_summary,
            'predictions': predictions,
            'feature_importance': feature_importance
        }


def main():
    config = Config()
    
    pipeline = LoanPredictionPipeline(config)
    
    results = pipeline.run(save_output=True)
    
    return results


if __name__ == "__main__":
    results = main()
