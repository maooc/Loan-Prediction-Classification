import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional, Any, TYPE_CHECKING
from sklearn.base import BaseEstimator, TransformerMixin

if TYPE_CHECKING:
    from .feature_engineer import FeatureEngineer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn import set_config

set_config(transform_output="pandas")


class Preprocessor:
    
    def __init__(
        self,
        numerical_features: List[str],
        categorical_features: List[str],
        onehot_features: List[str],
        ordinal_features: List[str],
        ordinal_categories: Dict[str, List[str]],
        derived_numerical_features: List[str] = None,
        derived_categorical_features: List[str] = None
    ):
        self.numerical_features = numerical_features
        self.categorical_features = categorical_features
        self.onehot_features = onehot_features
        self.ordinal_features = ordinal_features
        self.ordinal_categories = ordinal_categories
        self.derived_numerical_features = derived_numerical_features or [
            'TotalIncome',
            'IncomeToLoanRatio',
            'MonthlyPaymentEstimate',
            'IncomePerLoan',
            'HasCoapplicant',
            'LoanAmountPerTerm'
        ]
        self.derived_categorical_features = derived_categorical_features or [
            'IncomeCategory',
            'LoanCategory'
        ]
        
        self.column_transformer_: Optional[ColumnTransformer] = None
        self.feature_names_out_: Optional[List[str]] = None
    
    def _build_numerical_pipeline(self) -> Pipeline:
        return Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
    
    def _build_onehot_pipeline(self) -> Pipeline:
        return Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OneHotEncoder(
                sparse_output=False,
                handle_unknown='ignore',
                drop='first'
            ))
        ])
    
    def _build_ordinal_pipeline(self, feature: str) -> Pipeline:
        categories = self.ordinal_categories.get(feature, [])
        return Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OrdinalEncoder(
                categories=[categories] if categories else 'auto',
                handle_unknown='use_encoded_value',
                unknown_value=-1
            ))
        ])
    
    def build_preprocessor(self, X: pd.DataFrame) -> ColumnTransformer:
        all_numerical = self.numerical_features + self.derived_numerical_features
        existing_numerical = [col for col in all_numerical if col in X.columns]
        
        all_onehot = [f for f in self.onehot_features if f in X.columns] + self.derived_categorical_features
        existing_onehot = [col for col in all_onehot if col in X.columns]
        
        existing_ordinal = [f for f in self.ordinal_features if f in X.columns]
        
        transformers = []
        
        if existing_numerical:
            transformers.append(
                ('num', self._build_numerical_pipeline(), existing_numerical)
            )
        
        if existing_onehot:
            transformers.append(
                ('cat_onehot', self._build_onehot_pipeline(), existing_onehot)
            )
        
        for feature in existing_ordinal:
            transformers.append(
                (f'cat_ordinal_{feature}', 
                 self._build_ordinal_pipeline(feature), 
                 [feature])
            )
        
        self.column_transformer_ = ColumnTransformer(
            transformers=transformers,
            remainder='drop',
            verbose_feature_names_out=False
        )
        
        return self.column_transformer_
    
    def fit(self, X: pd.DataFrame, y=None) -> 'Preprocessor':
        self.build_preprocessor(X)
        self.column_transformer_.fit(X)
        self.feature_names_out_ = list(self.column_transformer_.get_feature_names_out())
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.column_transformer_ is None:
            raise ValueError("Preprocessor has not been fitted. Call fit() first.")
        return self.column_transformer_.transform(X)
    
    def fit_transform(self, X: pd.DataFrame, y=None) -> pd.DataFrame:
        self.fit(X, y)
        return self.transform(X)
    
    def get_feature_names_out(self) -> List[str]:
        return self.feature_names_out_
    
    def get_preprocessor(self) -> ColumnTransformer:
        return self.column_transformer_
    
    def get_preprocessing_summary(self) -> Dict[str, Any]:
        if self.column_transformer_ is None:
            return {"status": "Not fitted"}
        
        summary = {
            "transformers": [],
            "total_features_out": len(self.feature_names_out_) if self.feature_names_out_ else 0
        }
        
        for name, transformer, columns in self.column_transformer_.transformers_:
            if name != 'remainder':
                summary["transformers"].append({
                    "name": name,
                    "type": type(transformer).__name__,
                    "columns": columns
                })
        
        return summary


class DataPreparer:
    
    def __init__(self, preprocessor: Preprocessor, feature_engineer: 'FeatureEngineer' = None):
        self.preprocessor = preprocessor
        self.feature_engineer = feature_engineer
        self.is_fitted_ = False
    
    def fit(self, X: pd.DataFrame, y=None) -> 'DataPreparer':
        X_processed = X.copy()
        
        if self.feature_engineer is not None:
            self.feature_engineer.fit(X_processed)
            X_processed = self.feature_engineer.transform(X_processed)
        
        self.preprocessor.fit(X_processed)
        self.is_fitted_ = True
        
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.is_fitted_:
            raise ValueError("DataPreparer has not been fitted. Call fit() first.")
        
        X_processed = X.copy()
        
        if self.feature_engineer is not None:
            X_processed = self.feature_engineer.transform(X_processed)
        
        return self.preprocessor.transform(X_processed)
    
    def fit_transform(self, X: pd.DataFrame, y=None) -> pd.DataFrame:
        self.fit(X, y)
        return self.transform(X)
    
    def get_feature_names_out(self) -> List[str]:
        return self.preprocessor.get_feature_names_out()
