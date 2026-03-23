from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Any, Optional
import os


@dataclass
class Config:
    BASE_DIR: Path = field(default_factory=lambda: Path(__file__).parent.parent)
    DATA_DIR: Path = field(init=False)
    TRAIN_FILE: str = 'train.csv'
    TEST_FILE: str = 'test.csv'
    OUTPUT_FILE: str = 'output.csv'
    
    RANDOM_STATE: int = 42
    TEST_SIZE: float = 0.2
    
    TARGET_COLUMN: str = 'Loan_Status'
    ID_COLUMN: str = 'Loan_ID'
    
    NUMERICAL_FEATURES: List[str] = field(default_factory=lambda: [
        'ApplicantIncome',
        'CoapplicantIncome', 
        'LoanAmount',
        'Loan_Amount_Term',
        'Credit_History'
    ])
    
    CATEGORICAL_FEATURES: List[str] = field(default_factory=lambda: [
        'Gender',
        'Married',
        'Dependents',
        'Education',
        'Self_Employed',
        'Property_Area'
    ])
    
    ONEHOT_FEATURES: List[str] = field(default_factory=lambda: [
        'Gender',
        'Married',
        'Education',
        'Self_Employed',
        'Property_Area'
    ])
    
    ORDINAL_FEATURES: List[str] = field(default_factory=lambda: [
        'Dependents'
    ])
    
    ORDINAL_CATEGORIES: Dict[str, List[str]] = field(default_factory=lambda: {
        'Dependents': ['0', '1', '2', '3+']
    })
    
    CV_FOLDS: int = 5
    SCORING_METRICS: List[str] = field(default_factory=lambda: ['accuracy', 'precision', 'recall', 'f1'])
    PRIMARY_SCORING: str = 'f1'
    
    MODEL_PARAMS: Dict[str, Dict[str, Any]] = field(default_factory=lambda: {
        'logistic_regression': {
            'model__C': [0.01, 0.1, 1.0, 10.0],
            'model__penalty': ['l2'],
            'model__solver': ['lbfgs', 'liblinear'],
            'model__max_iter': [1000]
        },
        'random_forest': {
            'model__n_estimators': [50, 100, 200],
            'model__max_depth': [None, 10, 20],
            'model__min_samples_split': [2, 5],
            'model__min_samples_leaf': [1, 2]
        },
        'decision_tree': {
            'model__max_depth': [None, 5, 10, 15],
            'model__min_samples_split': [2, 5, 10],
            'model__min_samples_leaf': [1, 2, 4]
        },
        'svc': {
            'model__C': [0.1, 1.0, 10.0],
            'model__kernel': ['rbf', 'linear'],
            'model__gamma': ['scale', 'auto']
        },
        'knn': {
            'model__n_neighbors': [3, 5, 7, 9],
            'model__weights': ['uniform', 'distance'],
            'model__metric': ['euclidean', 'manhattan']
        }
    })
    
    def __post_init__(self):
        self.DATA_DIR = self.BASE_DIR / 'Dataset'
    
    def get_train_path(self) -> Path:
        return self.DATA_DIR / self.TRAIN_FILE
    
    def get_test_path(self) -> Path:
        return self.DATA_DIR / self.TEST_FILE
    
    def get_output_path(self) -> Path:
        return self.DATA_DIR / self.OUTPUT_FILE
