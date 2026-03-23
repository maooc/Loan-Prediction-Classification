import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    cross_val_score,
    StratifiedKFold
)
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve
)
import warnings
warnings.filterwarnings('ignore')


@dataclass
class ModelResult:
    model_name: str
    best_params: Dict[str, Any]
    best_score: float
    cv_results: Dict[str, Any]
    test_metrics: Dict[str, float]
    confusion_matrix: np.ndarray
    classification_report: str
    trained_model: Any


class ModelTrainer:
    
    def __init__(
        self,
        random_state: int = 42,
        cv_folds: int = 5,
        primary_scoring: str = 'f1',
        n_jobs: int = -1,
        verbose: int = 1
    ):
        self.random_state = random_state
        self.cv_folds = cv_folds
        self.primary_scoring = primary_scoring
        self.n_jobs = n_jobs
        self.verbose = verbose
        
        self.models_: Dict[str, Any] = {}
        self.results_: Dict[str, ModelResult] = {}
        self.best_model_: Optional[Any] = None
        self.best_model_name_: Optional[str] = None
    
    def get_available_models(self) -> Dict[str, Any]:
        return {
            'logistic_regression': LogisticRegression(random_state=self.random_state),
            'decision_tree': DecisionTreeClassifier(random_state=self.random_state),
            'random_forest': RandomForestClassifier(random_state=self.random_state),
            'svc': SVC(random_state=self.random_state, probability=True),
            'knn': KNeighborsClassifier(),
            'naive_bayes': GaussianNB(),
            'lda': LinearDiscriminantAnalysis(),
            'gradient_boosting': GradientBoostingClassifier(random_state=self.random_state)
        }
    
    def get_default_param_grids(self) -> Dict[str, Dict[str, Any]]:
        return {
            'logistic_regression': {
                'model__C': [0.01, 0.1, 1.0, 10.0],
                'model__penalty': ['l2'],
                'model__solver': ['lbfgs', 'liblinear'],
                'model__max_iter': [1000]
            },
            'decision_tree': {
                'model__max_depth': [None, 5, 10, 15],
                'model__min_samples_split': [2, 5, 10],
                'model__min_samples_leaf': [1, 2, 4]
            },
            'random_forest': {
                'model__n_estimators': [50, 100, 200],
                'model__max_depth': [None, 10, 20],
                'model__min_samples_split': [2, 5],
                'model__min_samples_leaf': [1, 2]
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
            },
            'naive_bayes': {},
            'lda': {
                'model__solver': ['svd', 'lsqr', 'eigen']
            },
            'gradient_boosting': {
                'model__n_estimators': [50, 100, 200],
                'model__learning_rate': [0.01, 0.1, 0.2],
                'model__max_depth': [3, 5, 7]
            }
        }
    
    def build_model_pipeline(
        self,
        preprocessor: Any,
        model: Any
    ) -> SklearnPipeline:
        return SklearnPipeline(steps=[
            ('preprocessor', preprocessor),
            ('model', model)
        ])
    
    def train_single_model(
        self,
        preprocessor: Any,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        model_name: str,
        model: Any,
        param_grid: Dict[str, Any]
    ) -> Tuple[Any, Dict[str, Any]]:
        pipeline = self.build_model_pipeline(preprocessor, model)
        
        cv = StratifiedKFold(
            n_splits=self.cv_folds,
            shuffle=True,
            random_state=self.random_state
        )
        
        if param_grid:
            grid_search = GridSearchCV(
                estimator=pipeline,
                param_grid=param_grid,
                cv=cv,
                scoring=self.primary_scoring,
                n_jobs=self.n_jobs,
                verbose=self.verbose,
                refit=True
            )
            grid_search.fit(X_train, y_train)
            return grid_search.best_estimator_, {
                'best_params': grid_search.best_params_,
                'best_score': grid_search.best_score_,
                'cv_results': grid_search.cv_results_
            }
        else:
            cv_scores = cross_val_score(
                pipeline, X_train, y_train,
                cv=cv,
                scoring=self.primary_scoring,
                n_jobs=self.n_jobs
            )
            pipeline.fit(X_train, y_train)
            return pipeline, {
                'best_params': {},
                'best_score': cv_scores.mean(),
                'cv_results': {'mean_cv_score': cv_scores.mean(), 'std_cv_score': cv_scores.std()}
            }
    
    def evaluate_model(
        self,
        model: Any,
        X_test: pd.DataFrame,
        y_test: pd.Series
    ) -> Dict[str, Any]:
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1': f1_score(y_test, y_pred, zero_division=0)
        }
        
        if y_pred_proba is not None:
            metrics['roc_auc'] = roc_auc_score(y_test, y_pred_proba)
        
        cm = confusion_matrix(y_test, y_pred)
        report = classification_report(y_test, y_pred, zero_division=0)
        
        return {
            'metrics': metrics,
            'confusion_matrix': cm,
            'classification_report': report,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba
        }
    
    def train_all_models(
        self,
        preprocessor: Any,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        models: Dict[str, Any] = None,
        param_grids: Dict[str, Dict[str, Any]] = None
    ) -> Dict[str, ModelResult]:
        if models is None:
            models = self.get_available_models()
        if param_grids is None:
            param_grids = self.get_default_param_grids()
        
        self.models_ = models
        self.results_ = {}
        
        print(f"\n{'='*60}")
        print("Training Models with Cross-Validation and Hyperparameter Tuning")
        print(f"{'='*60}")
        
        for model_name, model in models.items():
            print(f"\nTraining {model_name}...")
            
            param_grid = param_grids.get(model_name, {})
            
            trained_model, train_results = self.train_single_model(
                preprocessor, X_train, y_train,
                model_name, model, param_grid
            )
            
            eval_results = self.evaluate_model(trained_model, X_test, y_test)
            
            result = ModelResult(
                model_name=model_name,
                best_params=train_results['best_params'],
                best_score=train_results['best_score'],
                cv_results=train_results['cv_results'],
                test_metrics=eval_results['metrics'],
                confusion_matrix=eval_results['confusion_matrix'],
                classification_report=eval_results['classification_report'],
                trained_model=trained_model
            )
            
            self.results_[model_name] = result
            
            print(f"  CV {self.primary_scoring.upper()} Score: {train_results['best_score']:.4f}")
            print(f"  Test Accuracy: {eval_results['metrics']['accuracy']:.4f}")
            print(f"  Test F1 Score: {eval_results['metrics']['f1']:.4f}")
        
        self._select_best_model()
        
        return self.results_
    
    def _select_best_model(self) -> None:
        if not self.results_:
            return
        
        best_score = -1
        for model_name, result in self.results_.items():
            if result.test_metrics.get('f1', 0) > best_score:
                best_score = result.test_metrics.get('f1', 0)
                self.best_model_ = result.trained_model
                self.best_model_name_ = model_name
        
        print(f"\n{'='*60}")
        print(f"Best Model: {self.best_model_name_} (Test F1: {best_score:.4f})")
        print(f"{'='*60}")
    
    def get_results_summary(self) -> pd.DataFrame:
        if not self.results_:
            return pd.DataFrame()
        
        summary_data = []
        for model_name, result in self.results_.items():
            summary_data.append({
                'Model': model_name,
                'CV_Score': result.best_score,
                'Test_Accuracy': result.test_metrics.get('accuracy', 0),
                'Test_Precision': result.test_metrics.get('precision', 0),
                'Test_Recall': result.test_metrics.get('recall', 0),
                'Test_F1': result.test_metrics.get('f1', 0),
                'Test_ROC_AUC': result.test_metrics.get('roc_auc', 0)
            })
        
        return pd.DataFrame(summary_data).sort_values('Test_F1', ascending=False)
    
    def print_detailed_results(self, model_name: str = None) -> None:
        if model_name is None:
            model_name = self.best_model_name_
        
        if model_name not in self.results_:
            print(f"Model '{model_name}' not found in results.")
            return
        
        result = self.results_[model_name]
        
        print(f"\n{'='*60}")
        print(f"Detailed Results for {model_name}")
        print(f"{'='*60}")
        
        print(f"\nBest Parameters:")
        for param, value in result.best_params.items():
            print(f"  {param}: {value}")
        
        print(f"\nCross-Validation {self.primary_scoring.upper()} Score: {result.best_score:.4f}")
        
        print(f"\nTest Set Metrics:")
        for metric, value in result.test_metrics.items():
            print(f"  {metric.upper()}: {value:.4f}")
        
        print(f"\nConfusion Matrix:")
        print(result.confusion_matrix)
        
        print(f"\nClassification Report:")
        print(result.classification_report)
    
    def predict(self, X: pd.DataFrame, model_name: str = None) -> np.ndarray:
        if model_name is None:
            model = self.best_model_
        else:
            model = self.results_[model_name].trained_model
        
        if model is None:
            raise ValueError("No trained model available.")
        
        return model.predict(X)
    
    def predict_proba(self, X: pd.DataFrame, model_name: str = None) -> np.ndarray:
        if model_name is None:
            model = self.best_model_
        else:
            model = self.results_[model_name].trained_model
        
        if model is None:
            raise ValueError("No trained model available.")
        
        if not hasattr(model, 'predict_proba'):
            raise ValueError(f"Model does not support predict_proba.")
        
        return model.predict_proba(X)
    
    def get_feature_importance(self, model_name: str = None) -> Optional[pd.DataFrame]:
        if model_name is None:
            model_name = self.best_model_name_
        
        if model_name not in self.results_:
            return None
        
        model = self.results_[model_name].trained_model
        
        try:
            if hasattr(model, 'named_steps'):
                final_model = model.named_steps['model']
                preprocessor = model.named_steps['preprocessor']
                
                if hasattr(final_model, 'feature_importances_'):
                    feature_names = preprocessor.get_feature_names_out()
                    importance = final_model.feature_importances_
                elif hasattr(final_model, 'coef_'):
                    feature_names = preprocessor.get_feature_names_out()
                    importance = np.abs(final_model.coef_[0])
                else:
                    return None
                
                return pd.DataFrame({
                    'feature': feature_names,
                    'importance': importance
                }).sort_values('importance', ascending=False)
        except Exception:
            return None
        
        return None


def create_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
    stratify: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    stratify_param = y if stratify else None
    
    return train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_param
    )
