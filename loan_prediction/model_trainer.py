"""
模型训练模块 - 构建完整的Pipeline和超参数调优
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple, Optional
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC

from .feature_engineering import FeatureEngineer, OutlierClipper, get_preprocessor_config


class ModelTrainer:
    """
    模型训练器类
    构建完整的机器学习Pipeline，包含特征工程和分类模型
    """
    
    def __init__(self, random_state: int = 42):
        """
        初始化模型训练器
        
        Parameters
        ----------
        random_state : int
            随机种子
        """
        self.random_state = random_state
        self.pipeline: Optional[Pipeline] = None
        self.grid_search: Optional[GridSearchCV] = None
        self.best_model: Optional[Any] = None
        self.config = get_preprocessor_config()
        
    def build_preprocessor(self) -> ColumnTransformer:
        """
        构建数据预处理器
        使用ColumnTransformer组织数值和类别特征的预处理流程
        
        Returns
        -------
        ColumnTransformer
            预处理器对象
        """
        # 数值特征处理：中位数填补 + 标准化
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        # 类别特征处理：众数填补 + OneHot编码
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])
        
        # 有序类别特征处理：众数填补 + Ordinal编码
        ordinal_categories = self.config['ordinal_categories']
        ordinal_features = list(ordinal_categories.keys())
        ordinal_categories_list = [ordinal_categories[col] for col in ordinal_features]
        
        ordinal_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('ordinal', OrdinalEncoder(categories=ordinal_categories_list, handle_unknown='use_encoded_value', unknown_value=-1))
        ])
        
        # 组合所有预处理步骤
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, self.config['base_numeric'] + self.config['derived_numeric']),
                ('cat', categorical_transformer, [c for c in self.config['base_categorical'] if c not in ordinal_features] + self.config['derived_categorical']),
                ('ord', ordinal_transformer, ordinal_features)
            ],
            remainder='drop'  # 丢弃未指定的列（如Loan_ID）
        )
        
        return preprocessor
    
    def build_pipeline(self, classifier: str = 'logistic_regression') -> Pipeline:
        """
        构建完整的机器学习Pipeline
        
        Parameters
        ----------
        classifier : str
            分类器类型，可选 'logistic_regression', 'random_forest', 'gradient_boosting', 'svm'
            
        Returns
        -------
        Pipeline
            完整的Pipeline对象
        """
        # 选择分类器
        if classifier == 'logistic_regression':
            clf = LogisticRegression(random_state=self.random_state, max_iter=2000)
        elif classifier == 'random_forest':
            clf = RandomForestClassifier(random_state=self.random_state)
        elif classifier == 'gradient_boosting':
            clf = GradientBoostingClassifier(random_state=self.random_state)
        elif classifier == 'svm':
            clf = SVC(random_state=self.random_state, probability=True)
        else:
            raise ValueError(f"不支持的分类器类型: {classifier}")
        
        # 构建Pipeline
        pipeline = Pipeline(steps=[
            ('feature_engineer', FeatureEngineer()),
            ('outlier_clipper', OutlierClipper(columns=self.config['outlier_columns'])),
            ('preprocessor', self.build_preprocessor()),
            ('classifier', clf)
        ])
        
        self.pipeline = pipeline
        return pipeline
    
    def get_param_grid(self, classifier: str) -> Dict[str, Any]:
        """
        获取超参数搜索网格
        
        Parameters
        ----------
        classifier : str
            分类器类型
            
        Returns
        -------
        Dict[str, Any]
            超参数网格
        """
        if classifier == 'logistic_regression':
            return {
                'classifier__C': [0.01, 0.1, 1, 10, 100],
                'classifier__penalty': ['l1', 'l2'],
                'classifier__solver': ['liblinear', 'saga'],
                'classifier__class_weight': [None, 'balanced']
            }
        elif classifier == 'random_forest':
            return {
                'classifier__n_estimators': [50, 100, 200],
                'classifier__max_depth': [5, 10, 15, None],
                'classifier__min_samples_split': [2, 5, 10],
                'classifier__min_samples_leaf': [1, 2, 4],
                'classifier__class_weight': [None, 'balanced']
            }
        elif classifier == 'gradient_boosting':
            return {
                'classifier__n_estimators': [50, 100, 200],
                'classifier__learning_rate': [0.01, 0.1, 0.2],
                'classifier__max_depth': [3, 5, 7],
                'classifier__min_samples_split': [2, 5],
                'classifier__subsample': [0.8, 1.0]
            }
        elif classifier == 'svm':
            return {
                'classifier__C': [0.1, 1, 10],
                'classifier__kernel': ['rbf', 'linear'],
                'classifier__gamma': ['scale', 'auto', 0.01, 0.001],
                'classifier__class_weight': [None, 'balanced']
            }
        else:
            return {}
    
    def train_with_grid_search(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        classifier: str = 'logistic_regression',
        cv_folds: int = 5,
        scoring: str = 'f1',
        n_jobs: int = -1
    ) -> GridSearchCV:
        """
        使用网格搜索和交叉验证训练模型
        
        Parameters
        ----------
        X_train : pd.DataFrame
            训练特征
        y_train : np.ndarray
            训练标签
        classifier : str
            分类器类型
        cv_folds : int
            交叉验证折数
        scoring : str
            评估指标
        n_jobs : int
            并行作业数
            
        Returns
        -------
        GridSearchCV
            训练好的网格搜索对象
        """
        # 构建Pipeline
        pipeline = self.build_pipeline(classifier)
        
        # 获取参数网格
        param_grid = self.get_param_grid(classifier)
        
        # 设置交叉验证策略
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=self.random_state)
        
        # 创建GridSearchCV
        grid_search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            cv=cv,
            scoring=scoring,
            n_jobs=n_jobs,
            verbose=1,
            return_train_score=True
        )
        
        print(f"\n开始训练 {classifier} 模型...")
        print(f"交叉验证折数: {cv_folds}")
        print(f"评估指标: {scoring}")
        print(f"参数组合数: {len(param_grid)}")
        
        # 训练模型
        grid_search.fit(X_train, y_train)
        
        self.grid_search = grid_search
        self.best_model = grid_search.best_estimator_
        
        print(f"\n最佳参数: {grid_search.best_params_}")
        print(f"最佳交叉验证得分 ({scoring}): {grid_search.best_score_:.4f}")
        
        return grid_search
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        使用训练好的模型进行预测
        
        Parameters
        ----------
        X : pd.DataFrame
            输入特征
            
        Returns
        -------
        np.ndarray
            预测结果
        """
        if self.best_model is None:
            raise ValueError("请先训练模型")
        return self.best_model.predict(X)
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        预测概率
        
        Parameters
        ----------
        X : pd.DataFrame
            输入特征
            
        Returns
        -------
        np.ndarray
            预测概率
        """
        if self.best_model is None:
            raise ValueError("请先训练模型")
        return self.best_model.predict_proba(X)
    
    def get_cv_results(self) -> pd.DataFrame:
        """
        获取交叉验证结果
        
        Returns
        -------
        pd.DataFrame
            交叉验证结果
        """
        if self.grid_search is None:
            raise ValueError("请先训练模型")
        return pd.DataFrame(self.grid_search.cv_results_)
