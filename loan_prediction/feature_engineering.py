"""
特征工程模块 - 包含特征衍生和无数据泄露的预处理
"""

import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from typing import List, Optional


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """
    自定义特征工程转换器
    基于贷款业务逻辑构建有意义的衍生特征
    """
    
    def __init__(self):
        self.feature_names_out_: Optional[List[str]] = None
    
    def fit(self, X: pd.DataFrame, y=None):
        """
        拟合转换器（记录输出特征名）
        
        Parameters
        ----------
        X : pd.DataFrame
            输入数据
        y : array-like, optional
            目标变量
        """
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        执行特征转换，创建衍生特征
        
        Parameters
        ----------
        X : pd.DataFrame
            输入数据
            
        Returns
        -------
        pd.DataFrame
            添加了衍生特征的数据
        """
        X = X.copy()
        
        # 1. 家庭总收入 = 申请人收入 + 共同申请人收入
        X['Total_Income'] = X['ApplicantIncome'] + X['CoapplicantIncome']
        
        # 2. 收入贷款比（估算月供占收入比例）
        # 假设年利率为10%，计算月供
        # 使用简单估算：月供 ≈ 贷款金额 / 贷款期限（月）
        X['Loan_Term_Ratio'] = X['LoanAmount'] / X['Loan_Amount_Term']
        
        # 3. 收入贷款偿还比 = 月供 / 家庭总收入
        # 这个比例越低，偿还能力越强
        X['Income_Loan_Ratio'] = X['Loan_Term_Ratio'] / (X['Total_Income'] + 1e-6)
        
        # 4. 人均家庭收入（根据受抚养人数估算）
        # 将Dependents转换为数值
        X['Dependents_Numeric'] = X['Dependents'].map({'0': 0, '1': 1, '2': 2, '3+': 3})
        X['Income_Per_Person'] = X['Total_Income'] / (X['Dependents_Numeric'] + 1)
        
        # 5. 贷款金额与收入比
        X['Loan_Income_Ratio'] = X['LoanAmount'] / (X['Total_Income'] + 1e-6)
        
        # 6. 是否有共同申请人
        X['Has_Coapplicant'] = (X['CoapplicantIncome'] > 0).astype(int)
        
        # 7. 收入水平分类（基于训练数据分布，这里使用固定阈值）
        X['Income_Level'] = pd.cut(
            X['Total_Income'],
            bins=[0, 3000, 6000, 10000, float('inf')],
            labels=['Low', 'Medium', 'High', 'Very_High']
        ).astype(str)
        
        # 8. 贷款期限分类
        X['Loan_Term_Category'] = pd.cut(
            X['Loan_Amount_Term'],
            bins=[0, 180, 300, 360, float('inf')],
            labels=['Short', 'Medium', 'Long', 'Very_Long']
        ).astype(str)
        
        # 9. 信用历史与贷款金额交互
        X['Credit_Loan_Interaction'] = X['Credit_History'] * np.log1p(X['LoanAmount'])
        
        # 删除临时列
        X = X.drop(['Dependents_Numeric', 'Loan_Term_Ratio'], axis=1, errors='ignore')
        
        self.feature_names_out_ = X.columns.tolist()
        
        return X
    
    def get_feature_names_out(self, input_features=None):
        """获取输出特征名"""
        return self.feature_names_out_


class OutlierClipper(BaseEstimator, TransformerMixin):
    """
    异常值截断转换器
    使用IQR方法识别并截断异常值
    """
    
    def __init__(self, columns: List[str], factor: float = 1.5):
        """
        初始化
        
        Parameters
        ----------
        columns : List[str]
            需要处理的数值列
        factor : float
            IQR倍数因子，默认1.5
        """
        self.columns = columns
        self.factor = factor
        self.bounds_ = {}
    
    def fit(self, X: pd.DataFrame, y=None):
        """
        基于训练数据计算异常值边界
        
        Parameters
        ----------
        X : pd.DataFrame
            训练数据
        """
        for col in self.columns:
            if col in X.columns:
                Q1 = X[col].quantile(0.25)
                Q3 = X[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - self.factor * IQR
                upper_bound = Q3 + self.factor * IQR
                self.bounds_[col] = (lower_bound, upper_bound)
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        截断异常值
        
        Parameters
        ----------
        X : pd.DataFrame
            输入数据
            
        Returns
        -------
        pd.DataFrame
            处理后的数据
        """
        X = X.copy()
        for col, (lower, upper) in self.bounds_.items():
            if col in X.columns:
                X[col] = X[col].clip(lower=lower, upper=upper)
        return X


def get_preprocessor_config() -> dict:
    """
    获取预处理器配置
    
    Returns
    -------
    dict
        包含数值和类别特征的配置信息
    """
    # 基础数值特征
    base_numeric = [
        'ApplicantIncome',
        'CoapplicantIncome',
        'LoanAmount',
        'Loan_Amount_Term',
        'Credit_History'
    ]
    
    # 基础类别特征
    base_categorical = [
        'Gender',
        'Married',
        'Dependents',
        'Education',
        'Self_Employed',
        'Property_Area'
    ]
    
    # 衍生数值特征（由FeatureEngineer生成）
    derived_numeric = [
        'Total_Income',
        'Income_Loan_Ratio',
        'Income_Per_Person',
        'Loan_Income_Ratio',
        'Has_Coapplicant',
        'Credit_Loan_Interaction'
    ]
    
    # 衍生类别特征
    derived_categorical = [
        'Income_Level',
        'Loan_Term_Category'
    ]
    
    # 需要进行异常值处理的列
    outlier_columns = [
        'ApplicantIncome',
        'CoapplicantIncome',
        'LoanAmount',
        'Total_Income'
    ]
    
    return {
        'base_numeric': base_numeric,
        'base_categorical': base_categorical,
        'derived_numeric': derived_numeric,
        'derived_categorical': derived_categorical,
        'outlier_columns': outlier_columns,
        'ordinal_categories': {
            'Dependents': ['0', '1', '2', '3+'],
            'Income_Level': ['Low', 'Medium', 'High', 'Very_High'],
            'Loan_Term_Category': ['Short', 'Medium', 'Long', 'Very_Long']
        }
    }
