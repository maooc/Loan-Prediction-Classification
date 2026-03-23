"""
数据加载模块 - 负责读取和初步处理数据
"""

import pandas as pd
from pathlib import Path
from typing import Tuple, Optional


class DataLoader:
    """
    数据加载器类，负责从CSV文件加载训练和测试数据
    """
    
    def __init__(self, data_dir: str = "Dataset"):
        """
        初始化数据加载器
        
        Parameters
        ----------
        data_dir : str
            数据目录路径
        """
        self.data_dir = Path(data_dir)
        self.train_data: Optional[pd.DataFrame] = None
        self.test_data: Optional[pd.DataFrame] = None
        
    def load_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        加载训练和测试数据
        
        Returns
        -------
        Tuple[pd.DataFrame, pd.DataFrame]
            训练数据和测试数据
        """
        train_path = self.data_dir / "train.csv"
        test_path = self.data_dir / "test.csv"
        
        if not train_path.exists():
            raise FileNotFoundError(f"训练数据文件不存在: {train_path}")
        if not test_path.exists():
            raise FileNotFoundError(f"测试数据文件不存在: {test_path}")
        
        self.train_data = pd.read_csv(train_path)
        self.test_data = pd.read_csv(test_path)
        
        print(f"训练数据加载完成: {self.train_data.shape}")
        print(f"测试数据加载完成: {self.test_data.shape}")
        
        return self.train_data, self.test_data
    
    def get_feature_columns(self) -> list:
        """
        获取特征列名（排除ID和目标变量）
        
        Returns
        -------
        list
            特征列名列表
        """
        if self.train_data is None:
            raise ValueError("请先调用load_data()加载数据")
        
        exclude_cols = ['Loan_ID', 'Loan_Status']
        return [col for col in self.train_data.columns if col not in exclude_cols]
    
    @staticmethod
    def get_column_types() -> Tuple[list, list]:
        """
        获取数值型和类别型特征列名
        
        Returns
        -------
        Tuple[list, list]
            数值型特征列表和类别型特征列表
        """
        numeric_features = [
            'ApplicantIncome',
            'CoapplicantIncome',
            'LoanAmount',
            'Loan_Amount_Term',
            'Credit_History'
        ]
        
        categorical_features = [
            'Gender',
            'Married',
            'Dependents',
            'Education',
            'Self_Employed',
            'Property_Area'
        ]
        
        return numeric_features, categorical_features
