"""
贷款预测分类项目 - 高质量模块化实现
========================================
重构说明：
1. 采用模块化设计，分离数据处理、特征工程、模型训练等职责
2. 杜绝数据泄露：先拆分训练/测试集，再拟合预处理器
3. 使用sklearn ColumnTransformer + Pipeline构建完整流水线
4. 增加衍生特征挖掘（基于贷款业务逻辑）
5. 使用GridSearchCV进行超参数调优
6. 丰富评估指标输出
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, classification_report)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC


# -----------------------------------------------------------------------------
# 工具类：自定义特征工程转换器
# -----------------------------------------------------------------------------
class FeatureEngineer(BaseEstimator, TransformerMixin):
    """
    自定义特征工程转换器，基于贷款业务逻辑挖掘衍生特征
    关键：在 fit 阶段学习训练集统计量，杜绝数据泄露！
    输入：原始DataFrame
    输出：添加衍生特征后的DataFrame
    """
    def __init__(self, high_income_quantile=0.75):
        self.high_income_quantile = high_income_quantile
        # 从训练集学习到的统计量
        self.applicant_income_threshold_ = None
        self.total_income_median_ = None
        self.loan_amount_median_ = None
        
    def fit(self, X, y=None):
        """
        从训练集学习统计量，仅在 fit 阶段执行！
        这是杜绝数据泄露的关键：所有需要统计分布的参数都在训练集上学习
        """
        X = X.copy()
        
        # 计算训练集上的高收入阈值（75分位数）
        self.applicant_income_threshold_ = X['ApplicantIncome'].quantile(self.high_income_quantile)
        
        # 计算训练集上的其他统计量，用于异常值处理或缺失值参考
        temp_total_income = X['ApplicantIncome'] + X['CoapplicantIncome']
        self.total_income_median_ = temp_total_income.median()
        self.loan_amount_median_ = X['LoanAmount'].median()
        
        return self
    
    def transform(self, X):
        """
        使用训练集学习到的统计量进行特征转换
        所有统计判断都使用 fit 阶段学到的参数，不使用当前数据的分布
        """
        X = X.copy()
        
        # 1. 家庭总收入 = 申请人收入 + 共同申请人收入（无数据泄露风险：行内计算）
        X['TotalIncome'] = X['ApplicantIncome'] + X['CoapplicantIncome']
        
        # 2. 月均收入（估算）（无数据泄露风险：行内计算）
        X['MonthlyIncome'] = X['TotalIncome'] / 12
        
        # 3. 月均贷款（估算）（无数据泄露风险：行内计算）
        X['MonthlyLoanPayment'] = X['LoanAmount'] / (X['Loan_Amount_Term'] / 12)
        
        # 4. 收入贷款比 = 月均贷款 / 月均收入 * 1000（无数据泄露风险：行内计算）
        X['IncomeLoanRatio'] = (X['MonthlyLoanPayment'] / X['MonthlyIncome']) * 1000
        X['IncomeLoanRatio'] = X['IncomeLoanRatio'].replace([np.inf, -np.inf], np.nan)
        
        # 5. 贷款金额收入比 = 贷款金额 * 1000 / 家庭总收入（无数据泄露风险：行内计算）
        X['LoanIncomeRatio'] = (X['LoanAmount'] * 1000) / X['TotalIncome']
        X['LoanIncomeRatio'] = X['LoanIncomeRatio'].replace([np.inf, -np.inf], np.nan)
        
        # 6. 还款期数比例（相对于标准360期）（无数据泄露风险：行内计算）
        X['TermRatio'] = X['Loan_Amount_Term'] / 360
        
        # 7. 月收入是否为高收入（关键：使用训练集学到的阈值，不是当前数据分位数！）
        X['IsHighIncome'] = (X['ApplicantIncome'] > self.applicant_income_threshold_).astype(int)
        
        # 8. 收入稳定性标识：申请人收入占家庭总收入比例较高
        X['PrimaryEarnerFlag'] = (X['ApplicantIncome'] / (X['TotalIncome'] + 1) > 0.7).astype(int)
        
        # 9. 大额贷款标识：使用训练集中位数作为判断基准
        X['LargeLoanFlag'] = (X['LoanAmount'] > self.loan_amount_median_ * 1.5).astype(int)
        
        # 10. 短期贷款标识
        X['ShortTermFlag'] = (X['Loan_Amount_Term'] < 360).astype(int)
        
        return X


class ColumnSelector(BaseEstimator, TransformerMixin):
    """选择指定列用于后续处理"""
    def __init__(self, columns):
        self.columns = columns
        
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        return X[self.columns]


# -----------------------------------------------------------------------------
# 数据加载模块
# -----------------------------------------------------------------------------
class DataLoader:
    """数据加载器"""
    def __init__(self, train_path, test_path=None):
        self.train_path = train_path
        self.test_path = test_path
        
    def load_data(self):
        """加载训练数据和测试数据"""
        train_df = pd.read_csv(self.train_path)
        print(f"训练集加载完成，行数: {len(train_df)}, 列数: {train_df.shape[1]}")
        
        if self.test_path:
            test_df = pd.read_csv(self.test_path)
            print(f"测试集加载完成，行数: {len(test_df)}, 列数: {test_df.shape[1]}")
            return train_df, test_df
        
        return train_df
    
    def split_features_target(self, df, target_col='Loan_Status'):
        """分离特征和目标变量"""
        X = df.drop([target_col, 'Loan_ID'], axis=1)
        y = df[target_col].map({'Y': 1, 'N': 0})
        return X, y


# -----------------------------------------------------------------------------
# 数据预处理模块
# -----------------------------------------------------------------------------
class DataPreprocessor:
    """数据预处理器：构建完整的特征处理流水线"""
    def __init__(self):
        self.feature_names = None
        
    def get_preprocessing_pipeline(self):
        """
        构建预处理流水线：
        - 数值特征：中位数填充 + 标准化
        - 类别特征（二元）：众数填充 + OrdinalEncoder
        - 类别特征（多元）：众数填充 + OneHotEncoder
        """
        # 特征类型分类
        numeric_features = [
            'ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 
            'Loan_Amount_Term', 'TotalIncome', 'MonthlyIncome',
            'MonthlyLoanPayment', 'IncomeLoanRatio', 'LoanIncomeRatio', 'TermRatio'
        ]
        
        binary_cat_features = [
            'Gender', 'Married', 'Education', 'Self_Employed', 'Credit_History', 
            'IsHighIncome', 'PrimaryEarnerFlag', 'LargeLoanFlag', 'ShortTermFlag'
        ]
        
        multi_cat_features = [
            'Dependents', 'Property_Area'
        ]
        
        # 数值特征流水线
        numeric_transformer = Pipeline(steps=[
            ('selector', ColumnSelector(columns=numeric_features)),
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        # 二元类别特征流水线
        binary_cat_transformer = Pipeline(steps=[
            ('selector', ColumnSelector(columns=binary_cat_features)),
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
        ])
        
        # 多元类别特征流水线
        multi_cat_transformer = Pipeline(steps=[
            ('selector', ColumnSelector(columns=multi_cat_features)),
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'))
        ])
        
        # 合并所有处理步骤
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, numeric_features),
                ('bin_cat', binary_cat_transformer, binary_cat_features),
                ('multi_cat', multi_cat_transformer, multi_cat_features)
            ],
            remainder='drop'
        )
        
        # 完整流水线：特征工程 + 预处理
        full_pipeline = Pipeline(steps=[
            ('feature_engineering', FeatureEngineer()),
            ('preprocessing', preprocessor)
        ])
        
        return full_pipeline


# -----------------------------------------------------------------------------
# 模型训练与评估模块
# -----------------------------------------------------------------------------
class ModelTrainer:
    """模型训练器：包含超参数调优和交叉验证"""
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.best_model = None
        self.preprocessor = None
        
    def train_with_grid_search(self, X_train, y_train, preprocessor):
        """使用GridSearchCV进行超参数调优"""
        self.preprocessor = preprocessor
        
        # 定义多个模型和参数网格
        models_params = [
            {
                'model': LogisticRegression(max_iter=1000, random_state=self.random_state),
                'params': {
                    'classifier__C': [0.01, 0.1, 1, 10, 100],
                    'classifier__penalty': ['l2'],
                    'classifier__solver': ['lbfgs', 'saga']
                }
            },
            {
                'model': RandomForestClassifier(random_state=self.random_state),
                'params': {
                    'classifier__n_estimators': [100, 200],
                    'classifier__max_depth': [5, 10, None],
                    'classifier__min_samples_split': [2, 5]
                }
            },
            {
                'model': SVC(probability=True, random_state=self.random_state),
                'params': {
                    'classifier__C': [0.1, 1, 10],
                    'classifier__gamma': ['scale', 'auto'],
                    'classifier__kernel': ['rbf', 'linear']
                }
            }
        ]
        
        best_score = 0
        best_model_info = None
        
        # 分层交叉验证
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state)
        
        for model_info in models_params:
            print(f"\n正在训练模型: {model_info['model'].__class__.__name__}")
            
            # 构建完整Pipeline：预处理 + 分类器
            full_pipeline = Pipeline(steps=[
                ('preprocessor', preprocessor),
                ('classifier', model_info['model'])
            ])
            
            grid_search = GridSearchCV(
                full_pipeline,
                model_info['params'],
                cv=cv,
                scoring='accuracy',
                n_jobs=-1,
                verbose=1
            )
            
            grid_search.fit(X_train, y_train)
            
            print(f"最佳参数: {grid_search.best_params_}")
            print(f"交叉验证准确率: {grid_search.best_score_:.4f}")
            
            if grid_search.best_score_ > best_score:
                best_score = grid_search.best_score_
                best_model_info = {
                    'pipeline': grid_search.best_estimator_,
                    'score': best_score,
                    'model_name': model_info['model'].__class__.__name__
                }
        
        self.best_model = best_model_info['pipeline']
        print(f"\n最优模型: {best_model_info['model_name']}, 交叉验证准确率: {best_score:.4f}")
        
        return self.best_model
    
    def evaluate_model(self, X_test, y_test):
        """评估模型性能，输出丰富的评估指标"""
        if self.best_model is None:
            raise ValueError("模型尚未训练，请先调用 train_with_grid_search()")
        
        y_pred = self.best_model.predict(X_test)
        y_prob = self.best_model.predict_proba(X_test)[:, 1]
        
        print("\n" + "="*60)
        print("模型评估报告".center(60))
        print("="*60)
        
        # 基本指标
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        print(f"\n准确率 (Accuracy): {accuracy:.4f}")
        print(f"精确率 (Precision): {precision:.4f}")
        print(f"召回率 (Recall): {recall:.4f}")
        print(f"F1 得分 (F1-Score): {f1:.4f}")
        
        # 混淆矩阵
        print("\n混淆矩阵:")
        cm = confusion_matrix(y_test, y_pred)
        cm_df = pd.DataFrame(
            cm,
            index=['实际: 拒绝(N)', '实际: 通过(Y)'],
            columns=['预测: 拒绝(N)', '预测: 通过(Y)']
        )
        print(cm_df)
        
        # 分类报告
        print("\n分类报告:")
        print(classification_report(y_test, y_pred, target_names=['拒绝(N)', '通过(Y)']))
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'confusion_matrix': cm
        }
    
    def predict_test_data(self, X_test, loan_ids):
        """预测测试集并生成输出结果"""
        if self.best_model is None:
            raise ValueError("模型尚未训练，请先调用 train_with_grid_search()")
        
        predictions = self.best_model.predict(X_test.drop('Loan_ID', axis=1))
        predictions_mapped = ['Y' if p == 1 else 'N' for p in predictions]
        
        output_df = pd.DataFrame({
            'Loan_ID': loan_ids,
            'Loan_Status': predictions_mapped
        })
        
        return output_df


# -----------------------------------------------------------------------------
# 主执行函数
# -----------------------------------------------------------------------------
def main():
    # 配置路径
    TRAIN_PATH = './Dataset/train.csv'
    TEST_PATH = './Dataset/test.csv'
    OUTPUT_PATH = './Dataset/output_submission.csv'
    
    print("="*60)
    print("贷款预测分类项目 - 高质量模块化实现".center(60))
    print("="*60)
    
    # 1. 加载数据
    print("\n[1/5] 加载数据...")
    loader = DataLoader(TRAIN_PATH, TEST_PATH)
    train_df, test_df = loader.load_data()
    X, y = loader.split_features_target(train_df)
    
    # 2. 拆分训练/验证集（关键：先拆分再处理，杜绝数据泄露）
    print("\n[2/5] 拆分训练集和验证集...")
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"训练集大小: {len(X_train)}, 验证集大小: {len(X_val)}")
    
    # 3. 构建预处理流水线
    print("\n[3/5] 构建预处理流水线...")
    preprocessor = DataPreprocessor().get_preprocessing_pipeline()
    
    # 4. 模型训练与超参数调优
    print("\n[4/5] 模型训练与超参数调优...")
    trainer = ModelTrainer(random_state=42)
    best_model = trainer.train_with_grid_search(X_train, y_train, preprocessor)
    
    # 5. 模型评估
    print("\n[5/5] 模型评估...")
    eval_metrics = trainer.evaluate_model(X_val, y_val)
    
    # 可选：生成测试集预测结果
    print("\n正在生成测试集预测结果...")
    test_loan_ids = test_df['Loan_ID']
    output_df = trainer.predict_test_data(test_df, test_loan_ids)
    output_df.to_csv(OUTPUT_PATH, index=False)
    print(f"测试集预测结果已保存至: {OUTPUT_PATH}")
    
    print("\n" + "="*60)
    print("项目执行完成！".center(60))
    print("="*60)
    
    return best_model, eval_metrics


if __name__ == "__main__":
    main()
