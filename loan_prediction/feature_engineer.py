import pandas as pd
import numpy as np
from typing import List, Optional
from sklearn.base import BaseEstimator, TransformerMixin


class FeatureEngineer(BaseEstimator, TransformerMixin):
    
    def __init__(
        self,
        applicant_income_col: str = 'ApplicantIncome',
        coapplicant_income_col: str = 'CoapplicantIncome',
        loan_amount_col: str = 'LoanAmount',
        loan_term_col: str = 'Loan_Amount_Term',
        credit_history_col: str = 'Credit_History'
    ):
        self.applicant_income_col = applicant_income_col
        self.coapplicant_income_col = coapplicant_income_col
        self.loan_amount_col = loan_amount_col
        self.loan_term_col = loan_term_col
        self.credit_history_col = credit_history_col
        
        self.input_features_: Optional[List[str]] = None
        self.output_features_: Optional[List[str]] = None
    
    def fit(self, X: pd.DataFrame, y=None):
        self.input_features_ = X.columns.tolist()
        new_features = [
            'TotalIncome',
            'IncomeToLoanRatio',
            'MonthlyPaymentEstimate',
            'IncomePerLoan',
            'HasCoapplicant',
            'LoanAmountPerTerm',
            'IncomeCategory',
            'LoanCategory'
        ]
        self.output_features_ = self.input_features_ + new_features
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_transformed = X.copy()
        
        X_transformed = self._create_total_income(X_transformed)
        X_transformed = self._create_income_to_loan_ratio(X_transformed)
        X_transformed = self._create_monthly_payment_estimate(X_transformed)
        X_transformed = self._create_income_per_loan(X_transformed)
        X_transformed = self._create_has_coapplicant(X_transformed)
        X_transformed = self._create_loan_amount_per_term(X_transformed)
        X_transformed = self._create_income_category(X_transformed)
        X_transformed = self._create_loan_category(X_transformed)
        
        return X_transformed
    
    def _create_total_income(self, df: pd.DataFrame) -> pd.DataFrame:
        df['TotalIncome'] = df[self.applicant_income_col] + df[self.coapplicant_income_col]
        return df
    
    def _create_income_to_loan_ratio(self, df: pd.DataFrame) -> pd.DataFrame:
        df['IncomeToLoanRatio'] = np.where(
            df[self.loan_amount_col] > 0,
            df['TotalIncome'] / (df[self.loan_amount_col] * 1000),
            0
        )
        return df
    
    def _create_monthly_payment_estimate(self, df: pd.DataFrame) -> pd.DataFrame:
        df['MonthlyPaymentEstimate'] = np.where(
            df[self.loan_term_col] > 0,
            (df[self.loan_amount_col] * 1000) / df[self.loan_term_col],
            0
        )
        return df
    
    def _create_income_per_loan(self, df: pd.DataFrame) -> pd.DataFrame:
        df['IncomePerLoan'] = np.where(
            df[self.loan_amount_col] > 0,
            df['TotalIncome'] / df[self.loan_amount_col],
            0
        )
        return df
    
    def _create_has_coapplicant(self, df: pd.DataFrame) -> pd.DataFrame:
        df['HasCoapplicant'] = (df[self.coapplicant_income_col] > 0).astype(int)
        return df
    
    def _create_loan_amount_per_term(self, df: pd.DataFrame) -> pd.DataFrame:
        df['LoanAmountPerTerm'] = np.where(
            df[self.loan_term_col] > 0,
            df[self.loan_amount_col] / df[self.loan_term_col],
            0
        )
        return df
    
    def _create_income_category(self, df: pd.DataFrame) -> pd.DataFrame:
        df['IncomeCategory'] = pd.cut(
            df['TotalIncome'],
            bins=[0, 2500, 5000, 10000, float('inf')],
            labels=['Low', 'Medium', 'High', 'VeryHigh']
        )
        return df
    
    def _create_loan_category(self, df: pd.DataFrame) -> pd.DataFrame:
        df['LoanCategory'] = pd.cut(
            df[self.loan_amount_col],
            bins=[0, 100, 200, 300, float('inf')],
            labels=['Small', 'Medium', 'Large', 'VeryLarge']
        )
        return df
    
    def get_feature_names_out(self, input_features=None) -> List[str]:
        if self.output_features_ is None:
            raise ValueError("FeatureEngineer has not been fitted yet.")
        return self.output_features_
    
    def get_derived_features_info(self) -> dict:
        return {
            'TotalIncome': '家庭总收入 = 申请人收入 + 共同申请人收入',
            'IncomeToLoanRatio': '收入贷款比 = 总收入 / (贷款金额 * 1000)',
            'MonthlyPaymentEstimate': '月还款估算 = (贷款金额 * 1000) / 贷款期限',
            'IncomePerLoan': '单位贷款收入比 = 总收入 / 贷款金额',
            'HasCoapplicant': '是否有共同申请人 (0/1)',
            'LoanAmountPerTerm': '每期还款金额 = 贷款金额 / 贷款期限',
            'IncomeCategory': '收入等级分类 (Low/Medium/High/VeryHigh)',
            'LoanCategory': '贷款金额分类 (Small/Medium/Large/VeryLarge)'
        }
