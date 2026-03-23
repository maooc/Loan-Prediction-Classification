"""
模型评估模块 - 提供全面的模型评估指标和可视化
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve, precision_recall_curve
)
import matplotlib.pyplot as plt
import seaborn as sns


class ModelEvaluator:
    """
    模型评估器类
    提供全面的分类模型评估指标和可视化功能
    """
    
    def __init__(self):
        self.metrics: Dict[str, float] = {}
        self.predictions: Optional[np.ndarray] = None
        self.probabilities: Optional[np.ndarray] = None
        self.true_labels: Optional[np.ndarray] = None
        
    def evaluate(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """
        计算全面的评估指标
        
        Parameters
        ----------
        y_true : np.ndarray
            真实标签
        y_pred : np.ndarray
            预测标签
        y_prob : np.ndarray, optional
            预测概率
            
        Returns
        -------
        Dict[str, float]
            评估指标字典
        """
        self.true_labels = y_true
        self.predictions = y_pred
        self.probabilities = y_prob
        
        # 基础指标
        self.metrics['accuracy'] = accuracy_score(y_true, y_pred)
        self.metrics['precision'] = precision_score(y_true, y_pred, zero_division=0)
        self.metrics['recall'] = recall_score(y_true, y_pred, zero_division=0)
        self.metrics['f1_score'] = f1_score(y_true, y_pred, zero_division=0)
        
        # AUC-ROC（需要概率预测）
        if y_prob is not None:
            # 如果是二分类且y_prob是二维数组，取正类的概率
            if len(y_prob.shape) == 2:
                y_prob_positive = y_prob[:, 1]
            else:
                y_prob_positive = y_prob
            self.metrics['roc_auc'] = roc_auc_score(y_true, y_prob_positive)
        
        return self.metrics
    
    def print_report(self):
        """
        打印详细的评估报告
        """
        print("\n" + "=" * 60)
        print("模型评估报告")
        print("=" * 60)
        
        print("\n【基础指标】")
        print(f"  Accuracy (准确率):  {self.metrics['accuracy']:.4f}")
        print(f"  Precision (精确率): {self.metrics['precision']:.4f}")
        print(f"  Recall (召回率):    {self.metrics['recall']:.4f}")
        print(f"  F1-Score:           {self.metrics['f1_score']:.4f}")
        
        if 'roc_auc' in self.metrics:
            print(f"  ROC-AUC:            {self.metrics['roc_auc']:.4f}")
        
        print("\n【分类详细报告】")
        print(classification_report(
            self.true_labels,
            self.predictions,
            target_names=['Not Approved (N)', 'Approved (Y)']
        ))
    
    def plot_confusion_matrix(self, figsize: tuple = (8, 6), save_path: Optional[str] = None):
        """
        绘制混淆矩阵热力图
        
        Parameters
        ----------
        figsize : tuple
            图像大小
        save_path : str, optional
            保存路径
        """
        if self.true_labels is None or self.predictions is None:
            raise ValueError("请先调用evaluate()方法")
        
        cm = confusion_matrix(self.true_labels, self.predictions)
        
        plt.figure(figsize=figsize)
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=['Not Approved (N)', 'Approved (Y)'],
            yticklabels=['Not Approved (N)', 'Approved (Y)'],
            cbar_kws={'label': 'Count'}
        )
        plt.title('Confusion Matrix (混淆矩阵)', fontsize=14, fontweight='bold')
        plt.xlabel('Predicted Label (预测标签)', fontsize=12)
        plt.ylabel('True Label (真实标签)', fontsize=12)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"混淆矩阵已保存至: {save_path}")
        
        plt.show()
        
        # 打印混淆矩阵解读
        tn, fp, fn, tp = cm.ravel()
        print(f"\n【混淆矩阵解读】")
        print(f"  True Negative (TN):  {tn}  - 正确预测为不通过")
        print(f"  False Positive (FP): {fp}  - 错误预测为通过（误报）")
        print(f"  False Negative (FN): {fn}  - 错误预测为不通过（漏报）")
        print(f"  True Positive (TP):  {tp}  - 正确预测为通过")
    
    def plot_roc_curve(self, figsize: tuple = (8, 6), save_path: Optional[str] = None):
        """
        绘制ROC曲线
        
        Parameters
        ----------
        figsize : tuple
            图像大小
        save_path : str, optional
            保存路径
        """
        if self.probabilities is None:
            raise ValueError("需要提供预测概率才能绘制ROC曲线")
        
        # 获取正类概率
        if len(self.probabilities.shape) == 2:
            y_prob_positive = self.probabilities[:, 1]
        else:
            y_prob_positive = self.probabilities
        
        fpr, tpr, thresholds = roc_curve(self.true_labels, y_prob_positive)
        roc_auc = roc_auc_score(self.true_labels, y_prob_positive)
        
        plt.figure(figsize=figsize)
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate (假阳性率)', fontsize=12)
        plt.ylabel('True Positive Rate (真阳性率)', fontsize=12)
        plt.title('ROC Curve (ROC曲线)', fontsize=14, fontweight='bold')
        plt.legend(loc='lower right')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"ROC曲线已保存至: {save_path}")
        
        plt.show()
    
    def plot_precision_recall_curve(self, figsize: tuple = (8, 6), save_path: Optional[str] = None):
        """
        绘制Precision-Recall曲线
        
        Parameters
        ----------
        figsize : tuple
            图像大小
        save_path : str, optional
            保存路径
        """
        if self.probabilities is None:
            raise ValueError("需要提供预测概率才能绘制PR曲线")
        
        # 获取正类概率
        if len(self.probabilities.shape) == 2:
            y_prob_positive = self.probabilities[:, 1]
        else:
            y_prob_positive = self.probabilities
        
        precision, recall, thresholds = precision_recall_curve(self.true_labels, y_prob_positive)
        
        plt.figure(figsize=figsize)
        plt.plot(recall, precision, color='blue', lw=2)
        plt.xlabel('Recall (召回率)', fontsize=12)
        plt.ylabel('Precision (精确率)', fontsize=12)
        plt.title('Precision-Recall Curve (精确率-召回率曲线)', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"PR曲线已保存至: {save_path}")
        
        plt.show()
    
    def get_metrics_df(self) -> pd.DataFrame:
        """
        获取评估指标的DataFrame格式
        
        Returns
        -------
        pd.DataFrame
            评估指标DataFrame
        """
        return pd.DataFrame([self.metrics])
    
    def compare_models(
        self,
        models_results: Dict[str, Dict[str, float]],
        figsize: tuple = (12, 6)
    ):
        """
        比较多个模型的性能
        
        Parameters
        ----------
        models_results : Dict[str, Dict[str, float]]
            多个模型的评估结果，格式为 {model_name: metrics_dict}
        figsize : tuple
            图像大小
        """
        df = pd.DataFrame(models_results).T
        
        plt.figure(figsize=figsize)
        df.plot(kind='bar', ax=plt.gca())
        plt.title('Model Comparison (模型对比)', fontsize=14, fontweight='bold')
        plt.xlabel('Model', fontsize=12)
        plt.ylabel('Score', fontsize=12)
        plt.legend(loc='best')
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
        
        return df
