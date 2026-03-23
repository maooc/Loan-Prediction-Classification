"""
贷款预测项目 - 主程序入口
重构后的高质量机器学习项目

主要改进：
1. 面向对象设计，模块化结构
2. 无数据泄露：先拆分数据集，再分别进行预处理
3. 使用sklearn Pipeline和ColumnTransformer规范化预处理
4. 特征工程：基于业务逻辑构建衍生特征
5. 交叉验证 + GridSearchCV超参数调优
6. 丰富的评估指标：Accuracy, Precision, Recall, F1, ROC-AUC, 混淆矩阵
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

from loan_prediction.data_loader import DataLoader
from loan_prediction.model_trainer import ModelTrainer
from loan_prediction.evaluator import ModelEvaluator


def prepare_data(train_df: pd.DataFrame) -> tuple:
    """
    准备数据：分离特征和目标变量，处理标签编码
    
    Parameters
    ----------
    train_df : pd.DataFrame
        原始训练数据
        
    Returns
    -------
    tuple
        X(特征), y(标签)
    """
    # 分离特征和目标变量
    X = train_df.drop(['Loan_ID', 'Loan_Status'], axis=1)
    y = train_df['Loan_Status'].map({'Y': 1, 'N': 0}).values
    
    print(f"特征矩阵形状: {X.shape}")
    print(f"目标变量分布: {{1: {(y==1).sum()}, 0: {(y==0).sum()}}}")
    
    return X, y


def main():
    """
    主函数：执行完整的机器学习流程
    """
    print("=" * 70)
    print("贷款预测项目 - 重构版")
    print("=" * 70)
    
    # ============================================================
    # 步骤1: 数据加载
    # ============================================================
    print("\n【步骤1】数据加载")
    print("-" * 50)
    
    data_loader = DataLoader(data_dir="Dataset")
    train_df, test_df = data_loader.load_data()
    
    # 查看数据基本信息
    print("\n训练数据前5行:")
    print(train_df.head())
    print("\n数据类型:")
    print(train_df.dtypes)
    print("\n缺失值统计:")
    print(train_df.isnull().sum())
    
    # ============================================================
    # 步骤2: 数据准备和划分（关键：先划分，防止数据泄露）
    # ============================================================
    print("\n【步骤2】数据准备和划分")
    print("-" * 50)
    
    X, y = prepare_data(train_df)
    
    # 划分训练集和验证集（80%训练，20%验证）
    X_train, X_val, y_train, y_val = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y  # 保持类别比例
    )
    
    print(f"\n数据集划分:")
    print(f"  训练集: {X_train.shape[0]} 样本")
    print(f"  验证集: {X_val.shape[0]} 样本")
    print(f"  训练集正例比例: {y_train.mean():.2%}")
    print(f"  验证集正例比例: {y_val.mean():.2%}")
    
    # ============================================================
    # 步骤3: 模型训练（Pipeline + GridSearchCV）
    # ============================================================
    print("\n【步骤3】模型训练")
    print("-" * 50)
    
    # 定义要尝试的模型
    models_to_try = ['logistic_regression', 'random_forest', 'gradient_boosting']
    model_results = {}
    trained_models = {}
    
    for model_name in models_to_try:
        print(f"\n{'='*50}")
        print(f"训练模型: {model_name}")
        print('='*50)
        
        trainer = ModelTrainer(random_state=42)
        
        # 使用GridSearchCV进行超参数调优
        grid_search = trainer.train_with_grid_search(
            X_train=X_train,
            y_train=y_train,
            classifier=model_name,
            cv_folds=5,
            scoring='f1',  # 使用F1-score作为优化目标
            n_jobs=-1
        )
        
        # 在验证集上评估
        y_pred = trainer.predict(X_val)
        y_prob = trainer.predict_proba(X_val)
        
        # 评估模型
        evaluator = ModelEvaluator()
        metrics = evaluator.evaluate(y_val, y_pred, y_prob)
        
        print(f"\n验证集评估结果:")
        for metric_name, value in metrics.items():
            print(f"  {metric_name}: {value:.4f}")
        
        model_results[model_name] = metrics
        trained_models[model_name] = trainer
    
    # ============================================================
    # 步骤4: 模型对比和选择
    # ============================================================
    print("\n【步骤4】模型对比")
    print("-" * 50)
    
    comparison_df = pd.DataFrame(model_results).T
    print("\n各模型性能对比:")
    print(comparison_df.round(4))
    
    # 选择最佳模型（基于F1-score）
    best_model_name = comparison_df['f1_score'].idxmax()
    print(f"\n最佳模型: {best_model_name}")
    print(f"最佳F1-Score: {comparison_df.loc[best_model_name, 'f1_score']:.4f}")
    
    # ============================================================
    # 步骤5: 最佳模型详细评估
    # ============================================================
    print("\n【步骤5】最佳模型详细评估")
    print("-" * 50)
    
    best_trainer = trained_models[best_model_name]
    y_pred_best = best_trainer.predict(X_val)
    y_prob_best = best_trainer.predict_proba(X_val)
    
    final_evaluator = ModelEvaluator()
    final_evaluator.evaluate(y_val, y_pred_best, y_prob_best)
    final_evaluator.print_report()
    
    # 绘制混淆矩阵
    print("\n")
    final_evaluator.plot_confusion_matrix()
    
    # 绘制ROC曲线
    print("\n")
    final_evaluator.plot_roc_curve()
    
    # ============================================================
    # 步骤6: 生成测试集预测结果
    # ============================================================
    print("\n【步骤6】生成测试集预测")
    print("-" * 50)
    
    # 准备测试数据
    X_test = test_df.drop(['Loan_ID'], axis=1)
    test_ids = test_df['Loan_ID']
    
    # 使用最佳模型进行预测
    test_predictions = best_trainer.predict(X_test)
    test_probabilities = best_trainer.predict_proba(X_test)
    
    # 转换预测结果为原始标签格式
    test_predictions_label = ['Y' if p == 1 else 'N' for p in test_predictions]
    
    # 创建提交文件
    submission = pd.DataFrame({
        'Loan_ID': test_ids,
        'Loan_Status': test_predictions_label
    })
    
    submission_path = 'Dataset/submission_reconstructed.csv'
    submission.to_csv(submission_path, index=False)
    print(f"预测结果已保存至: {submission_path}")
    print(f"\n预测结果统计:")
    print(submission['Loan_Status'].value_counts())
    
    # ============================================================
    # 总结
    # ============================================================
    print("\n" + "=" * 70)
    print("项目执行完成!")
    print("=" * 70)
    print(f"\n重构要点:")
    print("  1. 面向对象设计：封装数据加载、特征工程、模型训练、评估模块")
    print("  2. 无数据泄露：先划分数据集，再分别进行预处理转换")
    print("  3. 规范预处理：使用ColumnTransformer + sklearn Pipeline")
    print("  4. 特征工程：构建家庭总收入、收入贷款比等衍生特征")
    print("  5. 超参数调优：GridSearchCV + 5折交叉验证")
    print("  6. 丰富评估：Accuracy, Precision, Recall, F1, ROC-AUC, 混淆矩阵")
    print(f"\n最佳模型: {best_model_name}")
    print(f"验证集F1-Score: {comparison_df.loc[best_model_name, 'f1_score']:.4f}")


if __name__ == "__main__":
    main()
