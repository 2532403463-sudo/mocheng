import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import warnings

warnings.filterwarnings('ignore')

# 1. 初始化配置
RESULT_DIR = 'result2_self'
os.makedirs(RESULT_DIR, exist_ok=True)

# 2. 加载数据
preprocess_dir = 'result1_clean'
if not os.path.exists(preprocess_dir):
    raise FileNotFoundError(f"预处理数据目录 {preprocess_dir} 不存在，请先运行数据预处理代码")


def load_matched_data(feat_path, label_path):
    feat_df = pd.read_csv(feat_path)
    label_df = pd.read_csv(label_path)

    min_samples = min(len(feat_df), len(label_df))
    feat_df = feat_df.iloc[:min_samples].copy()
    label_df = label_df.iloc[:min_samples].copy()

    for col in feat_df.columns:
        feat_df[col] = pd.to_numeric(feat_df[col], errors='coerce').fillna(0.0)
    label_col = label_df.columns[0]
    label_df[label_col] = pd.to_numeric(label_df[label_col], errors='coerce').fillna(0.0)

    X = feat_df.values.astype(np.float64)
    y = label_df[label_col].values.astype(np.float64)

    print(f"加载完成: {os.path.basename(feat_path)} → 样本数{X.shape[0]}, 特征数{X.shape[1]}")
    return X, y


# 加载训练集和测试集
X_train, y_train = load_matched_data(
    f'{preprocess_dir}/X_train.csv',
    f'{preprocess_dir}/y_train.csv'
)
X_test, y_test = load_matched_data(
    f'{preprocess_dir}/X_test.csv',
    f'{preprocess_dir}/y_test.csv'
)


# 添加偏置项
def add_bias(X):
    return np.hstack((np.ones((X.shape[0], 1), dtype=np.float64), X))


X_train_bias = add_bias(X_train)
X_test_bias = add_bias(X_test)


# 3. 自编线性回归模型
class LinearRegressionSelf:
    def __init__(self):
        self.weights = None

    def fit(self, X, y):
        try:
            X_T = X.T
            reg_param = 1e-6 * np.trace(np.dot(X_T, X))
            X_T_X = np.dot(X_T, X) + reg_param * np.eye(X.shape[1], dtype=np.float64)
            self.weights = np.dot(np.dot(np.linalg.inv(X_T_X), X_T), y)
            print(f"\n模型训练完成->参数数量: {len(self.weights)}")
        except Exception as e:
            raise RuntimeError(f"训练失败: {str(e)}")

    def predict(self, X):
        if self.weights is None:
            raise ValueError("请先调用fit()训练模型")
        return np.dot(X, self.weights)


# 4. 模型训练与预测
model = LinearRegressionSelf()
model.fit(X_train_bias, y_train)

y_train_pred = model.predict(X_train_bias)
y_test_pred = model.predict(X_test_bias)

y_train_pred = np.maximum(y_train_pred, 0.0)
y_test_pred = np.maximum(y_test_pred, 0.0)


# 5. 性能评估（核心指标）
def calculate_metrics(y_true, y_pred, set_name):
    """计算MAE、RMSE、R²"""
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    ss_total = np.sum((y_true - np.mean(y_true)) ** 2)
    ss_residual = np.sum((y_true - y_pred) ** 2)
    r2 = 1 - (ss_residual / ss_total) if ss_total > 1e-6 else 0.0
    return {
        '数据集': set_name,
        'MAE': round(mae, 2),
        'RMSE': round(rmse, 2),
        'R²': round(r2, 4)
    }


# 计算训练集和测试集指标
train_metrics = calculate_metrics(y_train, y_train_pred, '训练集')
test_metrics = calculate_metrics(y_test, y_test_pred, '测试集')
metrics_df = pd.DataFrame([train_metrics, test_metrics])

# 打印评估结果
print(f"\n=== 模型性能评估 ===")
print(metrics_df.to_string(index=False))

# 6. 拟合状态判断
print(f"\n=== 拟合状态分析 ===")
train_r2 = train_metrics['R²']
test_r2 = test_metrics['R²']
r2_diff = abs(train_r2 - test_r2)

# 判断逻辑
if train_r2 < 0.5 and test_r2 < 0.5:
    fit_status = "欠拟合"
    reason = f"训练集R²({train_r2:.4f})和测试集R²({test_r2:.4f})均较低，模型复杂度不足"
elif r2_diff > 0.2:
    fit_status = "过拟合"
    reason = f"R²差异过大({r2_diff:.4f})，训练集表现远好于测试集"
else:
    fit_status = "良好拟合"
    reason = f"R²接近（差异{r2_diff:.4f}），训练集({train_r2:.4f})与测试集({test_r2:.4f})泛化能力稳定"

print(f"拟合状态: {fit_status}")
print(f"判断依据: {reason}")

# 7. 结果保存（全部存入result2_self）
predictions_df = pd.DataFrame({
    '样本序号': range(1, len(y_test) + 1),
    '真实房价': y_test.round(2),
    '预测房价': y_test_pred.round(2),
    '预测误差': (y_test - y_test_pred).round(2)
})
predictions_df.to_csv(f'{RESULT_DIR}/测试集预测结果.csv', index=False, encoding='utf-8')

metrics_df.to_csv(f'{RESULT_DIR}/模型性能指标.csv', index=False, encoding='utf-8')

param_names = ['偏置项'] + [f'特征_{i}' for i in range(1, len(model.weights))]
params_df = pd.DataFrame({
    '参数名称': param_names,
    '参数值': model.weights.round(6),
    '参数绝对值': np.abs(model.weights).round(6)
}).sort_values('参数绝对值', ascending=False)  # 按参数重要性排序
params_df.to_csv(f'{RESULT_DIR}/模型参数.csv', index=False, encoding='utf-8')

fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor='white')

axes[0].scatter(y_test, y_test_pred, alpha=0.7, color='#2E86AB', s=60, edgecolor='white', linewidth=0.5)
axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Perfect Prediction')
axes[0].set_xlabel('True House Price (Unit Area)', fontsize=12)
axes[0].set_ylabel('Predicted House Price (Unit Area)', fontsize=12)
axes[0].set_title(f'Test Set: True vs Predicted\nR² = {test_r2:.4f}', fontsize=13, pad=15)
axes[0].legend(fontsize=10)
axes[0].grid(alpha=0.3, linestyle='-', linewidth=0.5)

errors = y_test - y_test_pred
axes[1].hist(errors, bins=18, alpha=0.7, color='#A23B72', edgecolor='white', linewidth=0.5)
axes[1].axvline(x=0, color='red', linestyle='--', lw=2, label='Error = 0')
axes[1].set_xlabel('Prediction Error', fontsize=12)
axes[1].set_ylabel('Frequency', fontsize=12)
axes[1].set_title(f'Prediction Error Distribution\nMAE = {test_metrics["MAE"]:.2f}', fontsize=13, pad=15)
axes[1].legend(fontsize=10)
axes[1].grid(alpha=0.3, linestyle='-', linewidth=0.5, axis='y')

plt.tight_layout()
plt.savefig(f'{RESULT_DIR}/模型结果可视化.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()

# 8. 结果总结
print(f"核心指标：训练集R²={train_r2:.4f}，测试集R²={test_r2:.4f}")
print(f"拟合状态：{fit_status}")