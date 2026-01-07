import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
# 1. 初始化配置
RESULT_DIR = 'result3_sklearn'
os.makedirs(RESULT_DIR, exist_ok=True)

# 2. 加载预处理数据（从result1_clean读取）
preprocess_dir = 'result1_clean'

X_train = pd.read_csv(f'{preprocess_dir}/X_train.csv')
X_test = pd.read_csv(f'{preprocess_dir}/X_test.csv')
y_train = pd.read_csv(f'{preprocess_dir}/y_train.csv').squeeze()
y_test = pd.read_csv(f'{preprocess_dir}/y_test.csv').squeeze()

print(f"  - 训练集: X({X_train.shape}), y({y_train.shape})")
print(f"  - 测试集: X({X_test.shape}), y({y_test.shape})")

# 3. 训练随机森林模型
# 初始化随机森林回归器
rf_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)

# 模型训练
print(f"\n开始训练随机森林模型...")
rf_model.fit(X_train, y_train)

# 4. 模型预测与性能评估
# 生成预测结果
y_train_pred = rf_model.predict(X_train)  # 训练集预测
y_test_pred = rf_model.predict(X_test)    # 测试集预测

# 计算评估指标（回归任务核心指标）
def calculate_metrics(y_true, y_pred, set_name):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return {
        '数据集': set_name,
        'MAE': round(mae, 2),    # 平均绝对误差
        'RMSE': round(rmse, 2),  # 均方根误差
        'R²': round(r2, 4)       # 决定系数（越接近1越好）
    }

# 计算训练集和测试集指标
train_metrics = calculate_metrics(y_train, y_train_pred, '训练集')
test_metrics = calculate_metrics(y_test, y_test_pred, '测试集')

metrics_df = pd.DataFrame([train_metrics, test_metrics])
print(f"\n=== 模型性能评估 ===")
print(metrics_df.to_string(index=False))

# 5. 拟合状态判断（过拟合/欠拟合/良好拟合）
print(f"\n=== 拟合状态分析 ===")
train_r2 = train_metrics['R²']
test_r2 = test_metrics['R²']
r2_diff = train_r2 - test_r2

# 拟合状态判断逻辑
if train_r2 < 0.6 and test_r2 < 0.6:
    fit_status = "欠拟合"
    reason = f"训练集R²({train_r2:.4f})和测试集R²({test_r2:.4f})均较低，模型未充分学习数据规律"
elif r2_diff > 0.15:
    fit_status = "过拟合"
    reason = f"训练集R²({train_r2:.4f})远高于测试集R²({test_r2:.4f})，差异={r2_diff:.4f}，模型在训练集过度拟合"
else:
    fit_status = "良好拟合"
    reason = f"训练集R²({train_r2:.4f})与测试集R²({test_r2:.4f})接近，差异={r2_diff:.4f}，模型泛化能力较好"

print(f"拟合状态: {fit_status}")
print(f"判断依据: {reason}")

# 6. 结果保存（所有文件存入result3_sklearn）
predictions_df = pd.DataFrame({
    '测试集真实房价': y_test.values,
    '测试集预测房价': y_test_pred,
    '预测误差': np.round(y_test.values - y_test_pred, 2)
})
predictions_df.to_csv(f'{RESULT_DIR}/预测结果.csv', index=False, encoding='utf-8')

metrics_df.to_csv(f'{RESULT_DIR}/模型性能指标.csv', index=False, encoding='utf-8')

feature_importance = pd.DataFrame({
    '特征名称': X_train.columns,
    '重要性': rf_model.feature_importances_
}).sort_values('重要性', ascending=False).head(10)  # 取Top10重要特征
feature_importance.to_csv(f'{RESULT_DIR}/Top10特征重要性.csv', index=False, encoding='utf-8')

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

axes[0].scatter(y_test, y_test_pred, alpha=0.6, color='#2E86AB')
axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='完美预测线')
axes[0].set_xlabel('真实房价', fontsize=12)
axes[0].set_ylabel('预测房价', fontsize=12)
axes[0].set_title(f'测试集：真实值 vs 预测值\n(R²={test_r2:.4f})', fontsize=13)
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].barh(range(len(feature_importance)), feature_importance['重要性'], color='#A23B72')
axes[1].set_yticks(range(len(feature_importance)))
axes[1].set_yticklabels(feature_importance['特征名称'], fontsize=10)
axes[1].set_xlabel('特征重要性', fontsize=12)
axes[1].set_title('Top10 影响房价的关键特征', fontsize=13)
axes[1].grid(alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig(f'{RESULT_DIR}/模型结果可视化.png', dpi=300, bbox_inches='tight')
plt.close()

# 7. 结果总结
print(f"  1. 模型R²得分：训练集{train_r2:.4f}，测试集{test_r2:.4f}")
print(f"  2. 拟合状态：{fit_status}")