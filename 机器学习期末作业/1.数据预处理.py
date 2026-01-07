import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# 1. 初始化配置（关键：设置结果保存目录）
RESULT_DIR = 'result1_clean'
os.makedirs(RESULT_DIR, exist_ok=True)
print(f"结果将保存到: {os.path.abspath(RESULT_DIR)}")

# 2. 数据加载与基础探索
df = pd.read_excel('Real_estate_valuation.xlsx')  # 假设原始数据在当前运行目录
print(f"原始数据形状: {df.shape}")

# 3. 数据清洗
df_clean = df.copy()
df_clean.columns = [col.strip().replace(' ', '_').lower() for col in df_clean.columns]
if 'no' in df_clean.columns:
    df_clean = df_clean.drop('no', axis=1)
duplicate_mask = df_clean.drop('y_house_price_of_unit_area', axis=1).duplicated(keep=False)
if duplicate_mask.any():
    df_clean = df_clean.drop_duplicates(subset=df_clean.columns[:-1].tolist(), keep='first')
print(f"清洗后数据形状: {df_clean.shape}")

# 4. 特征工程
df_clean['transaction_year'] = df_clean['x1_transaction_date'].astype(int)
df_clean['transaction_month'] = ((df_clean['x1_transaction_date'] - df_clean['transaction_year']) * 12).round().astype(int) + 1
df_clean['transaction_month'] = df_clean['transaction_month'].clip(1, 12)
df_clean['transaction_quarter'] = ((df_clean['transaction_month'] - 1) // 3) + 1

df_clean['log_distance_to_mrt'] = np.log1p(df_clean['x3_distance_to_the_nearest_mrt_station'])

def haversine(lat1, lon1, lat2, lon2):
    R = 6371  # 地球半径(km)
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat, dlon = lat2-lat1, lon2-lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    return R * 2 * np.arcsin(np.sqrt(a))

df_clean['distance_to_center'] = df_clean.apply(
    lambda x: haversine(x['x5_latitude'], x['x6_longitude'], 25.04, 121.55), axis=1
)

df_clean['stores_per_age'] = df_clean['x4_number_of_convenience_stores'] / (df_clean['x2_house_age'] + 1)
df_clean['age_times_distance'] = df_clean['x2_house_age'] * df_clean['x3_distance_to_the_nearest_mrt_station']

kmeans = KMeans(n_clusters=min(5, len(df_clean)), random_state=42, n_init=10)
df_clean['location_cluster'] = kmeans.fit_predict(df_clean[['x5_latitude', 'x6_longitude']])

# 5. 特征编码
df_clean['stores_category'] = pd.cut(
    df_clean['x4_number_of_convenience_stores'],
    bins=[-1, 0, 3, 6, 10, np.inf],
    labels=['无', '少', '中等', '多', '很多']
)
df_clean['distance_category'] = pd.cut(
    df_clean['x3_distance_to_the_nearest_mrt_station'],
    bins=[0, 200, 500, 1000, np.inf],
    labels=['很近', '近', '中等', '远']
)

df_clean['location_cluster'] = 'cluster_' + df_clean['location_cluster'].astype(str)
df_encoded = pd.get_dummies(df_clean, columns=['stores_category', 'distance_category', 'location_cluster'], drop_first=False)

# 6. 特征标准化与数据分割
X = df_encoded.drop('y_house_price_of_unit_area', axis=1)
y = df_encoded['y_house_price_of_unit_area']

exclude_scaling = ['transaction_year', 'transaction_month', 'transaction_quarter', 'x4_number_of_convenience_stores'] + \
                 [col for col in X.columns if 'location_cluster_' in col]
scale_features = [col for col in X.select_dtypes(include=[np.number]).columns if col not in exclude_scaling]

# 标准化处理
scaler = StandardScaler()
X_scaled = X.copy()
if scale_features:
    X_scaled[scale_features] = scaler.fit_transform(X[scale_features])

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, shuffle=True
)

# 7. 结果保存
save_paths = {
    '完整预处理数据': f'{RESULT_DIR}/房地产预处理结果.csv',
    '训练集特征': f'{RESULT_DIR}/X_train.csv',
    '测试集特征': f'{RESULT_DIR}/X_test.csv',
    '训练集标签': f'{RESULT_DIR}/y_train.csv',
    '测试集标签': f'{RESULT_DIR}/y_test.csv'
}

# 保存数据
df_final = X_scaled.copy()
df_final['house_price'] = y.values
df_final.to_csv(save_paths['完整预处理数据'], index=False)
X_train.to_csv(save_paths['训练集特征'], index=False)
X_test.to_csv(save_paths['测试集特征'], index=False)
y_train.to_csv(save_paths['训练集标签'], index=False)
y_test.to_csv(save_paths['测试集标签'], index=False)

print(f"\n数据文件保存完成:")
for desc, path in save_paths.items():
    if os.path.exists(path):
        size = os.path.getsize(path) / 1024  # 转换为KB
        print(f"  - {desc}: {os.path.basename(path)} ({size:.2f} KB)")

fig, axes = plt.subplots(2, 3, figsize=(15, 10))

# 房价分布
axes[0, 0].hist(y, bins=20, edgecolor='black', alpha=0.7)
axes[0, 0].set_title('House Price Distribution')
axes[0, 0].set_xlabel('Price per Unit Area')
axes[0, 0].set_ylabel('Frequency')

if scale_features:
    feat = scale_features[0]
    axes[0, 1].hist(X[feat], bins=20, alpha=0.7, label='Original')
    axes[0, 1].hist(X_scaled[feat], bins=20, alpha=0.7, label='Standardized')
    axes[0, 1].set_title(f'{feat}\n(Original vs Standardized)')
    axes[0, 1].legend()

key_feats = ['x2_house_age', 'x3_distance_to_the_nearest_mrt_station', 'x4_number_of_convenience_stores', 'y_house_price_of_unit_area']
available_feats = [f for f in key_feats if f in df_clean.columns]
if available_feats:
    corr = df_clean[available_feats].corr()
    im = axes[0, 2].imshow(corr, cmap='coolwarm', vmin=-1, vmax=1)
    axes[0, 2].set_title('Feature Correlation')
    axes[0, 2].set_xticks(range(len(corr.columns)))
    axes[0, 2].set_xticklabels([f.replace('_', '\n') for f in corr.columns], rotation=0)
    axes[0, 2].set_yticklabels([f.replace('_', '\n') for f in corr.columns])
    # 添加相关系数值
    for i in range(len(corr.columns)):
        for j in range(len(corr.columns)):
            axes[0, 2].text(j, i, f'{corr.iloc[i,j]:.2f}', ha='center', va='center', fontsize=8)
    plt.colorbar(im, ax=axes[0, 2])

# 房价vs地铁距离
if 'x3_distance_to_the_nearest_mrt_station' in df_clean.columns:
    axes[1, 0].scatter(df_clean['x3_distance_to_the_nearest_mrt_station'], y, alpha=0.6)
    axes[1, 0].set_title('Price vs MRT Distance')
    axes[1, 0].set_xlabel('Distance to MRT')

# 房价vs便利店数量
if 'x4_number_of_convenience_stores' in df_clean.columns:
    axes[1, 1].scatter(df_clean['x4_number_of_convenience_stores'], y, alpha=0.6)
    axes[1, 1].set_title('Price vs Convenience Stores')
    axes[1, 1].set_xlabel('Number of Stores')

axes[1, 2].pie([len(X_train), len(X_test)], labels=['Train Set', 'Test Set'],
               autopct='%1.1f%%', startangle=90, colors=['#66b3ff', '#ffcc99'])
axes[1, 2].axis('equal')
axes[1, 2].set_title('Data Split Ratio')

plot_path = f'{RESULT_DIR}/预处理结果.png'
plt.tight_layout()
plt.savefig(plot_path, dpi=300, bbox_inches='tight')
plt.close()

if os.path.exists(plot_path):
    plot_size = os.path.getsize(plot_path) / 1024  # KB
    print(f"  - 可视化图表: {os.path.basename(plot_path)} ({plot_size:.2f} KB)")

# 8. 处理完成总结
print(f"\n=== 预处理完成 ===")
print(f"数据规模: 原始{df.shape} → 最终{df_final.shape}")
print(f"特征数量: 原始{len(df.columns)} → 最终{len(X_scaled.columns)}")
print(f"数据分割: 训练集{X_train.shape[0]}样本, 测试集{X_test.shape[0]}样本")
print(f"所有结果已保存至: {os.path.abspath(RESULT_DIR)}")