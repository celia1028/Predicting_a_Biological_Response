from pathlib import Path
import pandas as pd
import numpy as np
from time import perf_counter

from sklearn.model_selection import train_test_split
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import log_loss
from catboost import CatBoostClassifier
ROOT = Path(__file__).resolve().parent

train = pd.read_csv(ROOT / "data" / "train.csv")
test = pd.read_csv(ROOT / "data" / "test.csv")

# 1. 看数据规模与部分内容
print("训练集形状：", train.shape)
print("测试集形状：", test.shape)
print("\n训练集前 3 行、前 6 列：")
print(train.iloc[:3, :6])

# 2. 分离输入特征与目标标签
X = train.drop(columns="Activity")
y = train["Activity"]

# 3. 检查标签分布和数据完整性
print("\n标签数量：")
print(y.value_counts())

print("\n标签比例：")
print(y.value_counts(normalize=True).round(4))

print("\n训练集缺失值总数：", X.isna().sum().sum())
print("测试集缺失值总数：", test.isna().sum().sum())
print("特征名称及顺序一致：", X.columns.equals(test.columns))
print("训练集重复特征行数：", X.duplicated().sum())

# 1. 固定训练集与验证集
X_train, X_valid, y_train, y_valid = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

print("\n用于训练：", X_train.shape)
print("用于验证：", X_valid.shape)

# 2. 简单参照：对所有验证样本都预测训练集的正类比例
constant_pred = np.full(len(y_valid), y_train.mean())
print(f"常数预测验证 LogLoss：{log_loss(y_valid, constant_pred):.6f}")

# 3. 训练 ExtraTrees
model = ExtraTreesClassifier(
    n_estimators=500,
    max_features="sqrt",
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1,
)

start = perf_counter()
model.fit(X_train, y_train)
elapsed = perf_counter() - start

# 4. 输出 Activity=1 的概率
train_pred = model.predict_proba(X_train)[:, 1]
valid_pred = model.predict_proba(X_valid)[:, 1]

print(f"ExtraTrees 训练 LogLoss：{log_loss(y_train, train_pred):.6f}")
print(f"ExtraTrees 验证 LogLoss：{log_loss(y_valid, valid_pred):.6f}")
print(f"训练耗时：{elapsed:.1f} 秒")

from sklearn.model_selection import StratifiedKFold

# 所有候选配置使用完全相同的五折划分
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
folds = list(cv.split(X, y))

# 原始基线 + 调整叶节点大小后的候选
configs = [
    ("sqrt_leaf2", "sqrt", 2),
    ("05_leaf1", 0.05, 1),
    ("05_leaf2", 0.05, 2),
    ("05_leaf4", 0.05, 4),
    ("05_leaf8", 0.05, 8),
]

cv_results = []
oof_predictions = {}

for name, max_features, min_leaf in configs:
    fold_losses = []
    oof = np.zeros(len(y))

    for fold_number, (train_idx, valid_idx) in enumerate(folds, start=1):
        candidate = ExtraTreesClassifier(
            n_estimators=500,
            max_features=max_features,
            min_samples_leaf=min_leaf,
            random_state=42,
            n_jobs=-1,
        )

        candidate.fit(X.iloc[train_idx], y.iloc[train_idx])

        pred = candidate.predict_proba(X.iloc[valid_idx])[:, 1]
        loss = log_loss(y.iloc[valid_idx], pred)

        fold_losses.append(loss)
        oof[valid_idx] = pred

        print(f"{name} | 第 {fold_number} 折：{loss:.6f}", flush=True)

    oof_predictions[name] = oof

    cv_results.append({
        "config": name,
        "cv_mean": np.mean(fold_losses),
        "cv_std": np.std(fold_losses),
        "oof_logloss": log_loss(y, oof),
    })

cv_comparison = pd.DataFrame(cv_results).sort_values("cv_mean")

print("\n五折交叉验证结果：")
print(cv_comparison.to_string(index=False))


cb_oof = np.zeros(len(y))
cb_test = np.zeros(len(test))
cb_fold_losses = []
cb_tree_counts = []

for fold_number, (train_idx, valid_idx) in enumerate(folds, start=1):
    print(f"\n开始 CatBoost 第 {fold_number} 折", flush=True)
    start = perf_counter()

    cb_model = CatBoostClassifier(
        iterations=2000,
        learning_rate=0.03,
        depth=6,
        l2_leaf_reg=5,
        loss_function="Logloss",
        eval_metric="Logloss",
        random_seed=42,
        thread_count=-1,
        allow_writing_files=False,
    )

    cb_model.fit(
        X.iloc[train_idx],
        y.iloc[train_idx],
        eval_set=(X.iloc[valid_idx], y.iloc[valid_idx]),
        early_stopping_rounds=150,
        use_best_model=True,
        verbose=200,
    )

    # 当前验证折的预测
    pred = cb_model.predict_proba(X.iloc[valid_idx])[:, 1]
    cb_oof[valid_idx] = pred

    # 五个模型对测试集的预测取平均，供后续提交使用
    cb_test += cb_model.predict_proba(test)[:, 1] / len(folds)

    loss = log_loss(y.iloc[valid_idx], pred)
    cb_fold_losses.append(loss)
    cb_tree_counts.append(cb_model.tree_count_)

    print(
        f"第 {fold_number} 折完成 | LogLoss={loss:.6f} | "
        f"保留树数={cb_model.tree_count_} | "
        f"耗时={perf_counter() - start:.1f}秒"
    )

cb_result = pd.DataFrame([{
    "config": "catboost_d6",
    "cv_mean": np.mean(cb_fold_losses),
    "cv_std": np.std(cb_fold_losses),
    "oof_logloss": log_loss(y, cb_oof),
}])

all_results = pd.concat(
    [cv_comparison, cb_result], ignore_index=True
).sort_values("cv_mean")

print("\n模型对比：")
print(all_results.to_string(index=False))

# 保存结果，后续融合时可以直接读取，避免重复训练
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

all_results.to_csv(RESULTS / "model_comparison.csv", index=False)

np.savez_compressed(
    RESULTS / "predictions.npz",
    y=y.to_numpy(),
    et_oof=oof_predictions["05_leaf2"],
    cb_oof=cb_oof,
    cb_test=cb_test,
    cb_tree_counts=np.array(cb_tree_counts),
)