from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.calibration import CalibratedClassifierCV
ROOT = Path(__file__).resolve().parent

train = pd.read_csv(ROOT / "data" / "train.csv")
test = pd.read_csv(ROOT / "data" / "test.csv")

X = train.drop(columns="Activity")
y = train["Activity"]

assert X.columns.equals(test.columns)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

oof = np.zeros(len(y))
test_pred = np.zeros(len(test))
train_losses = []
valid_losses = []

start = perf_counter()

for fold_number, (train_idx, valid_idx) in enumerate(cv.split(X, y), start=1):
    # V0：300 棵树，其余主要参数使用默认值
    # 使用 V1 选出的随机森林参数
    base_model = RandomForestClassifier(
        n_estimators=300,
        max_depth=24,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1,
    )

    # 在当前外层训练折内部完成概率校准
    model = CalibratedClassifierCV(
        estimator=base_model,
        method="sigmoid",
        cv=StratifiedKFold(
            n_splits=3,
            shuffle=True,
            random_state=42,
        ),
        ensemble=False,
        n_jobs=1,
    )

    model.fit(X.iloc[train_idx], y.iloc[train_idx])

    train_pred = model.predict_proba(X.iloc[train_idx])[:, 1]
    valid_pred = model.predict_proba(X.iloc[valid_idx])[:, 1]

    train_loss = log_loss(y.iloc[train_idx], train_pred)
    valid_loss = log_loss(y.iloc[valid_idx], valid_pred)

    train_losses.append(train_loss)
    valid_losses.append(valid_loss)

    oof[valid_idx] = valid_pred
    test_pred += model.predict_proba(test)[:, 1] / cv.n_splits

    print(
        f"第 {fold_number} 折 | "
        f"训练 LogLoss={train_loss:.6f} | "
        f"验证 LogLoss={valid_loss:.6f}",
        flush=True,
    )

summary = pd.DataFrame([{
    "version": "RF_V2",
    "train_mean": np.mean(train_losses),
    "cv_mean": np.mean(valid_losses),
    "cv_std": np.std(valid_losses),
    "oof_logloss": log_loss(y, oof),
}])

print("\nRF_V2 结果：")
print(summary.to_string(index=False))
print(f"总耗时：{perf_counter() - start:.1f} 秒")

result_dir = ROOT / "results"
result_dir.mkdir(exist_ok=True)

summary.to_csv(result_dir / "rf_v2_metrics.csv", index=False)

np.savez_compressed(
    result_dir / "rf_v2_predictions.npz",
    y=y.to_numpy(),
    oof=oof,
    test_pred=test_pred,
)