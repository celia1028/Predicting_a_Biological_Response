from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import StratifiedKFold, cross_val_predict

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

train = pd.read_csv(ROOT / "data" / "train.csv")
X = train.drop(columns="Activity")
y = train["Activity"]

with np.load(RESULTS / "rf_v2_predictions.npz") as saved:
    assert np.array_equal(y.to_numpy(), saved["y"])
    v2_oof = saved["oof"]

# 补生成 V1 的 OOF 预测，使用原来的参数与五折划分
v1_model = RandomForestClassifier(
    n_estimators=300,
    max_depth=24,
    min_samples_leaf=1,
    random_state=42,
    n_jobs=-1,
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

v1_oof = cross_val_predict(
    v1_model,
    X,
    y,
    cv=cv,
    method="predict_proba",
    n_jobs=1,
)[:, 1]

np.savez_compressed(
    RESULTS / "rf_v1_oof.npz",
    y=y.to_numpy(),
    oof=v1_oof,
)

predictions = {"RF_V1": v1_oof, "RF_V2 (sigmoid)": v2_oof}
metrics = []

fig, ax = plt.subplots(figsize=(6, 6))
ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")

for name, pred in predictions.items():
    fraction_positive, mean_prediction = calibration_curve(
        y, pred, n_bins=10, strategy="quantile"
    )

    ax.plot(mean_prediction, fraction_positive, "o-", label=name)

    metrics.append({
        "version": name,
        "oof_logloss": log_loss(y, pred),
        "brier_score": brier_score_loss(y, pred),
    })

ax.set(
    xlabel="Mean predicted probability",
    ylabel="Observed positive fraction",
    title="OOF calibration curves",
    xlim=(0, 1),
    ylim=(0, 1),
)
ax.set_aspect("equal", adjustable="box")
ax.grid(alpha=0.25)
ax.legend()
fig.tight_layout()

image_path = RESULTS / "rf_v1_v2_calibration.png"
fig.savefig(image_path, dpi=180)
plt.close(fig)

metrics = pd.DataFrame(metrics)
metrics.to_csv(RESULTS / "rf_calibration_metrics.csv", index=False)

print(metrics.to_string(index=False))
print("图片保存至：", image_path)