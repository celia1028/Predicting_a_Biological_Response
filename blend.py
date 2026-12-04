from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

ROOT = Path(__file__).resolve().parent

with np.load(ROOT / "results" / "predictions.npz") as saved:
    y = saved["y"]
    et_oof = saved["et_oof"]
    cb_oof = saved["cb_oof"]

# 只比较几组简单权重
results = []

for cb_weight in [0.0, 0.25, 0.5, 0.75, 1.0]:
    et_weight = 1.0 - cb_weight
    blended_oof = cb_weight * cb_oof + et_weight * et_oof

    results.append({
        "catboost_weight": cb_weight,
        "extratrees_weight": et_weight,
        "oof_logloss": log_loss(y, blended_oof),
    })

comparison = pd.DataFrame(results).sort_values("oof_logloss")

print("融合结果：")
print(comparison.to_string(index=False))

# 同时检查官方示例的提交格式
sample_path = ROOT / "data" / "svm_benchmark.csv"

if sample_path.exists():
    sample = pd.read_csv(sample_path)
    print("\n提交示例形状：", sample.shape)
    print(sample.head(3))
else:
    print("\n未找到 svm_benchmark.csv，请查看 data 中的示例文件名。")