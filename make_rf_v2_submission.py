from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent

with np.load(ROOT / "results" / "rf_v2_predictions.npz") as saved:
    pred = saved["test_pred"]

submission = pd.read_csv(ROOT / "data" / "svm_benchmark.csv")

assert pred.shape == (len(submission),), "预测行数不匹配"
assert np.isfinite(pred).all(), "预测含有 NaN 或无穷值"
assert ((pred >= 0) & (pred <= 1)).all(), "预测超出概率范围"

submission["PredictedProbability"] = pred

output_path = ROOT / "submissions" / "submission_rf_v2.csv"
output_path.parent.mkdir(exist_ok=True)
submission.to_csv(output_path, index=False)

print(submission.head())
print("文件形状：", submission.shape)
print("保存位置：", output_path)