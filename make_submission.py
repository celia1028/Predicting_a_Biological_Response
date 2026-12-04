from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent

train = pd.read_csv(ROOT / "data" / "train.csv")
test = pd.read_csv(ROOT / "data" / "test.csv")
submission = pd.read_csv(ROOT / "data" / "svm_benchmark.csv")

X = train.drop(columns="Activity")
y = train["Activity"]

with np.load(ROOT / "results" / "predictions.npz") as saved:
    cb_test = saved["cb_test"]
    saved_y = saved["y"]

# 检查数据和之前的实验是否对应
assert X.columns.equals(test.columns), "训练和测试特征未对齐"
assert np.array_equal(y.to_numpy(), saved_y), "训练标签或行顺序发生变化"
assert len(submission) == len(test) == len(cb_test), "预测行数不匹配"

# 与此前完全相同的五折划分
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
et_test = np.zeros(len(test))

for fold_number, (train_idx, _) in enumerate(cv.split(X, y), start=1):
    model = ExtraTreesClassifier(
        n_estimators=500,
        max_features=0.05,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(X.iloc[train_idx], y.iloc[train_idx])
    et_test += model.predict_proba(test)[:, 1] / cv.n_splits

    print(f"ExtraTrees 第 {fold_number} 折预测完成", flush=True)

# 使用已经选定的融合权重
final_pred = 0.75 * cb_test + 0.25 * et_test

assert np.isfinite(final_pred).all(), "预测存在 NaN 或无穷值"
assert ((final_pred >= 0) & (final_pred <= 1)).all(), "预测超出概率范围"

# 保留模板中的 MoleculeId，替换概率列
submission["PredictedProbability"] = final_pred

output_dir = ROOT / "submissions"
output_dir.mkdir(exist_ok=True)
output_path = output_dir / "submission_blend_v1.csv"

submission.to_csv(output_path, index=False)

# 保存两个模型的测试集预测，方便后续复用
np.savez_compressed(
    ROOT / "results" / "test_predictions.npz",
    et_test=et_test,
    cb_test=cb_test,
    blend_test=final_pred,
)

print("\n提交文件预览：")
print(submission.head())
print("提交文件形状：", submission.shape)
print("概率范围：", final_pred.min(), final_pred.max())
print("文件保存至：", output_path)