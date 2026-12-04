import json
from pathlib import Path
from time import perf_counter

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold

ROOT = Path(__file__).resolve().parent

train = pd.read_csv(ROOT / "data" / "train.csv")
X = train.drop(columns="Activity")
y = train["Activity"]

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1,
)

param_grid = {
    "max_depth": [8, 16, 24, None],
    "min_samples_leaf": [1, 2, 4, 8],
}

search = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    scoring="neg_log_loss",
    cv=cv,
    n_jobs=1,                 # 各组实验依次运行，森林内部并行
    return_train_score=True,
    refit=False,              # 本轮只比较参数
    error_score="raise",
    verbose=1,
)

start = perf_counter()
search.fit(X, y)

raw = search.cv_results_

comparison = pd.DataFrame({
    "max_depth": [str(p["max_depth"]) for p in raw["params"]],
    "min_samples_leaf": [p["min_samples_leaf"] for p in raw["params"]],
    "train_mean": -raw["mean_train_score"],
    "cv_mean": -raw["mean_test_score"],
    "cv_std": raw["std_test_score"],
}).sort_values("cv_mean")

print("\n验证 LogLoss 最低的前 6 组：")
print(comparison.head(6).to_string(index=False))

print("\n最佳参数：", search.best_params_)
print(f"最佳五折平均 LogLoss：{-search.best_score_:.6f}")
print(f"总耗时：{perf_counter() - start:.1f} 秒")

result_dir = ROOT / "results"
result_dir.mkdir(exist_ok=True)

comparison.to_csv(result_dir / "rf_v1_search.csv", index=False)

with open(
    result_dir / "rf_v1_best_params.json", "w", encoding="utf-8"
) as f:
    json.dump(search.best_params_, f, indent=2)