from pathlib import Path
import sys

project = Path(
    "/Users/celia/Documents/GitHub/Predicting_a_Biological_Response"
)

print("Python 版本：", sys.version)
print("解释器路径：", sys.executable)

print("\n项目文件：")
for path in sorted(project.iterdir()):
    if path.name != ".git":
        kind = "目录" if path.is_dir() else "文件"
        print(f"[{kind}] {path.name}")