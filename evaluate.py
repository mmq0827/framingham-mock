"""以 5 折分層交叉驗證計算 ROC AUC，只讀取 data/split/train.csv。

最後一行只輸出 5 折平均 AUC（小數 6 位）。
執行方式：python evaluate.py
"""

import sys
from pathlib import Path

# 不使用位元組碼快取，確保每次評估的都是目前的 model.py
sys.dont_write_bytecode = True

import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score

from model import build_model

訓練檔 = Path(__file__).resolve().parent / "data" / "split" / "train.csv"
結果欄 = "TenYearCHD"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    資料 = pd.read_csv(訓練檔)
    折 = StratifiedKFold(5, shuffle=True, random_state=42)
    分數 = cross_val_score(
        build_model(), 資料.drop(columns=結果欄), 資料[結果欄],
        cv=折, scoring="roc_auc", error_score="raise")
    for i, 值 in enumerate(分數, 1):
        print(f"第 {i} 折 AUC：{值:.6f}")
    print("5 折平均 AUC：")
    print(f"{分數.mean():.6f}")


if __name__ == "__main__":
    main()
