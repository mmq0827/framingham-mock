"""第 3 題：切分 train／test。

讀取 QC/framingham_clean_v1.csv，依 TenYearCHD 分層切出 20% test set。
以純文字讀寫每一格，因此數值寫法與 NA 都維持原樣；不補值。
執行方式：python src/q3_split.py
"""

import hashlib
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

根目錄 = Path(__file__).resolve().parent.parent
來源 = 根目錄 / "QC" / "framingham_clean_v1.csv"
輸出夾 = 根目錄 / "data" / "split"
預期雜湊 = "def05ef246f93025f0a76fe45b9b6146469eb504492f4a4eeaf1504cf2bff722"
結果欄 = "TenYearCHD"


def 要求(條件, 訊息):
    if not 條件:
        sys.exit(f"錯誤：{訊息}")


def 讀文字(路徑):
    return pd.read_csv(路徑, dtype=str, keep_default_na=False)


def 各列(df):
    return Counter(df.itertuples(index=False, name=None))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    雜湊 = hashlib.sha256(來源.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    要求(雜湊 == 預期雜湊, f"清理檔與第 2 題的版本不符：{雜湊}")

    全部 = 讀文字(來源)
    train, test = train_test_split(
        全部, test_size=0.2, stratify=全部[結果欄], random_state=42)

    輸出夾.mkdir(parents=True, exist_ok=True)
    for 名稱, 資料 in (("train", train), ("test", test)):
        資料.to_csv(輸出夾 / f"{名稱}.csv", index=False, lineterminator="\n")

    # 重新讀取磁碟上的檔案再檢查
    train, test = 讀文字(輸出夾 / "train.csv"), 讀文字(輸出夾 / "test.csv")
    要求(list(train) == list(test) == list(全部), "欄位名稱或順序改變")
    要求(各列(train) + 各列(test) == 各列(全部), "train 與 test 合併後和清理檔不同")
    要求(not 各列(train) & 各列(test), "train 與 test 有重複紀錄")

    for 名稱, 資料 in (("清理檔", 全部), ("train", train), ("test", test)):
        事件 = int((資料[結果欄] == "1").sum())
        print(f"{名稱}：{len(資料)} 筆，事件 {事件} 筆（{事件 / len(資料):.2%}），"
              f"NA {int((資料 == 'NA').sum().sum())} 格")


if __name__ == "__main__":
    main()
