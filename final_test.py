"""最終評分：用全部 train.csv 訓練鎖定的模型，在 test.csv 計算一次 ROC AUC。

執行方式：
  python final_test.py            正式評分；結果檔已存在時拒絕執行
  python final_test.py --verify   重算並與原結果比對，不寫入任何檔案
"""

import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

sys.dont_write_bytecode = True

根目錄 = Path(__file__).resolve().parent
訓練檔 = 根目錄 / "data" / "split" / "train.csv"
測試檔 = 根目錄 / "data" / "split" / "test.csv"
結果相對路徑 = "results/final_test.json"
結果檔 = 根目錄 / 結果相對路徑
結果欄 = "TenYearCHD"
抽樣次數 = 2000
隨機種子 = 42
# 重算時本來就會不同的項目，只顯示、不比對
不比對 = {"executed_at", "git_commit"}


def 要求(條件, 訊息):
    if not 條件:
        sys.exit(f"拒絕執行：{訊息}")


def git(*參數):
    r = subprocess.run(["git", "-c", "core.quotepath=false", *參數], cwd=根目錄,
                       capture_output=True, text=True, encoding="utf-8")
    要求(r.returncode == 0, f"git 執行失敗：{r.stderr.strip()}")
    return r.stdout


def 檔案雜湊(路徑):
    """與 guard.py 相同，先把換行統一為 LF。"""
    return hashlib.sha256(路徑.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def 前置檢查(驗證模式):
    """在讀取 test 資料之前完成所有檢查。"""
    if 驗證模式:
        要求(結果檔.exists(), f"{結果相對路徑} 不存在，沒有可比對的結果")
    else:
        要求(not 結果檔.exists(), f"{結果相對路徑} 已存在；如需核對請加 --verify")

    變更 = git("status", "--porcelain", "--untracked-files=all").splitlines()
    if 驗證模式:
        # 剛產生、還沒 commit 的結果檔不算修改；已 commit 後被改動則仍會擋下
        變更 = [x for x in 變更 if x != f"?? {結果相對路徑}"]
    要求(not 變更, "工作區有未 commit 的修改：\n" + "\n".join(變更))

    r = subprocess.run([sys.executable, "guard.py"], cwd=根目錄, capture_output=True,
                       text=True, encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"})
    要求(r.returncode == 0, f"guard.py 未通過\n{r.stderr.strip()}")
    print("前置檢查通過：guard.py 通過，工作區沒有未 commit 的修改")


def 分層拔靴(y, 機率):
    """事件與非事件分開、放回抽樣，每次都維持原本的兩組筆數。"""
    import numpy as np
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(隨機種子)
    事件, 非事件 = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    分數 = np.empty(抽樣次數)
    for i in range(抽樣次數):
        索引 = np.concatenate([
            rng.choice(事件, len(事件), replace=True),
            rng.choice(非事件, len(非事件), replace=True)])
        分數[i] = roc_auc_score(y[索引], 機率[索引])
    return np.percentile(分數, [2.5, 97.5])


def 評分():
    import pandas as pd
    from sklearn.metrics import roc_auc_score

    from model import build_model

    train, test = pd.read_csv(訓練檔), pd.read_csv(測試檔)
    模型 = build_model().fit(train.drop(columns=結果欄), train[結果欄])
    機率 = 模型.predict_proba(test.drop(columns=結果欄))[:, 1]
    y = test[結果欄].to_numpy()
    下限, 上限 = 分層拔靴(y, 機率)
    return {
        "auc": float(roc_auc_score(y, 機率)),
        "ci_95_lower": float(下限),
        "ci_95_upper": float(上限),
        "ci_method": f"stratified bootstrap, n={抽樣次數}, seed={隨機種子}, percentile 2.5/97.5",
        "train_n": len(train),
        "train_events": int(train[結果欄].sum()),
        "test_n": len(test),
        "test_events": int(y.sum()),
        "executed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "model_sha256": 檔案雜湊(根目錄 / "model.py"),
        "train_sha256": 檔案雜湊(訓練檔),
        "test_sha256": 檔案雜湊(測試檔),
        "git_commit": git("rev-parse", "HEAD").strip(),
    }


def 相同(a, b):
    if isinstance(a, float) and isinstance(b, (int, float)):
        return abs(a - b) <= 1e-9
    return a == b


def 比對(原, 新):
    不同 = [k for k in sorted(set(原) | set(新)) if k not in 不比對
            and (k not in 原 or k not in 新 or not 相同(新[k], 原[k]))]
    for k in 不同:
        print(f"  {k}：原結果 {原.get(k)}，重算 {新.get(k)}")
    for k in sorted(不比對):
        print(f"參考（不比對）{k}：原結果 {原.get(k)}，本次 {新[k]}")
    if 不同:
        sys.exit("驗證失敗：重算結果與原結果不同，原檔未改動")
    print("驗證通過：重算結果與原結果相同，原檔未改動")


def main():
    for 串流 in (sys.stdout, sys.stderr):
        串流.reconfigure(encoding="utf-8")
    要求(sys.argv[1:] in ([], ["--verify"]), "只支援 --verify 參數")
    驗證模式 = sys.argv[1:] == ["--verify"]
    前置檢查(驗證模式)

    if 驗證模式:
        原 = json.loads(結果檔.read_text(encoding="utf-8"))
        比對(原, 評分())
        return

    結果 = 評分()
    結果檔.parent.mkdir(exist_ok=True)
    # "x" 模式：若檔案在執行期間出現，寧可報錯也不覆寫
    with open(結果檔, "x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(結果, ensure_ascii=False, indent=2) + "\n")
    print(f"test 筆數 {結果['test_n']}，事件 {結果['test_events']} 筆")
    print(f"AUC：{結果['auc']:.6f}"
          f"（95% CI {結果['ci_95_lower']:.6f}–{結果['ci_95_upper']:.6f}）")
    print(f"結果已寫入 {結果相對路徑}")


if __name__ == "__main__":
    main()
