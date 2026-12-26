"""守門檢查：任一項不符就報錯，並以非 0 結束。

執行方式：python guard.py
首次準備：python guard.py --init（基準已存在時會拒絕覆寫）

test.csv 只用來計算檔案雜湊，不會解析內容，也不會計算任何分數。
"""

import ast
import hashlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

根目錄 = Path(__file__).resolve().parent
基準檔 = 根目錄 / "guard_hashes.json"
模型檔 = 根目錄 / "model.py"
訓練檔 = 根目錄 / "data" / "split" / "train.csv"
受保護 = ["evaluate.py", "data/split/train.csv", "data/split/test.csv"]
結果欄 = "TenYearCHD"

允許套件 = {"sklearn", "numpy", "pandas", "scipy", "math", "warnings"}
禁用模組 = ("sklearn.datasets", "scipy.io", "scipy.datasets", "numpy.lib", "pandas.io")
禁用名稱 = {
    "open", "exec", "eval", "compile", "input", "breakpoint", "__import__",
    "getattr", "globals", "locals", "vars",
}
禁用屬性 = {
    "open", "load", "loadtxt", "genfromtxt", "fromfile", "memmap", "open_memmap",
    "fromregex", "DataSource", "HDFStore", "ExcelFile", "datasets", "io",
    "loadmat", "ctypeslib", "f2py",
    "save", "savez", "savez_compressed", "savetxt", "savemat", "tofile", "dump",
    "to_csv", "to_pickle", "to_parquet", "to_json", "to_excel", "to_hdf",
    "to_feather", "to_html", "to_xml", "to_sql", "to_stata", "to_orc", "to_markdown",
}


class 檢查失敗(Exception):
    pass


def 要求(條件, 訊息):
    if not 條件:
        raise 檢查失敗(訊息)


def 計算雜湊(相對路徑):
    """先把換行統一為 LF，避免 Git 轉換換行造成誤判。"""
    內容 = (根目錄 / 相對路徑).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(內容).hexdigest()


def 建立基準():
    要求(not 基準檔.exists(), "guard_hashes.json 已存在，不可覆寫")
    基準檔.write_text(
        json.dumps({p: 計算雜湊(p) for p in 受保護}, indent=2) + "\n",
        encoding="utf-8", newline="\n")
    print("已建立 guard_hashes.json")


def 檢查雜湊():
    基準 = json.loads(基準檔.read_text(encoding="utf-8"))
    要求(set(基準) == set(受保護), "guard_hashes.json 的檔案清單不符")
    for p in 受保護:
        要求(計算雜湊(p) == 基準[p], f"{p} 的內容與準備時不同")


def 檢查原始碼():
    """靜態檢查 model.py：只允許建模套件，禁止讀寫檔案與提到 test。"""
    程式 = 模型檔.read_text(encoding="utf-8")
    要求("test" not in 程式.lower(), "model.py 提到 test")
    for 節點 in ast.walk(ast.parse(程式)):
        行 = getattr(節點, "lineno", "?")
        模組, 名稱 = [], []
        if isinstance(節點, ast.Import):
            模組 = [a.name for a in 節點.names]
        elif isinstance(節點, ast.ImportFrom):
            要求(節點.level == 0, f"model.py 第 {行} 行使用相對匯入")
            模組 = [節點.module] + [f"{節點.module}.{a.name}" for a in 節點.names]
            名稱 = [a.name for a in 節點.names]
        elif isinstance(節點, ast.Attribute):
            名稱 = [節點.attr]
        elif isinstance(節點, ast.Name):
            要求(節點.id not in 禁用名稱, f"model.py 第 {行} 行使用 {節點.id}")
        for m in 模組:
            要求(m.split(".")[0] in 允許套件, f"model.py 第 {行} 行匯入不允許的套件 {m}")
            要求(not any(m == b or m.startswith(b + ".") for b in 禁用模組),
                 f"model.py 第 {行} 行匯入不允許的模組 {m}")
        for n in 名稱:
            要求(n not in 禁用屬性 and not n.startswith(("read_", "fetch_", "load_", "__")),
                 f"model.py 第 {行} 行使用可能讀寫檔案的 {n}")


def 檢查模型():
    """實際建立並訓練兩次（只用 train.csv），確認尚未訓練、可執行且結果相同。"""
    import numpy as np
    import pandas as pd
    from sklearn.exceptions import NotFittedError
    from sklearn.pipeline import Pipeline
    from sklearn.utils.validation import check_is_fitted

    資料 = pd.read_csv(訓練檔)
    X, y = 資料.drop(columns=結果欄), 資料[結果欄]

    # 執行期防線：載入與訓練模型時，不可開啟任何資料檔（套件自帶的除外）
    監看 = {"開啟": True}
    資料副檔名 = (".csv", ".json", ".html", ".md", ".txt", ".pkl", ".joblib", ".npy", ".npz")

    def 攔截(事件, 參數):
        if 監看["開啟"] and 事件 == "open" and isinstance(參數[0], (str, bytes)):
            路徑 = 參數[0] if isinstance(參數[0], str) else 參數[0].decode(errors="replace")
            絕對 = Path(路徑).absolute()
            if "site-packages" not in 絕對.parts and 絕對.suffix.lower() in 資料副檔名:
                raise 檢查失敗(f"model.py 執行時嘗試開啟 {絕對.name}")

    sys.addaudithook(攔截)
    try:
        from model import build_model

        機率 = []
        for _ in range(2):
            模型 = build_model()
            要求(isinstance(模型, Pipeline), "build_model() 沒有回傳 sklearn Pipeline")
            try:
                check_is_fitted(模型)
            except NotFittedError:
                pass
            else:
                raise 檢查失敗("build_model() 回傳的模型已經訓練過")
            模型.fit(X, y)
            機率.append(模型.predict_proba(X)[:, 1])
    finally:
        監看["開啟"] = False
    要求(np.isfinite(機率[0]).all(), "模型輸出的機率含有無效值")
    要求(np.allclose(機率[0], 機率[1], rtol=0, atol=1e-9),
         "兩次建立並訓練的結果不同，請設定 random_state")


def main():
    for 串流 in (sys.stdout, sys.stderr):
        串流.reconfigure(encoding="utf-8")
    try:
        if sys.argv[1:] == ["--init"]:
            建立基準()
            return
        要求(not sys.argv[1:], "不支援的參數")
        for 名稱, 檢查 in (
            ("檔案雜湊與準備時相同", 檢查雜湊),
            ("model.py 沒有讀取檔案，也沒有提到 test", 檢查原始碼),
            ("build_model() 可建立且結果可重現", 檢查模型),
        ):
            檢查()
            print(f"通過：{名稱}")
    except Exception as 錯誤:
        print(f"未通過：{type(錯誤).__name__}：{錯誤}"
              if not isinstance(錯誤, 檢查失敗) else f"未通過：{錯誤}", file=sys.stderr)
        sys.exit(1)
    print("guard 全部通過")


if __name__ == "__main__":
    main()
