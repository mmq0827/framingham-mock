"""第 4 題：檢查 docs/index.html。

不匯入 q4_report.py，所有預期數值都由來源檔另外計算，再與網頁逐一比對。
任何一項不符就以非 0 結束。
執行方式：python src/q4_check.py
"""

import ast
import csv
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path

sys.dont_write_bytecode = True
根目錄 = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(根目錄 / "src"), str(根目錄)]

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score

import q1_report as q1
from model import build_model

網頁檔 = 根目錄 / "docs" / "index.html"
連結前綴 = "https://github.com/mmq0827/framingham-mock/blob/q4-report/"
標籤 = "q4-report"
說明項目 = ["由哪個程式產生", "怎麼看", "結論是什麼"]
結果欄 = "TenYearCHD"


class 節點:
    def __init__(self, 標籤名, 屬性, 父):
        self.tag, self.attr, self.父, self.子 = 標籤名, dict(屬性), 父, []

    def 走訪(self):
        for x in self.子:
            if isinstance(x, 節點):
                yield x
                yield from x.走訪()

    def 找(self, **條件):
        名 = 條件.pop("tag", None)
        return [n for n in self.走訪() if (名 is None or n.tag == 名)
                and all(n.attr.get(k) == v for k, v in 條件.items())]

    def 有(self, 屬性):
        return [n for n in self.走訪() if 屬性 in n.attr]

    def 文字(self, 略過數字=False):
        if self.tag in ("script", "style") or (略過數字 and "data-k" in self.attr):
            return ""
        return "".join(x if isinstance(x, str) else x.文字(略過數字) for x in self.子)


class 解析器(HTMLParser):
    空元素 = {"meta", "br", "img", "input", "link", "hr"}

    def __init__(self):
        super().__init__()
        self.根 = self.現 = 節點("root", {}, None)

    def handle_starttag(self, 名, 屬性):
        n = 節點(名, 屬性, self.現)
        self.現.子.append(n)
        if 名 not in self.空元素:
            self.現 = n

    def handle_startendtag(self, 名, 屬性):
        self.現.子.append(節點(名, 屬性, self.現))

    def handle_endtag(self, 名):
        if self.現.tag != 名:
            raise ValueError(f"HTML 標籤沒有正確關閉：{self.現.tag} / {名}")
        self.現 = self.現.父

    def handle_data(self, 文):
        self.現.子.append(文)


def 格式(值, f):
    if f == "s":
        return str(值)
    if f == "g":
        文 = f"{值:,.2f}"
        return 文.rstrip("0").rstrip(".")
    if f == "i":
        return f"{值:,.0f}"
    if f.endswith("p"):
        return f"{100 * 值:.{int(f[:-1])}f}%"
    return format(值, f"+.{f[1:]}f" if f[0] == "+" else f".{f}f")


def 雜湊(路徑, 統一換行=False):
    b = 路徑.read_bytes()
    return hashlib.sha256(b.replace(b"\r\n", b"\n") if 統一換行 else b).hexdigest()


def 讀列(路徑, **參數):
    with open(路徑, encoding="utf-8-sig", newline=None) as f:
        return list(csv.DictReader((x for x in f if not x.startswith("#")), **參數))


def 計算預期():
    """由來源檔計算每個識別碼的預期值。"""
    E = {}
    原路徑, 清路徑 = 根目錄 / "data/framingham.csv", 根目錄 / "QC/framingham_clean_v1.csv"
    原, 清 = 讀列(原路徑), 讀列(清路徑)
    欄 = list(原[0])
    E["sha"] = 雜湊(原路徑)
    for 時, 列 in (("before", 原), ("after", 清)):
        E[f"{時}.rows"], E[f"{時}.cols"] = len(列), len(列[0])
        E[f"{時}.complete"] = sum("NA" not in r.values() for r in 列)
        E[f"{時}.na"] = sum(v == "NA" for r in 列 for v in r.values())
    E["changed"] = sum(a[c] != b[c] for a, b in zip(原, 清, strict=True) for c in 欄)
    E["rows"], E["cols"], E["predictors"] = len(原), len(欄), len(欄) - 1
    E["complete"], E["na_total"] = E["before.complete"], E["before.na"]
    E["incomplete"] = E["rows"] - E["complete"]
    E["blank"] = sum(not v.strip() for r in 原 for v in r.values())
    for c in 欄:
        E[f"miss.{c}"] = sum(r[c] == "NA" for r in 原)
        E[f"missp.{c}"] = E[f"miss.{c}"] / len(原)
    for g in "01":
        E[f"group.{g}"] = sum(r[結果欄] == g for r in 原)

    # 可疑值筆數取自第 2 題的標記檔；合理範圍則直接逐格判斷
    標記 = 讀列(根目錄 / "QC/可疑值標記_v1.csv")
    for 規則, n in Counter(m["規則編號"] for m in 標記).items():
        E[f"rule.{規則}"] = n
    E["flag_rows"], E["flag_records"] = len(標記), len({m["資料列"] for m in 標記})
    E["priority"] = "、".join(m["原值"] for m in 標記 if "優先查證" in m["處理方式"])
    代碼 = {c: {str(k) for k in s["codes"]} | {"NA"} for c, s in q1.欄位.items() if "codes" in s}
    E["range_rules"] = len(q1.合理範圍) + 1
    E["range_hits"] = sum(
        r[c] != "NA" and not 低 <= float(r[c]) <= 高
        for r in 原 for c, (低, 高) in q1.合理範圍.items()
    ) + sum(any(r[c] not in s for c, s in 代碼.items()) for r in 原)

    # 分組分布
    for c in 欄:
        if c == 結果欄:
            continue
        s = q1.欄位[c]
        for g in "01":
            v = np.array([float(r[c]) for r in 原 if r[結果欄] == g and r[c] != "NA"])
            前 = f"hist.{c}"
            E[f"{前}.miss.{g}"] = sum(r[結果欄] == g and r[c] == "NA" for r in 原)
            E[f"{前}.mean.{g}"], E[f"{前}.med.{g}"] = v.mean(), np.median(v)
            筆 = ([(v == k).sum() for k in s["codes"]] if "codes" in s
                 else [((v >= a) & (v < b)).sum() for a, b in zip(s["edges"], s["edges"][1:])])
            for i, n in enumerate(筆):
                E[f"{前}.count.{g}.{i}"], E[f"{前}.pct.{g}.{i}"] = int(n), n / len(v)

    # autoresearch
    輪 = 讀列(next(根目錄.glob("autoresearch/loop-*/loop-results.tsv")), delimiter="\t")
    最佳 = None
    for r in 輪:
        i, a = r["iteration"], float(r["metric"])
        E[f"round.{i}.auc"] = a
        if 最佳 is not None:
            E[f"round.{i}.delta"] = a - 最佳
        if r["status"] in ("baseline", "keep"):
            最佳, E["locked_round"] = a, int(i)
    E["cv_auc"], E["base_auc"] = 最佳, float(輪[0]["metric"])
    E["cv_gain"] = E["cv_auc"] - E["base_auc"]
    E["n_rounds"] = len(輪) - 1
    E["n_keep"] = sum(r["status"] == "keep" for r in 輪)
    E["n_discard"] = sum(r["status"] == "discard" for r in 輪)

    # 正式 test 結果與各折分數
    正式 = json.loads((根目錄 / "results/final_test.json").read_text(encoding="utf-8"))
    E["test_auc"], E["ci_lo"], E["ci_hi"] = 正式["auc"], 正式["ci_95_lower"], 正式["ci_95_upper"]
    for k in ("train_n", "train_events", "test_n", "test_events"):
        E[k] = 正式[k]
    E["boot"] = int(re.search(r"n=(\d+)", 正式["ci_method"])[1])
    E["cv_test_gap"] = E["cv_auc"] - E["test_auc"]
    train, test = (pd.read_csv(根目錄 / f"data/split/{n}.csv") for n in ("train", "test"))
    X, y = train.drop(columns=結果欄), train[結果欄]
    折 = cross_val_score(build_model(), X, y, scoring="roc_auc",
                        cv=StratifiedKFold(5, shuffle=True, random_state=42))
    for i, a in enumerate(折, 1):
        E[f"fold.{i}"] = a
    E["n_folds"], E["fold_range"] = len(折), 折.max() - 折.min()

    # ROC：以排序累計自行計算，不使用 sklearn 的 roc_curve
    p = build_model().fit(X, y).predict_proba(test.drop(columns=結果欄))[:, 1]
    t = test[結果欄].to_numpy()
    門檻 = np.unique(p)[::-1]
    敏 = np.array([0, *((p[t == 1] >= h).mean() for h in 門檻)])
    偽 = np.array([0, *((p[t == 0] >= h).mean() for h in 門檻)])
    for k in range(10, 100, 10):
        E[f"roc.{k}"] = 敏[偽 <= k / 100 + 1e-12].max()
    return E, 輪, 正式, np.column_stack([偽, 敏])


def 檢查數字(根, E, 錯):
    節 = 根.有("data-k")
    for n in 節:
        k, f = n.attr["data-k"], n.attr["data-f"]
        if k not in E:
            錯(f"數字識別碼 {k} 沒有來源")
        elif n.文字() != 格式(E[k], f):
            錯(f"{k}：網頁 {n.文字()}，來源 {格式(E[k], f)}")
    提示 = 根.有("data-tip")
    for n in 提示:
        for 項 in n.attr["data-tk"].split():
            k, f = 項.rsplit(":", 1)
            if k not in E or not re.search(
                    rf"(?<![\d.,]){re.escape(格式(E[k], f))}(?!\d|[.,]\d)", n.attr["data-tip"]):
                錯(f"提示文字內的 {k} 與來源不符")
    # 沒有識別碼的文字中，不可出現三位以上小數，避免有手寫的分數
    for x in re.findall(r"\d*\.\d{3,}", 根.文字(略過數字=True)):
        錯(f"網頁有未標示來源的數字 {x}")
    用到 = {n.attr["data-k"] for n in 節}
    必要 = {k for k in E if k.startswith(("rule.", "round.", "roc.", "fold.", "before.", "after."))
          or k.startswith("hist.") and ".count." in k} | {"sha", "test_auc", "ci_lo", "ci_hi", "cv_auc", "changed"}
    必要 |= {f"miss.{c}" for c in q1.欄位 if E[f"miss.{c}"]}
    for k in sorted(必要 - 用到):
        錯(f"網頁缺少數字 {k}")
    return f"{len(節)} 處數字、{len(提示)} 個提示"


def 檢查圖形(根, E, 正式, 曲線, 錯):
    """確認圖形的長度與位置也符合數值，而不只是文字正確。"""
    數 = 0
    近 = lambda a, b, 差: abs(float(a) - b) <= 差
    for n in 根.有("data-bar"):
        數 += 1
        寬 = 100 * E[n.attr["data-bar"]] / float(n.attr["data-max"])
        if not 近(re.search(r"width:([\d.]+)%", n.attr["style"])[1], 寬, 0.001):
            錯(f"橫條 {n.attr['data-bar']} 的長度不符")
    for 圖 in 根.找(tag="svg"):
        for n in 圖.有("data-col"):
            數 += 1
            高 = float(圖.attr["data-plot"]) * E[n.attr["data-col"]] / float(圖.attr["data-top"])
            if not 近(n.attr["height"], 高, 0.01):
                錯(f"長條 {n.attr['data-col']} 的高度不符")
        if "data-axis" in 圖.attr:
            低, 高值, p0, p1 = (float(圖.attr[f"data-{k}"]) for k in ("lo", "hi", "p0", "p1"))
            位 = lambda k: p0 + (p1 - p0) * (E[k] - 低) / (高值 - 低)
            if (低, 高值) != (0.5, 1.0):
                錯("AUC 圖的刻度不是 0.5 到 1.0")
            for n in 圖.有("data-dot"):
                數 += 1
                if not 近(n.attr["c" + 圖.attr["data-axis"]], 位(n.attr["data-dot"]), 0.01):
                    錯(f"圓點 {n.attr['data-dot']} 的位置不符")
            for n in 圖.有("data-ci"):
                數 += 1
                a, b = n.attr["data-ci"].split()
                if not (近(n.attr["x1"], 位(a), 0.01) and 近(n.attr["x2"], 位(b), 0.01)):
                    錯("信賴區間線段的位置不符")
        for n in 圖.找(tag="polyline"):
            數 += 1
            x0, x1, y0, y1 = (float(圖.attr[f"data-{k}"]) for k in ("x0", "x1", "y0", "y1"))
            點 = np.array([[float(v) for v in q.split(",")] for q in n.attr["points"].split()])
            點 = np.column_stack([(點[:, 0] - x0) / (x1 - x0), (點[:, 1] - y0) / (y1 - y0)])
            面積 = np.trapezoid(點[:, 1], 點[:, 0])
            if not (近(面積, 正式["auc"], 1e-4)
                    and 近(np.trapezoid(曲線[:, 1], 曲線[:, 0]), 正式["auc"], 1e-9)):
                錯(f"ROC 曲線下面積 {面積:.6f} 與 test AUC 不符")
            # 面積相同不代表形狀相同，因此每個點也必須落在獨立計算的曲線上
            距離 = np.abs(點[:, None] - 曲線[None]).max(axis=2).min(axis=1)
            if 距離.max() > 1e-5 or np.abs(點[[0, -1]] - [[0, 0], [1, 1]]).max() > 1e-5:
                錯("ROC 曲線有點不在獨立計算的曲線上")
    return f"{數} 個圖形元素"


def 檢查說明(根, 錯):
    圖 = 根.找(tag="figure")
    if len(圖) != 7:
        錯(f"預期 7 張圖表，網頁有 {len(圖)} 張")
    散落 = [n for n in 根.找(tag="svg") if not any(n in list(f.走訪()) for f in 圖)]
    if 散落:
        錯("有圖形不在圖框內，缺少說明")
    for f in 圖:
        清單 = f.找(tag="dl")
        項 = [n for d in 清單 for n in d.子 if isinstance(n, 節點)]
        名 = [n.文字() for n in 項 if n.tag == "dt"]
        內 = [n.文字().strip() for n in 項 if n.tag == "dd"]
        if 名 != 說明項目 or len(內) != 3 or not all(len(x) >= 10 for x in 內):
            錯(f"{f.attr['id']} 的三項說明不完整")
    變項 = [n.attr["value"] for n in 根.找(tag="option")]
    if 變項 != [c for c in q1.欄位 if c != 結果欄]:
        錯("下拉選單的變項不完整")
    for c in 變項:
        if len(根.找(**{"data-var": c})) != 2:
            錯(f"變項 {c} 缺少圖形或結論")
    if [n.attr["id"] for n in 根.找(tag="section")] != ["ch1", "ch2", "ch3", "ch4"]:
        錯("章節不是四章")
    return f"{len(圖)} 張圖表、{len(變項)} 個變項、4 章"


def 檢查連結(根, 錯):
    def git(*參數):
        return subprocess.run(["git", *參數], cwd=根目錄, capture_output=True)

    有標籤 = git("rev-parse", "-q", "--verify", f"refs/tags/{標籤}").returncode == 0
    數 = 0
    for f in 根.找(tag="figure"):
        連結 = f.有("data-func")
        if not 連結:
            錯(f"{f.attr['id']} 沒有程式連結")
            continue
        for i, a in enumerate(連結):
            數 += 1
            m = re.fullmatch(re.escape(連結前綴) + r"([\w./-]+)#L(\d+)-L(\d+)", a.attr["href"])
            if not m:
                錯(f"連結格式不符：{a.attr['href']}")
                continue
            檔, 起, 訖 = m[1], int(m[2]), int(m[3])
            路徑 = 根目錄 / 檔
            if not 路徑.is_file():
                錯(f"連結的檔案不存在：{檔}")
                continue
            全文 = 路徑.read_text(encoding="utf-8")
            函式 = [n for n in ast.parse(全文).body if isinstance(n, ast.FunctionDef)
                  and (n.lineno, n.end_lineno) == (起, 訖)]
            if not 函式 or 函式[0].name != a.attr["data-func"]:
                錯(f"{檔} 第 {起}–{訖} 行不是函式 {a.attr['data-func']}")
                continue
            if a.文字() != f"{檔} 第 {起}–{訖} 行":
                錯(f"連結文字與網址不符：{a.文字()}")
            # 第一個連結必須是真正輸出這張圖的函式：內容要呼叫 圖框("這張圖的編號", ...)
            if i == 0 and not any(
                    isinstance(c, ast.Call) and getattr(c.func, "id", "") == "圖框"
                    and c.args and getattr(c.args[0], "value", None) == f.attr["id"]
                    for c in ast.walk(函式[0])):
                錯(f"{檔} 第 {起}–{訖} 行沒有產生 {f.attr['id']}")
            if 有標籤:
                舊 = git("show", f"{標籤}:{檔}").stdout.decode("utf-8", "replace")
                if 舊.splitlines()[起 - 1:訖] != 全文.splitlines()[起 - 1:訖]:
                    錯(f"tag {標籤} 內的 {檔} 第 {起}–{訖} 行與目前不同")
    return f"{數} 個程式連結；" + (f"已與 tag {標籤} 內容比對" if 有標籤 else f"tag {標籤} 尚未建立，只核對本機檔案")


def 檢查其他(根, 原文, 輪, 正式, 錯):
    if 雜湊(根目錄 / "docs/q1.html", True) != 雜湊(根目錄 / "reports/q1_描述性統計_v2.html", True):
        錯("docs/q1.html 與 reports/q1_描述性統計_v2.html 不同")
    if not 根.找(tag="a", href="q1.html"):
        錯("網頁沒有連到 q1.html")
    外部 = [n for n in 根.走訪() if "src" in n.attr or n.tag in ("link", "iframe", "img")]
    if 外部 or re.search(r"@import|url\(|fetch\(|XMLHttpRequest", 原文):
        錯("網頁需要載入外部資源")
    if 雜湊(根目錄 / "model.py", True) != 正式["model_sha256"]:
        錯("model.py 與正式評分時不同")
    頁首 = 根.找(tag="header")[0]
    for 名 in ("研究問題", "主要結論", "資料來源", "資料 SHA-256", "產生時間"):
        if 名 not in [n.文字() for n in 頁首.找(tag="dt")]:
            錯(f"頁首缺少{名}")
    if 根.找(id="summary")[0].文字().count("。") > 3:
        錯("主要結論超過三句")
    內文 = 根.文字()
    for 句 in ("不宜宣稱明顯變好", "對外應報告", "預測機率未校準", "不能當成個人風險",
              "單次切分", "沒有外部驗證", "不可用於臨床決策", "資料洩漏"):
        if 句 not in 內文:
            錯(f"缺少必要結論：{句}")
    提示 = [n.attr["data-tip"] for f in 根.找(id="fig-rounds") for n in f.有("data-tip")]
    for r, 文 in zip(輪, 提示, strict=True):
        改 = "基準模型" if r["status"] == "baseline" else r["description"].split("；理由：")[0]
        態 = {"baseline": "基準", "keep": "保留", "discard": "捨棄"}[r["status"]]
        if 改 not in 文 or f"（{態}）" not in 文:
            錯(f"第 {r['iteration']} 輪的提示與紀錄不符")
    return "頁首、必要結論、離線、q1.html、模型版本、各輪說明"


def 執行檢查(原文, 來源):
    """回傳 [(項目, 摘要, 錯誤清單)]。"""
    E, 輪, 正式, 曲線 = 來源
    p = 解析器()
    p.feed(原文)
    根, 結果 = p.根, []
    for 名, 函式, 參數 in (
        ("網頁數字與來源一致", 檢查數字, (根, E)),
        ("圖形的長度與位置正確", 檢查圖形, (根, E, 正式, 曲線)),
        ("每張圖表都有三項說明", 檢查說明, (根,)),
        ("連結的檔案與行號正確", 檢查連結, (根,)),
        ("其他內容", 檢查其他, (根, 原文, 輪, 正式)),
    ):
        錯誤 = []
        結果.append((名, 函式(*參數, 錯誤.append), 錯誤))
    return 結果


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    失敗 = 0
    for 名, 摘要, 錯誤 in 執行檢查(網頁檔.read_text(encoding="utf-8"), 計算預期()):
        print(f"{'未通過' if 錯誤 else '通過'}：{名}（{摘要}）")
        for x in 錯誤[:10]:
            print(f"  - {x}")
        失敗 += len(錯誤)
    if 失敗:
        sys.exit(f"共 {失敗} 項不符")
    print("q4 檢查全部通過")


if __name__ == "__main__":
    main()
