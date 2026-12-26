"""第 4 題：產生最終互動網頁報告 docs/index.html。

所有數字都讀自現有輸出，或由已鎖定的程式計算；不調整模型，也不覆寫任何結果。
每張圖由一個「圖_」開頭的函式產生，網頁上的行號由程式自動計算。
執行方式：python src/q4_report.py
"""

import ast
import csv
import html
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

sys.dont_write_bytecode = True
根目錄 = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(根目錄 / "src"), str(根目錄)]

import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

import evaluate
import final_test
import model
import q1_report as q1
import q2_clean as q2

輸出檔 = 根目錄 / "docs" / "index.html"
連結前綴 = "https://github.com/mmq0827/framingham-mock/blob/q4-report/"
結果欄 = "TenYearCHD"
組名 = ["未發生", "發生"]
V = {}  # 識別碼 -> 原始數值；網頁上的數字都由此取用


# ---------- 共用工具 ----------

def 要求(條件, 訊息):
    if not 條件:
        sys.exit(f"錯誤：{訊息}")


def 格式(值, f):
    """i 整數；1p／2p 百分比；g 最多兩位小數；數字為小數位數；+6 帶正負號；s 文字。"""
    if f == "s":
        return str(值)
    if f == "g":
        return q1.數字(值)
    if f == "i":
        return f"{值:,.0f}"
    if f.endswith("p"):
        return f"{值:.{f[:-1]}%}"
    return f"{值:+.{f[1:]}f}" if f[0] == "+" else f"{值:.{f}f}"


def N(鍵, f):
    """輸出帶有識別碼的數字，供 q4_check.py 與來源逐一比對。"""
    return f'<span data-k="{鍵}" data-f="{f}">{html.escape(格式(V[鍵], f))}</span>'


def 提示(文字, *鍵):
    """圖形的滑鼠／觸控提示；鍵為 (識別碼, 格式)，檢查時會核對提示內的數字。"""
    來源 = " ".join(f"{k}:{f}" for k, f in 鍵)
    return f'tabindex="0" role="img" data-tip="{html.escape(文字)}" aria-label="{html.escape(文字)}" data-tk="{來源}"'


def 表(標題, 列):
    頭 = "".join(f"<th>{h}</th>" for h in 標題)
    身 = "".join("<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>" for r in 列)
    return f'<div class="scroll"><table><thead><tr>{頭}</tr></thead><tbody>{身}</tbody></table></div>'


def 資料表(標題, 列):
    return f"<details><summary>查看圖表資料</summary>{表(標題, 列)}</details>"


def 程式連結(函式, 用途):
    """由語法樹找出函式的起訖行，組成固定 tag 的 GitHub 連結。"""
    路徑 = Path(函式.__code__.co_filename).resolve()
    樹 = ast.parse(路徑.read_text(encoding="utf-8"))
    節點 = next(n for n in 樹.body
              if isinstance(n, ast.FunctionDef) and n.name == 函式.__name__)
    相對 = 路徑.relative_to(根目錄).as_posix()
    return (f'<li>{用途}：<a data-func="{節點.name}" '
            f'href="{連結前綴}{相對}#L{節點.lineno}-L{節點.end_lineno}">'
            f"{相對} 第 {節點.lineno}–{節點.end_lineno} 行</a>（{節點.name}）</li>")


def 圖框(編號, 標題, 內容, 怎麼看, 結論, 繪圖, *計算):
    連結 = 程式連結(繪圖, "繪圖") + "".join(
        程式連結(f, "繪圖" if f is 分組直方圖 else "資料計算") for f in 計算)
    return f"""<figure id="{編號}"><h3>{標題}</h3>{內容}
<figcaption><dl class="notes">
<dt>由哪個程式產生</dt><dd><ul>{連結}</ul></dd>
<dt>怎麼看</dt><dd>{怎麼看}</dd>
<dt>結論是什麼</dt><dd>{結論}</dd>
</dl></figcaption></figure>
"""


def 橫條(列, 最大):
    """列為 (名稱, 識別碼, 格式, 提示文字)。用 HTML 繪製，窄螢幕也能維持字級。"""
    return '<div class="bars">' + "".join(
        f'<div class="row" {提示(tip, (鍵, f))}><span class="name">{html.escape(名)}</span>'
        f'<span class="track"><span class="b" data-bar="{鍵}" data-max="{最大}" '
        f'style="width:{100 * V[鍵] / 最大:.4f}%"></span></span>{N(鍵, f)}</div>'
        for 名, 鍵, f, tip in 列) + "</div>"


def SVG(寬, 高, 名稱, 內容, 屬性=""):
    return (f'<svg viewBox="0 0 {寬} {高}" role="group" aria-label="{html.escape(名稱)}" '
            f"{屬性}>{內容}</svg>")


def 線(x1, y1, x2, y2, 類="grid"):
    return f'<line class="{類}" x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}"/>'


def 字(x, y, 文字, 錨="middle", 類=""):
    return f'<text class="{類}" x="{x:.1f}" y="{y:.1f}" text-anchor="{錨}">{文字}</text>'


# ---------- 讀取與計算 ----------

def 收集資料():
    d, V["sha"], 缺值 = q1.讀取資料()
    V["rows"], V["cols"] = d.shape
    V["predictors"] = d.shape[1] - 1
    V["na_total"], V["blank"] = 缺值["na"], 缺值["blank"]
    V["complete"] = int(d.notna().all(axis=1).sum())
    V["incomplete"] = V["rows"] - V["complete"]
    for c in d.columns:
        V[f"miss.{c}"] = int(d[c].isna().sum())
        V[f"missp.{c}"] = V[f"miss.{c}"] / len(d)
    V["miss_cols"] = sum(V[f"miss.{c}"] > 0 for c in d.columns)
    for g in (0, 1):
        V[f"group.{g}"] = int((d[結果欄] == g).sum())

    規則 = q1.建立規則(d)
    for r in 規則:
        V[f"rule.{r['id']}"] = int(r["mask"].sum())
    V["range_rules"] = sum(r["id"][0] == "R" for r in 規則)
    V["range_hits"] = sum(V[f"rule.{r['id']}"] for r in 規則 if r["id"][0] == "R")

    直方 = q1.圖表資料(d)
    for c, h in 直方.items():
        for g in (0, 1):
            for k in ("n", "miss", "mean", "med"):
                V[f"hist.{c}.{k}.{g}"] = h["stats"][g][k]
            for i, n in enumerate(h["counts"][g]):
                V[f"hist.{c}.count.{g}.{i}"] = n
                V[f"hist.{c}.pct.{g}.{i}"] = n / h["stats"][g]["n"]

    # 清理前後：重新讀取兩個檔案計算，並與修改明細核對
    前標題, 前列 = q2.解析文字(q1.資料路徑.read_bytes())
    後標題, 後列 = q2.解析文字(q2.清理檔.read_bytes())
    for 時, 標題, 列 in (("before", 前標題, 前列), ("after", 後標題, 後列)):
        s = q2.統計(標題, 列)
        for k, 名 in (("rows", "列數"), ("cols", "欄數"), ("complete", "完整列數"), ("na", "缺值總數")):
            V[f"{時}.{k}"] = s[名]
    V["changed"] = len(q2.逐格比對(前標題, 前列, 後列))
    with open(q2.明細檔, encoding="utf-8-sig", newline="") as f:
        要求(len(list(csv.DictReader(f))) == V["changed"], "修改格數與逐格修改明細不符")
    with open(q2.標記檔, encoding="utf-8-sig", newline="") as f:
        標記 = list(csv.DictReader(f))
    V["flag_rows"] = len(標記)
    V["flag_records"] = len({m["資料列"] for m in 標記})
    V["priority"] = "、".join(m["原值"] for m in 標記 if m["處理方式"] == q2.優先查證)

    # autoresearch 各輪結果
    紀錄 = list(根目錄.glob("autoresearch/loop-*/loop-results.tsv"))
    要求(len(紀錄) == 1, f"預期 1 份 autoresearch 紀錄，找到 {len(紀錄)} 份")
    with open(紀錄[0], encoding="utf-8", newline="") as f:
        輪 = list(csv.DictReader((x for x in f if not x.startswith("#")), delimiter="\t"))
    for r in 輪:
        i = r["iteration"]
        V[f"round.{i}.auc"], V[f"round.{i}.delta"] = float(r["metric"]), float(r["delta"])
        r["改動"], _, r["理由"] = r["description"].partition("；理由：")
    輪[0]["改動"], 輪[0]["理由"] = "基準模型", "作為比較的起點"
    V["n_rounds"] = len(輪) - 1
    V["n_keep"] = sum(r["status"] == "keep" for r in 輪)
    V["n_discard"] = sum(r["status"] == "discard" for r in 輪)
    鎖定 = [r for r in 輪 if r["status"] == "keep"][-1]
    V["locked_round"] = int(鎖定["iteration"])
    V["cv_auc"] = V[f"round.{V['locked_round']}.auc"]
    V["base_auc"] = V["round.0.auc"]
    V["cv_gain"] = V["cv_auc"] - V["base_auc"]

    # 鎖定模型的各折分數：直接執行 evaluate.py
    r = subprocess.run([sys.executable, "evaluate.py"], cwd=根目錄, capture_output=True,
                       text=True, encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"})
    要求(r.returncode == 0, f"evaluate.py 執行失敗\n{r.stderr}")
    折 = [float(x) for x in re.findall(r"^第 \d+ 折 AUC：([\d.]+)", r.stdout, re.M)]
    要求(abs(float(r.stdout.split()[-1]) - V["cv_auc"]) < 1e-9, "evaluate.py 的平均 AUC 與紀錄不符")
    for i, a in enumerate(折, 1):
        V[f"fold.{i}"] = a
    V["n_folds"], V["fold_range"] = len(折), max(折) - min(折)

    收集ROC()
    確認結論前提(輪)
    return 規則, 直方, 輪


def 收集ROC():
    """只用已鎖定的模型重算 test 預測，且 AUC 必須與正式結果相同。"""
    正式 = json.loads(final_test.結果檔.read_text(encoding="utf-8"))
    for 鍵, 路徑 in (("model_sha256", 根目錄 / "model.py"),
                   ("train_sha256", final_test.訓練檔), ("test_sha256", final_test.測試檔)):
        要求(final_test.檔案雜湊(路徑) == 正式[鍵], f"{路徑.name} 與正式評分時的版本不同")
    train, test = pd.read_csv(final_test.訓練檔), pd.read_csv(final_test.測試檔)
    鎖定模型 = model.build_model().fit(train.drop(columns=結果欄), train[結果欄])
    機率 = 鎖定模型.predict_proba(test.drop(columns=結果欄))[:, 1]
    要求(abs(roc_auc_score(test[結果欄], 機率) - 正式["auc"]) < 1e-9,
         "重算的 test AUC 與 results/final_test.json 不同")
    fpr, tpr, _ = roc_curve(test[結果欄], 機率)
    V["roc"] = list(zip(fpr.tolist(), tpr.tolist()))
    for p in range(10, 100, 10):
        V[f"roc.{p}"] = float(tpr[fpr <= p / 100 + 1e-12].max())
    V["test_auc"] = 正式["auc"]
    V["ci_lo"], V["ci_hi"] = 正式["ci_95_lower"], 正式["ci_95_upper"]
    V["train_n"], V["train_events"] = 正式["train_n"], 正式["train_events"]
    V["test_n"], V["test_events"] = 正式["test_n"], 正式["test_events"]
    V["boot"] = final_test.抽樣次數
    V["cv_test_gap"] = V["cv_auc"] - V["test_auc"]


def 確認結論前提(輪):
    """網頁上的結論文字只在這些條件成立時才正確；資料若改變就停止，不輸出過時的結論。"""
    要求(0 < V["cv_gain"] < 0.005, "CV 進步幅度已不是「微小進步」")
    要求(0.6 <= V["test_auc"] < 0.8, "test AUC 已不屬於「中等」")
    要求(V["cv_test_gap"] > 0 and V["ci_lo"] <= V["cv_auc"] <= V["ci_hi"],
         "CV 與 test 的關係已改變")
    要求(V["cv_auc"] == max(float(r["metric"]) for r in 輪), "鎖定的不是 CV 最高的一輪")
    要求(V["changed"] == 0 and V["range_hits"] == 0 and V["blank"] == 0, "資料清理的結論已改變")
    要求(all(V[f"before.{k}"] == V[f"after.{k}"] for k in ("rows", "cols", "complete", "na")),
         "清理前後的統計不同")


# ---------- 圖表：每張圖一個函式 ----------

def 圖_缺值():
    欄 = sorted((c for c in q1.欄位 if V[f"miss.{c}"]), key=lambda c: -V[f"miss.{c}"])
    列 = [(f"{c} {q1.欄位[c]['label']}", f"miss.{c}", "i",
          f"{c}：缺 {格式(V[f'miss.{c}'], 'i')} 筆") for c in 欄]
    內容 = 橫條(列, V[f"miss.{欄[0]}"]) + 資料表(
        ["欄位", "缺值筆數", "占全部筆數"],
        [[f"{c} {q1.欄位[c]['label']}", N(f"miss.{c}", "i"), N(f"missp.{c}", "2p")] for c in 欄])
    return 圖框(
        "fig-missing", "圖 1-1　各欄缺值筆數", 內容,
        "橫條越長，缺值越多。只列出有缺值的欄位，其餘欄位都沒有缺值。",
        f"{欄[0]} 缺最多，共 {N(f'miss.{欄[0]}', 'i')} 筆（{N(f'missp.{欄[0]}', '2p')}）。"
        f"若直接刪除不完整的資料，會少掉 {N('incomplete', 'i')} 筆。",
        圖_缺值, 收集資料)


def 圖_可疑值(規則):
    def 組(字首):
        有 = [r for r in 規則 if r["id"][0] == 字首 and V[f"rule.{r['id']}"]]
        return [(f"{r['id']} {r['cond']}", f"rule.{r['id']}", "i",
                 f"{r['id']}：{格式(V[f'rule.' + r['id']], 'i')} 筆\n{r['why']}") for r in 有]
    少見, 矛盾 = 組("E"), 組("D")
    最大 = max(V[x[1]] for x in 少見 + 矛盾)
    無 = "、".join(r["id"] for r in 規則 if r["id"][0] in "ED" and not V[f"rule.{r['id']}"])
    說明 = {r["id"]: r for r in 規則}
    內容 = (f"<h4>少見但可能是真的</h4>{橫條(少見, 最大)}<h4>欄位之間不一致</h4>{橫條(矛盾, 最大)}"
          + 資料表(["規則", "條件", "筆數", "理由"],
                [[k, html.escape(說明[k]["cond"]), N(f"rule.{k}", "i"), html.escape(說明[k]["why"])]
                 for k in (x[1][5:] for x in 少見 + 矛盾)]))
    return 圖框(
        "fig-suspicious", "圖 1-2　可疑值規則與筆數", 內容,
        "每條橫條是一條檢查規則。滑鼠移上去或點一下可看理由。同一筆資料可能符合多條規則，筆數不能相加。"
        f"沒有任何紀錄符合的規則（{無}）不列出。",
        f"{N('range_rules', 'i')} 條「超出合理範圍」規則共 {N('range_hits', 'i')} 筆符合，"
        "所以沒有明顯的輸入錯誤。筆數最多的 D06 是「有高血壓註記但沒服藥」，"
        "較可能是欄位定義文件不完整（未驗證），不代表這些紀錄都有錯。",
        圖_可疑值, q1.建立規則)


def 分組直方圖(c, h):
    """單一變項的分組長條圖；長條高度為各組內百分比。"""
    寬, 高, 左, 右, 上, 下 = 480, 306, 40, 462, 12, 256
    n = len(h["bins"])
    最大 = max(V[f"hist.{c}.pct.{g}.{i}"] for g in (0, 1) for i in range(n))
    步 = next(s for s in (0.02, 0.05, 0.1, 0.2, 0.25) if 最大 / s <= 5)
    頂 = 步 * -(-最大 // 步)
    y = lambda p: 下 - (下 - 上) * p / 頂
    格 = "".join(線(左, y(k * 步), 右, y(k * 步), "grid" if k else "axis")
                + 字(左 - 6, y(k * 步) + 4, f"{k * 步:.0%}", "end")
                for k in range(round(頂 / 步) + 1))
    帶 = (右 - 左) / n
    棒 = min(24, (帶 - 3) / 2 - 1)
    圖 = []
    for i, 名 in enumerate(h["bins"]):
        中 = 左 + 帶 * (i + 0.5)
        for g in (0, 1):
            p = V[f"hist.{c}.pct.{g}.{i}"]
            圖.append(f'<rect class="g{g}" data-col="hist.{c}.pct.{g}.{i}" '
                     f'x="{中 + (1 if g else -1 - 棒):.2f}" y="{y(p):.3f}" '
                     f'width="{棒:.2f}" height="{下 - y(p):.3f}" rx="{min(2, 棒 / 3):.1f}"/>')
        文 = f"{名} {h['unit']}".strip() + "".join(
            f"\n{組名[g]}：{格式(V[f'hist.{c}.pct.{g}.{i}'], '1p')}"
            f"（{格式(V[f'hist.{c}.count.{g}.{i}'], 'i')} 筆）" for g in (0, 1))
        鍵 = [(f"hist.{c}.{k}.{g}.{i}", f) for g in (0, 1) for k, f in (("pct", "1p"), ("count", "i"))]
        圖.append(f'<rect class="hit" x="{中 - 帶 / 2:.2f}" y="{上}" width="{帶:.2f}" '
                 f'height="{下 - 上}" {提示(文, *鍵)}/>')
    if h["type"] == "cat" or n <= 8 and "–<" not in h["bins"][0]:
        軸 = "".join(字(左 + 帶 * (i + 0.5), 下 + 18, html.escape(b), 類="small")
                    for i, b in enumerate(h["bins"]))
    else:  # 連續變項只標區間邊界，每隔幾格標一次
        切 = q1.欄位[c]["edges"]
        隔 = -(-len(切) // 9)
        軸 = "".join(字(左 + 帶 * i, 下 + 18, str(切[i])) for i in range(0, len(切), 隔))
    單位 = f"（{h['unit']}）" if h["unit"] else ""
    return SVG(寬, 高, f"{h['label']}依十年冠心病分組",
               格 + "".join(圖) + 軸 + 字((左 + 右) / 2, 高 - 6, f"{h['label']}{單位}"),
               f'data-top="{頂:.6f}" data-plot="{下 - 上}"')


def 分組結論(c, h):
    if h["type"] == "num":
        a, b = (h["stats"][g]["med"] for g in (0, 1))
        比 = "兩組相同" if a == b else "發生組較高" if b > a else "發生組較低"
        return (f"{h['label']}的中位數：發生組 {N(f'hist.{c}.med.1', 'g')}，"
                f"未發生組 {N(f'hist.{c}.med.0', 'g')}（{比}）；"
                f"平均：發生組 {N(f'hist.{c}.mean.1', 'g')}，未發生組 {N(f'hist.{c}.mean.0', 'g')}。")
    i = max(range(len(h["bins"])),
            key=lambda i: (abs(V[f"hist.{c}.pct.1.{i}"] - V[f"hist.{c}.pct.0.{i}"]).__round__(9), i))
    return (f"{h['label']}為「{html.escape(h['bins'][i])}」的比例：發生組 {N(f'hist.{c}.pct.1.{i}', '1p')}，"
            f"未發生組 {N(f'hist.{c}.pct.0.{i}', '1p')}。")


def 圖_分組分布(直方):
    預設 = "sysBP"
    選項 = "".join(f'<option value="{c}"{" selected" if c == 預設 else ""}>{h["label"]}（{c}）</option>'
                 for c, h in 直方.items())
    隱 = lambda c: "" if c == 預設 else " hidden"
    面板 = "".join(
        f'<div class="variant" data-var="{c}"{隱(c)}>{分組直方圖(c, h)}'
        + 資料表([h["label"], "未發生 筆數", "未發生 %", "發生 筆數", "發生 %"],
              [[html.escape(b)] + [N(f"hist.{c}.{k}.{g}.{i}", f)
                                   for g in (0, 1) for k, f in (("count", "i"), ("pct", "1p"))]
               for i, b in enumerate(h["bins"])]
              + [["缺值", N(f"hist.{c}.miss.0", "i"), "—", N(f"hist.{c}.miss.1", "i"), "—"]])
        + "</div>" for c, h in 直方.items())
    內容 = (f'<p><label for="var">選擇變項</label> <select id="var">{選項}</select></p>'
          '<p class="legend"><i class="k0"></i>未發生　<i class="k1"></i>發生</p>' + 面板)
    結論 = "".join(f'<span class="variant" data-var="{c}"{隱(c)}>{分組結論(c, h)}</span>'
                 for c, h in 直方.items())
    return 圖框(
        "fig-groups", "圖 1-3　依十年冠心病（TenYearCHD）分組的分布", 內容,
        f"用下拉選單切換變項。未發生 {N('group.0', 'i')} 筆、發生 {N('group.1', 'i')} 筆，人數差很多，"
        "所以縱軸用各組內的百分比。橘色比藍色高的區間，代表在發生組較常見。每個變項的縱軸刻度不同。",
        結論 + "這只是描述兩組的差異，沒有做統計檢定，也不代表因果。",
        圖_分組分布, 分組直方圖, q1.圖表資料)


def 圖_清理比較():
    內容 = []
    項目 = [("rows", "資料列數"), ("complete", "完整列數"), ("na", "缺值格數")]
    for k, 名 in 項目:
        最大 = V["before.rows"]
        內容.append(f"<h4>{名}</h4>" + 橫條(
            [(時名, f"{時}.{k}", "i", f"{時名}{名}：{格式(V[f'{時}.{k}'], 'i')}")
             for 時, 時名 in (("before", "清理前"), ("after", "清理後"))], 最大))
    表格 = 資料表(["項目", "清理前", "清理後"],
              [[名, N(f"before.{k}", "i"), N(f"after.{k}", "i")]
               for k, 名 in [*項目, ("cols", "欄數")]])
    return 圖框(
        "fig-cleaning", "圖 2-1　清理前後比較",
        f'<p class="stat"><b>{N("changed", "i")}</b> 格被修改</p>' + "".join(內容) + 表格,
        "每組上下兩條分別是清理前與清理後，長度相同代表沒有改變。三組使用相同的刻度。",
        f"清理前後完全一致：{N('after.rows', 'i')} 列、完整列 {N('after.complete', 'i')} 筆、"
        f"缺值 {N('after.na', 'i')} 格，修改 {N('changed', 'i')} 格。唯一的改變是換行字元統一為 LF。",
        圖_清理比較, q2.統計, q2.逐格比對)


def 圖_各輪結果(輪):
    寬, 高, 左, 右, 上, 下 = 480, 330, 44, 472, 16, 262
    低, 高值 = 0.5, 1.0
    y = lambda a: 下 - (下 - 上) * (a - 低) / (高值 - 低)
    格 = "".join(線(左, y(a), 右, y(a), "axis" if a == 低 else "grid")
                + 字(左 - 6, y(a) + 4, f"{a:.1f}", "end") for a in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0))
    帶 = (右 - 左) / len(輪)
    狀態 = {"baseline": "基準", "keep": "保留", "discard": "捨棄"}
    圖 = []
    for j, r in enumerate(輪):
        i, x = r["iteration"], 左 + 帶 * (j + 0.5)
        a = V[f"round.{i}.auc"]
        名 = f"第 {i} 輪"
        文 = (f"{名}（{狀態[r['status']]}）\nCV AUC：{格式(a, '6')}\n改了什麼：{r['改動']}\n理由：{r['理由']}")
        圖 += [
            f'<circle class="pt {r["status"]}" data-dot="round.{i}.auc" cx="{x:.2f}" cy="{y(a):.3f}" r="6"/>',
            f'<text class="val" x="{x:.1f}" y="{y(a) - 14:.1f}" text-anchor="middle" '
            f'data-k="round.{i}.auc" data-f="4">{格式(a, "4")}</text>',
            字(x, 下 + 20, 名), 字(x, 下 + 38, 狀態[r["status"]], 類="strong" if r["status"] == "keep" else ""),
            f'<rect class="hit" x="{x - 帶 / 2:.2f}" y="{上}" width="{帶:.2f}" height="{下 - 上 + 44}" '
            f'{提示(文, (f"round.{i}.auc", "6"))}/>']
    圖形 = SVG(寬, 高, "各輪 CV 平均 AUC", 格 + "".join(圖) + 字((左 + 右) / 2, 高 - 6, "縱軸：CV 平均 AUC，0.5 代表隨機猜測"),
             f'data-lo="{低}" data-hi="{高值}" data-p0="{下}" data-p1="{上}" data-axis="y"')
    表格 = 資料表(["輪次", "改了什麼", "理由", "CV AUC", "與當時最佳相差", "決定"],
              [["基準" if r["iteration"] == "0" else f"第 {r['iteration']} 輪", html.escape(r["改動"]),
                html.escape(r["理由"]), N(f"round.{r['iteration']}.auc", "6"),
                "—" if r["iteration"] == "0" else N(f"round.{r['iteration']}.delta", "+6"),
                狀態[r["status"]]] for r in 輪])
    return 圖框(
        "fig-rounds", "圖 3-1　基準與各輪的 CV 平均 AUC", 圖形 + 表格,
        "實心點是基準與保留的版本，空心點是捨棄的版本。滑鼠移上去或點一下可看改了什麼。"
        "縱軸刻意從 0.5（隨機猜測）畫到 1.0（完美區分），沒有放大微小差異。",
        f"{N('n_rounds', 'i')} 輪中保留 {N('n_keep', 'i')} 輪、捨棄 {N('n_discard', 'i')} 輪。"
        f"最佳的第 {N('locked_round', 'i')} 輪只比基準高約 {N('cv_gain', '4')}，在圖上幾乎看不出差別，不宜宣稱明顯變好。",
        圖_各輪結果, evaluate.main, 收集資料)


def 圖_ROC():
    寬, 高, 左, 右, 上, 下 = 460, 440, 66, 436, 22, 392
    x, y = (lambda p: 左 + (右 - 左) * p), (lambda p: 下 - (下 - 上) * p)
    刻 = [k / 5 for k in range(6)]
    格 = "".join(線(左, y(p), 右, y(p), "grid" if p else "axis") + 線(x(p), 上, x(p), 下, "grid" if p else "axis")
                + 字(左 - 6, y(p) + 4, f"{p:.0%}", "end") + 字(x(p), 下 + 18, f"{p:.0%}") for p in 刻)
    點 = " ".join(f"{x(a):.3f},{y(b):.3f}" for a, b in V["roc"])
    帶 = "".join(
        f'<rect class="hit" x="{x(p / 100) - 18.5:.1f}" y="{上}" width="37" height="{下 - 上}" '
        + 提示(f"偽陽性率 {p}% 以內\n敏感度最高 {格式(V[f'roc.{p}'], '1p')}", (f"roc.{p}", "1p")) + "/>"
        for p in range(10, 100, 10))
    圖形 = SVG(寬, 高, "test set 的 ROC 曲線",
             格 + 線(x(0), y(0), x(1), y(1), "ref") + 字(x(0.66), y(0.6), "隨機猜測", "start")
             + f'<polyline class="roc" points="{點}"/>' + 帶
             + 字((左 + 右) / 2, 高 - 8, "偽陽性率（未發生者被誤判的比例）")
             + f'<text transform="translate(12 {(上 + 下) / 2}) rotate(-90)" text-anchor="middle">敏感度（發生者被找出的比例）</text>',
             f'class="square" data-x0="{左}" data-x1="{右}" data-y0="{下}" data-y1="{上}"')
    表格 = 資料表(["偽陽性率上限", "可達到的敏感度"],
              [[f"{p}%", N(f"roc.{p}", "1p")] for p in range(10, 100, 10)])
    return 圖框(
        "fig-roc", "圖 4-1　最終模型在 test set 的 ROC 曲線", 圖形 + 表格,
        "曲線越靠近左上角，區分能力越好；虛線代表隨機猜測。曲線下的面積就是 AUC。",
        f"test AUC 為 {N('test_auc', '6')}（95% CI {N('ci_lo', '6')}–{N('ci_hi', '6')}），曲線在虛線之上，區分能力中等。"
        "這張圖只用來呈現已鎖定的模型，沒有用來挑選切點或調整模型。",
        圖_ROC, 收集ROC, model.build_model)


def 圖_CV與test():
    寬, 高, 左, 右 = 480, 200, 70, 468
    低, 高值 = 0.5, 1.0
    x = lambda a: 左 + (右 - 左) * (a - 低) / (高值 - 低)
    格 = "".join(線(x(a), 14, x(a), 150, "axis" if a == 低 else "grid") + 字(x(a), 168, f"{a:.1f}")
                for a in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0))
    折 = range(1, V["n_folds"] + 1)
    圖 = ("".join(f'<circle class="fold" data-dot="fold.{i}" cx="{x(V[f"fold.{i}"]):.3f}" cy="56" r="4"/>' for i in 折)
         + f'<circle class="pt keep" data-dot="cv_auc" cx="{x(V["cv_auc"]):.3f}" cy="56" r="6"/>'
         + f'<line class="ci" data-ci="ci_lo ci_hi" x1="{x(V["ci_lo"]):.3f}" x2="{x(V["ci_hi"]):.3f}" y1="118" y2="118"/>'
         + f'<circle class="pt keep" data-dot="test_auc" cx="{x(V["test_auc"]):.3f}" cy="118" r="6"/>'
         + 字(左 - 8, 60, "CV", "end", "strong") + 字(左 - 8, 122, "test", "end", "strong"))
    for 鍵, 高度 in (("cv_auc", 38), ("test_auc", 100)):
        圖 += (f'<text class="val" x="{x(V[鍵]):.1f}" y="{高度}" text-anchor="middle" '
              f'data-k="{鍵}" data-f="4">{格式(V[鍵], "4")}</text>')
    圖 += (f'<rect class="hit" x="{左}" y="20" width="{右 - 左}" height="58" '
          + 提示(f"CV 平均 AUC：{格式(V['cv_auc'], '6')}\n各折：" + "、".join(格式(V[f"fold.{i}"], "4") for i in 折),
               ("cv_auc", "6"), *((f"fold.{i}", "4") for i in 折)) + "/>"
          + f'<rect class="hit" x="{左}" y="82" width="{右 - 左}" height="58" '
          + 提示(f"test AUC：{格式(V['test_auc'], '6')}\n95% CI：{格式(V['ci_lo'], '6')}–{格式(V['ci_hi'], '6')}",
               ("test_auc", "6"), ("ci_lo", "6"), ("ci_hi", "6")) + "/>")
    圖形 = SVG(寬, 高, "CV 與 test 的 AUC 比較", 格 + 圖 + 字((左 + 右) / 2, 高 - 8, "AUC（0.5 代表隨機猜測）"),
             f'data-lo="{低}" data-hi="{高值}" data-p0="{左}" data-p1="{右}" data-axis="x"')
    表格 = 資料表(["項目", "AUC"], [
        ["CV 平均", N("cv_auc", "6")], *[[f"CV 第 {i} 折", N(f"fold.{i}", "6")] for i in 折],
        ["test", N("test_auc", "6")], ["test 95% CI 下限", N("ci_lo", "6")], ["test 95% CI 上限", N("ci_hi", "6")]])
    return 圖框(
        "fig-cv-test", "圖 4-2　CV 與 test 的 AUC 比較", 圖形 + 表格,
        "大圓點是 CV 平均與 test 分數。上列的小圓點是 CV 各折分數；下列的橫線是 test 的 95% 信賴區間。"
        "兩者意義不同，不能互相比較長短。",
        f"test 比 CV 低約 {N('cv_test_gap', '4')}，但 CV 分數仍在 test 的信賴區間內，不能只憑這點斷定過度擬合。"
        "對外應報告 test AUC，因為 CV 分數曾被反覆用來挑選模型，會偏樂觀。",
        圖_CV與test, evaluate.main, final_test.評分, final_test.分層拔靴)


# ---------- 網頁 ----------

def 產生網頁(規則, 直方, 輪):
    章 = [
        ("資料檢視", f"""<p>資料共 {N('rows', 'i')} 筆、{N('cols', 'i')} 欄，其中 {N('complete', 'i')} 筆完整。原始檔以文字 NA 表示缺值，共 {N('na_total', 'i')} 格，空白格 {N('blank', 'i')} 個。完整的摘要統計見<a href="q1.html">第 1 題的描述性統計報告</a>。</p>
{圖_缺值()}{圖_可疑值(規則)}{圖_分組分布(直方)}"""),
        ("清理前後比較", f"""{圖_清理比較()}
<h3>為什麼不改值</h3><p>沒有任何數值超出合理範圍，極端值又都可能是真的，也沒有原始病歷可以核對。因此保留所有原值，只另外標記可疑紀錄：共 {N('flag_rows', 'i')} 列標記，涉及 {N('flag_records', 'i')} 筆紀錄。總膽固醇 {N('priority', 's')} 列為優先查證，真實性未驗證。</p>
<h3>為什麼不先補缺值</h3><p>補值要用到中位數等統計量。如果在切分前用全部資料計算，test set 的資訊就會流入訓練過程，造成資料洩漏，使評估可能偏樂觀。因此補值放在模型的 Pipeline 裡，只用訓練資料估計，交叉驗證的每一折也相同。</p>"""),
        ("autoresearch 結果", f"""<p>autoresearch 每輪只修改 model.py 的一件事，用 {N('n_folds', 'i')} 折交叉驗證（CV）的平均 AUC 判斷要保留還是捨棄。過程只用 train set，沒有看 test 分數。</p>
{圖_各輪結果(輪)}"""),
        ("最終模型", f"""<p class="stat"><b>{N('test_auc', '6')}</b> test AUC（95% CI {N('ci_lo', '6')}–{N('ci_hi', '6')}）</p>
<p>最終模型是第 {N('locked_round', 'i')} 輪的版本：中位數補值、標準化，再用邏輯斯迴歸。以 {N('train_n', 'i')} 筆（事件 {N('train_events', 'i')} 筆）訓練，在 {N('test_n', 'i')} 筆（事件 {N('test_events', 'i')} 筆）的 test set 正式評分一次。信賴區間由 {N('boot', 'i')} 次分層 bootstrap 計算。</p>
{圖_ROC()}{圖_CV與test()}
<h3>結論與限制</h3><ul id="limits">
<li><b>進步很小：</b>autoresearch 只讓 CV AUC 提高約 {N('cv_gain', '4')}，而各折之間的分數相差 {N('fold_range', '4')}，不宜宣稱明顯變好。</li>
<li><b>報告 test AUC：</b>對外應報告 {N('test_auc', '6')}，不是 CV 的 {N('cv_auc', '6')}。</li>
<li><b>不能當成個人風險：</b>預測機率未校準，而且平衡類別權重會使機率偏高。</li>
<li><b>不可用於臨床決策：</b>只有單次切分，test set 只有 {N('test_events', 'i')} 個事件，也沒有外部驗證。</li></ul>"""),
    ]
    選單 = "".join(f'<a href="#ch{i}">{i}. {名}</a>' for i, (名, _) in enumerate(章, 1))
    內文 = "".join(f'<section class="chapter" id="ch{i}"><h2>第 {i} 章　{名}</h2>{x}</section>'
                 for i, (名, x) in enumerate(章, 1))
    時間 = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")
    頁首 = f"""<header><h1>用一次健檢資料預測十年冠心病：Framingham 資料分析</h1>
<dl class="meta"><dt>研究問題</dt><dd>能否用一次健檢的 {N('predictors', 'i')} 個欄位，區分哪些人十年內會發生冠心病？</dd>
<dt>主要結論</dt><dd id="summary">最終模型在 test set 的 AUC 為 {N('test_auc', '6')}（95% CI {N('ci_lo', '6')}–{N('ci_hi', '6')}），區分能力中等。autoresearch 只讓 CV AUC 提高約 {N('cv_gain', '4')}，不宜宣稱明顯變好。預測機率未校準，也沒有外部驗證，不能當成個人風險，也不可用於臨床決策。</dd>
<dt>資料來源</dt><dd><a href="https://github.com/GauravPadawe/Framingham-Heart-Study">Framingham Heart Study 公開資料子集</a>（data/framingham.csv）</dd>
<dt>資料 SHA-256</dt><dd class="hash">{N('sha', 's')}</dd>
<dt>產生時間</dt><dd id="generated">{時間}</dd></dl></header>"""
    return (模板.replace("@@頁首@@", 頁首).replace("@@選單@@", 選單).replace("@@內文@@", 內文))


模板 = r"""<!DOCTYPE html>
<html lang="zh-Hant-TW"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Framingham 十年冠心病預測：最終報告</title>
<style>
:root{color-scheme:light;--page:#f9f9f9;--card:#fff;--ink:#191919;--ink2:#666;--grid:#e7e7e7;--axis:#c2c2c2;--c0:#257de0;--c1:#f47230;--link:#1757ac}
@media(prefers-color-scheme:dark){:root{color-scheme:dark;--page:#0b0b0b;--card:#191919;--ink:#efefef;--ink2:#9c9c9c;--grid:#303030;--axis:#474747;--c0:#338ced;--c1:#e76624;--link:#84b9f3}}
*{box-sizing:border-box}[hidden]{display:none!important}
html{scroll-padding-top:56px}
body{margin:0;background:var(--page);color:var(--ink);font:16px/1.7 system-ui,"Microsoft JhengHei","PingFang TC",sans-serif}
header,main,footer{max-width:820px;margin:auto;padding:0 16px}header{padding-top:28px}main{padding-bottom:32px}footer{padding-bottom:40px;color:var(--ink2);font-size:14px}
h1{font-size:26px;line-height:1.35;margin:0 0 16px;text-wrap:balance}h2{font-size:22px;margin:28px 0 8px}h3{font-size:17px;margin:24px 0 6px}h4{font-size:14px;margin:14px 0 4px;color:var(--ink2)}
p,ul{margin:6px 0 12px}ul{padding-left:20px}a{color:var(--link)}
dl{margin:0}dt{font-weight:600}dd{margin:0}
.meta{display:grid;grid-template-columns:max-content 1fr;gap:6px 18px}.meta dt{color:var(--ink2)}.hash{overflow-wrap:anywhere}
nav{position:sticky;top:0;z-index:5;background:var(--page);border-bottom:1px solid var(--grid);margin-top:20px}
nav div{max-width:820px;margin:auto;padding:6px 16px;display:flex;flex-wrap:wrap;gap:4px}
nav a{padding:6px 10px;border-radius:6px;text-decoration:none;color:var(--ink)}nav a[aria-current]{background:var(--ink);color:var(--page)}
figure{margin:20px 0;padding:16px;background:var(--card);border:1px solid var(--grid);border-radius:8px}figure h3{margin-top:0}
.notes{margin-top:14px;padding-top:12px;border-top:1px solid var(--grid);font-size:15px}.notes dd{margin-bottom:10px}.notes ul{margin:0;overflow-wrap:anywhere}
.stat b{font-size:34px;font-weight:600;margin-right:6px}
.row{display:grid;grid-template-columns:minmax(0,15em) 1fr 3.6em;gap:10px;align-items:center;padding:4px 0;font-size:14px;line-height:1.4}
.row>span:last-child{text-align:right;font-variant-numeric:tabular-nums}.track{height:14px;border-left:1px solid var(--axis)}.b{display:block;height:14px;min-width:1px;background:var(--c0);border-radius:0 4px 4px 0}
.row:hover .b,.row:focus .b{opacity:.75}
svg{display:block;width:100%;max-width:640px;height:auto;margin:auto}svg.square{max-width:460px}
svg text{fill:var(--ink2);font-size:13px}svg .small{font-size:11.5px}svg .val,svg .strong{fill:var(--ink);font-weight:600}
.grid{stroke:var(--grid)}.axis{stroke:var(--axis)}.ref{stroke:var(--ink2);stroke-width:1.5;stroke-dasharray:6 4}
.g0{fill:var(--c0)}.g1{fill:var(--c1)}.hit{fill:transparent;outline:none}.hit:hover,.hit:focus{fill:var(--ink);fill-opacity:.07}
.pt{fill:var(--c0);stroke:var(--card);stroke-width:2}.pt.discard{fill:var(--card);stroke:var(--ink2)}.fold{fill:var(--c0);fill-opacity:.45}
.ci{stroke:var(--c0);stroke-width:2}.roc{fill:none;stroke:var(--c0);stroke-width:2;stroke-linejoin:round}
.legend{font-size:14px;color:var(--ink2)}.legend i{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:5px}.k0{background:var(--c0)}.k1{background:var(--c1)}
select{font:inherit;max-width:100%;padding:6px 8px;color:var(--ink);background:var(--card);border:1px solid var(--axis);border-radius:6px}
summary{cursor:pointer;color:var(--ink2);margin-top:10px;font-size:14px}.scroll{overflow-x:auto}
table{border-collapse:collapse;font-size:14px;width:100%}th,td{padding:6px 10px;text-align:left;vertical-align:top;border-bottom:1px solid var(--grid)}th{white-space:nowrap;color:var(--ink2)}td{font-variant-numeric:tabular-nums;min-width:5em}
#tip{position:fixed;display:none;z-index:9;pointer-events:none;max-width:min(320px,90vw);background:var(--card);border:1px solid var(--axis);border-radius:6px;padding:8px 12px;font-size:13px;line-height:1.5;white-space:pre-line;box-shadow:0 4px 14px #0003}
@media(max-width:560px){html{scroll-padding-top:88px}svg text{font-size:16px}svg .small{font-size:12px}.meta{grid-template-columns:1fr;gap:0}.meta dd{margin-bottom:8px}h1{font-size:22px}figure{padding:12px}
.row{grid-template-columns:1fr 3.6em;gap:2px 8px}.row .name{grid-column:1/-1}nav a{padding:5px 8px;font-size:14px}}
@media print{nav{display:none}.chapter[hidden]{display:block!important}}
</style></head><body>
@@頁首@@
<nav aria-label="章節選單"><div>@@選單@@</div></nav>
<main>@@內文@@</main>
<footer>本報告由 src/q4_report.py 產生，離線時仍可閱讀；只有外部連結需要網路。</footer>
<div id="tip" role="status"></div>
<script>
const 章=[...document.querySelectorAll(".chapter")],選=[...document.querySelectorAll("nav a")],提示=document.getElementById("tip");
function 切換章節(){
  const 目標=章.find(s=>"#"+s.id===location.hash)||章[0];
  章.forEach(s=>s.hidden=s!==目標);
  選.forEach(a=>a.hash==="#"+目標.id?a.setAttribute("aria-current","page"):a.removeAttribute("aria-current"));
  提示.style.display="none";
}
addEventListener("hashchange",()=>{切換章節();章.find(s=>!s.hidden).scrollIntoView()});切換章節();
const 選單=document.getElementById("var");
function 切換變項(){document.querySelectorAll(".variant").forEach(e=>e.hidden=e.dataset.var!==選單.value);提示.style.display="none"}
選單.addEventListener("change",切換變項);切換變項();
function 顯示(e,x,y){
  const t=e.target.closest&&e.target.closest("[data-tip]");
  if(!t){提示.style.display="none";return}
  if(x==null){const r=t.getBoundingClientRect();x=r.left+r.width/2;y=r.top+Math.min(r.height,40)}
  提示.textContent=t.dataset.tip;提示.style.display="block";
  提示.style.left=Math.max(4,Math.min(x+12,innerWidth-提示.offsetWidth-6))+"px";
  提示.style.top=Math.max(4,Math.min(y+14,innerHeight-提示.offsetHeight-6))+"px";
}
addEventListener("pointermove",e=>顯示(e,e.clientX,e.clientY));
addEventListener("click",e=>顯示(e,e.clientX,e.clientY));
addEventListener("focusin",e=>顯示(e));
addEventListener("scroll",()=>提示.style.display="none",{passive:true});
</script></body></html>
"""


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    頁 = 產生網頁(*收集資料())
    輸出檔.parent.mkdir(exist_ok=True)
    輸出檔.write_text(頁, encoding="utf-8", newline="\n")
    shutil.copyfile(q1.報告路徑, 輸出檔.parent / "q1.html")
    print(f"test AUC 與 results/final_test.json 相同：{V['test_auc']:.6f}")
    for 編號, 標題 in re.findall(r'<figure id="([^"]+)"><h3>([^<]+)</h3>', 頁):
        段 = 頁.split(f'<figure id="{編號}">')[1].split("</figure>")[0]
        print(標題)
        for 函式, 檔, 起, 訖 in re.findall(r'data-func="([^"]+)" href="[^"]*/q4-report/([^#"]+)#L(\d+)-L(\d+)"', 段):
            print(f"  {檔} 第 {起}–{訖} 行（{函式}）")
    print("已產生 docs/index.html 與 docs/q1.html")


if __name__ == "__main__":
    main()
