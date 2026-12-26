"""第 1 題：描述性統計報告與資料檢視。

只讀取 data/framingham.csv，產生可離線開啟的單一 HTML 報告。
執行方式：python src/q1_report.py
"""

import hashlib
import html
import io
import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

根目錄 = Path(__file__).resolve().parent.parent
資料路徑 = 根目錄 / "data" / "framingham.csv"
報告路徑 = 根目錄 / "reports" / "q1_描述性統計_v2.html"
預期雜湊 = "2c0e57dc0361b420becf1facec0a054af06c420eae0ae2faf0fdc8591fadb018"
定義網址 = (
    "https://pengdsci.github.io/datasets/FraminghamHeartStudy/"
    "FraminghamHeartStudy-description.pdf"
)

# 欄位說明依據上方 PDF；unit 為單位，codes 為類別代碼，edges 為直方圖切點
是否 = {0: "否", 1: "是"}
欄位 = {
    "male": dict(label="性別", codes={0: "女性", 1: "男性"}),
    "age": dict(label="年齡", unit="歲", edges=list(range(30, 80, 5))),
    "education": dict(
        label="教育程度",
        codes={1: "高中肄業", 2: "高中畢業／GED", 3: "部分大學／職業學校", 4: "大學"},
    ),
    "currentSmoker": dict(label="目前吸菸", codes=是否),
    "cigsPerDay": dict(
        label="每日吸菸支數", unit="支", edges=[0, 1, 11, 21, 31, 41, 51, 61, 71],
        names=["0", "1–10", "11–20", "21–30", "31–40", "41–50", "51–60", "61–70"],
    ),
    "BPMeds": dict(label="服用降血壓藥", codes=是否),
    "prevalentStroke": dict(label="曾中風", codes=是否),
    "prevalentHyp": dict(label="高血壓註記", codes=是否),
    "diabetes": dict(label="糖尿病", codes=是否),
    "totChol": dict(label="總膽固醇", unit="mg/dL", edges=list(range(100, 725, 25))),
    "sysBP": dict(label="收縮壓", unit="mmHg", edges=list(range(80, 310, 10))),
    "diaBP": dict(label="舒張壓", unit="mmHg", edges=list(range(45, 150, 5))),
    "BMI": dict(label="身體質量指數", unit="kg/m²", edges=list(range(14, 60, 2))),
    "heartRate": dict(label="心率", unit="次/分", edges=list(range(40, 160, 10))),
    "glucose": dict(label="血糖", unit="mg/dL", edges=list(range(40, 420, 20))),
    "TenYearCHD": dict(label="十年冠心病（結果變項）", codes={0: "未發生", 1: "發生"}),
}

# 刻意放寬的界限：只用來抓輸入或單位錯誤，不是臨床診斷標準
合理範圍 = {
    "age": (18, 110), "cigsPerDay": (0, 100), "totChol": (50, 1000),
    "sysBP": (60, 300), "diaBP": (30, 200), "BMI": (12, 80),
    "heartRate": (25, 220), "glucose": (20, 1000),
}


def 計算雜湊():
    return hashlib.sha256(資料路徑.read_bytes()).hexdigest()


def 讀取資料():
    """雜湊與解析使用同一份位元組，確保報告標示的版本就是分析的版本。"""
    原始 = 資料路徑.read_bytes()
    雜湊 = hashlib.sha256(原始).hexdigest()
    if 雜湊 != 預期雜湊:
        sys.exit(f"錯誤：原始檔 SHA-256 與第 0 題紀錄不符：{雜湊}")
    df = pd.read_csv(io.BytesIO(原始))
    if list(df.columns) != list(欄位):
        sys.exit("錯誤：欄位名稱或順序與定義不符")
    return df, 雜湊, 核對缺值寫法(原始, df)


def 核對缺值寫法(原始, df):
    """不經 pandas 轉換，直接數原始檔的文字 NA 與空白格，確認報告的描述屬實。"""
    文字 = pd.read_csv(io.BytesIO(原始), dtype=str, keep_default_na=False)
    空白 = int(文字.apply(lambda s: s.str.strip().eq("")).sum().sum())
    是NA = 文字.eq("NA")
    if 空白 or not 是NA.equals(df.isna()):
        sys.exit("錯誤：缺值不全是文字 NA，報告的缺值描述需要重新確認")
    return dict(na=int(是NA.sum().sum()), blank=空白)


def 建立規則(d):
    """回傳規則清單；含遺漏值的比較一律不成立，因此遺漏不會被誤算成可疑值。"""
    規則 = []

    def 加入(編號, 類別, 條件, 遮罩, 理由, 欄):
        規則.append(dict(id=編號, kind=類別, cond=條件, mask=遮罩, why=理由, cols=欄))

    # 一、遺漏
    序 = 1
    for c in d.columns:
        if d[c].isna().any():
            理由 = "沒有紀錄值，無法判斷原因。不補值，也不視為 0。"
            if c == "cigsPerDay":
                理由 = "沒有紀錄值。需與「非吸菸者 0 支」區分，見 D03。"
            if c == "glucose":
                理由 = "遺漏最多的欄位，直接刪除不完整列時影響最大。遺漏原因未驗證。"
            加入(f"M{序:02d}", "遺漏", f"{c} 的值為文字 NA", d[c].isna(), 理由, [c])
            序 += 1

    # 二、超出合理範圍
    序 = 1
    for c, (低, 高) in 合理範圍.items():
        加入(f"R{序:02d}", "超出合理範圍", f"{c} < {低} 或 > {高}",
             (d[c] < 低) | (d[c] > 高),
             "本報告自訂的寬鬆界限，用來找輸入或單位錯誤。", [c])
        序 += 1
    代碼異常 = pd.Series(False, index=d.index)
    類別欄 = [c for c in d.columns if "codes" in 欄位[c]]
    for c in 類別欄:
        代碼異常 |= d[c].notna() & ~d[c].isin(list(欄位[c]["codes"]))
    加入(f"R{序:02d}", "超出合理範圍", "類別欄位出現定義以外的代碼", 代碼異常,
         "二元欄位只應為 0／1，education 只應為 1–4。", 類別欄)

    # 三、少見但可能是真的
    少見 = "少見但可能是真的"
    脈壓 = d.sysBP - d.diaBP
    for 編號, 條件, 遮罩, 理由, 欄 in [
        ("E01", "sysBP ≥ 180 或 diaBP ≥ 120", (d.sysBP >= 180) | (d.diaBP >= 120),
         "嚴重高血壓的範圍，在未治療族群中可能出現。", ["sysBP", "diaBP"]),
        ("E02", "sysBP < 90", d.sysBP < 90,
         "偏低，但部分健康成人也可能如此。", ["sysBP", "diaBP"]),
        ("E03", "sysBP − diaBP ≥ 100", 脈壓 >= 100,
         "脈壓很大，可能與動脈硬化有關，也可能是量測誤差。", ["age", "sysBP", "diaBP"]),
        ("E04", "sysBP − diaBP < 20", 脈壓 < 20,
         "脈壓很小，可能是真的，也可能是量測或抄錄誤差。", ["sysBP", "diaBP"]),
        ("E05", "totChol ≥ 400", d.totChol >= 400,
         "很高，但嚴重高膽固醇血症可能達到；最高兩筆（600、696）建議優先查證。", ["totChol"]),
        ("E06", "glucose ≥ 200", d.glucose >= 200,
         "偏高，未控制的糖尿病可能達到。與糖尿病註記的比對見 D09。", ["glucose", "diabetes"]),
        ("E07", "glucose < 54", d.glucose < 54,
         "明顯偏低，可能是真的低血糖，也可能與檢體處理有關（未驗證）。", ["glucose", "diabetes"]),
        ("E08", "BMI ≥ 40", d.BMI >= 40, "重度肥胖，少見但確實存在。", ["BMI"]),
        ("E09", "BMI < 16", d.BMI < 16, "嚴重過輕，少見但確實存在。", ["BMI"]),
        ("E10", "heartRate < 50 或 ≥ 120", (d.heartRate < 50) | (d.heartRate >= 120),
         "體能佳、用藥、緊張或心律問題都可能造成。", ["heartRate"]),
        ("E11", "cigsPerDay ≥ 60", d.cigsPerDay >= 60,
         "每日三包以上，重度吸菸者可能達到；支數可能是自述的約略值（未驗證）。",
         ["currentSmoker", "cigsPerDay"]),
    ]:
        加入(編號, 少見, 條件, 遮罩, 理由, 欄)

    # 四、欄位矛盾
    血壓高 = (d.sysBP >= 140) | (d.diaBP >= 90)
    壓欄 = ["prevalentHyp", "BPMeds", "sysBP", "diaBP"]
    for 編號, 條件, 遮罩, 理由, 欄 in [
        ("D01", "currentSmoker = 0 且 cigsPerDay > 0",
         (d.currentSmoker == 0) & (d.cigsPerDay > 0),
         "非吸菸者不應有每日支數。", ["currentSmoker", "cigsPerDay"]),
        ("D02", "currentSmoker = 1 且 cigsPerDay = 0",
         (d.currentSmoker == 1) & (d.cigsPerDay == 0),
         "吸菸者的每日支數不應為 0。", ["currentSmoker", "cigsPerDay"]),
        ("D03", "currentSmoker = 1 且 cigsPerDay 遺漏",
         (d.currentSmoker == 1) & d.cigsPerDay.isna(),
         "不是矛盾，而是資訊不完整：已知有吸菸但支數不明，因此不可補 0。",
         ["currentSmoker", "cigsPerDay"]),
        ("D04", "prevalentHyp = 0 且（sysBP ≥ 140 或 diaBP ≥ 90）",
         (d.prevalentHyp == 0) & 血壓高,
         "血壓達常用高血壓切點卻未註記。註記可能依據多次量測或不同時點（未驗證），不能直接判定為錯誤。", 壓欄),
        ("D05", "prevalentHyp = 1、BPMeds = 0 且血壓 < 140/90",
         (d.prevalentHyp == 1) & (d.BPMeds == 0) & ~血壓高,
         "有註記，但沒有用藥，本次血壓也不高。可能是依過去的量測註記（未驗證）。", 壓欄),
        ("D06", "prevalentHyp = 1 且 BPMeds = 0",
         (d.prevalentHyp == 1) & (d.BPMeds == 0),
         "欄位定義 PDF 只寫「接受治療者視為高血壓」，與這些資料不符，較可能是 PDF 的定義不完整，而非逐筆錯誤。D05 是本條的子集。", 壓欄),
        ("D07", "prevalentHyp = 0 且 BPMeds = 1",
         (d.prevalentHyp == 0) & (d.BPMeds == 1),
         "依 PDF 定義，服藥者應有高血壓註記。", 壓欄),
        ("D08", "sysBP ≤ diaBP", d.sysBP <= d.diaBP,
         "收縮壓必須高於舒張壓，否則可能是欄位對調或輸入錯誤。", ["sysBP", "diaBP"]),
        ("D09", "diabetes = 0 且 glucose ≥ 126",
         (d.diabetes == 0) & (d.glucose >= 126),
         "126 mg/dL 是現行空腹血糖的診斷切點，但本資料是否空腹未驗證，且當年標準可能不同。", ["diabetes", "glucose"]),
        ("D10", "diabetes = 1 且 glucose < 126",
         (d.diabetes == 1) & (d.glucose < 126),
         "可能是治療後血糖受到控制，不能據此認定註記錯誤。", ["diabetes", "glucose"]),
        ("D11", "整列 16 欄完全重複", d.duplicated(keep=False),
         "資料沒有受試者編號，只能用整列比對。", list(d.columns)),
    ]:
        加入(編號, "欄位矛盾", 條件, 遮罩, 理由, 欄)
    return 規則


def 數字(x, 位數=2):
    if pd.isna(x):
        return "—"
    return f"{x:,.{位數}f}".rstrip("0").rstrip(".") if 位數 else f"{x:,.0f}"


def 摘要(s):
    v = s.dropna()
    q = v.quantile([0.25, 0.5, 0.75])
    return dict(n=int(len(v)), miss=int(s.isna().sum()), mean=v.mean(), sd=v.std(),
                min=v.min(), q1=q[0.25], med=q[0.5], q3=q[0.75], max=v.max())


def 圖表資料(d):
    """依 TenYearCHD 分組，計算每個區間或類別的筆數（百分比由筆數推得）。"""
    結果 = {}
    for c, 設定 in 欄位.items():
        if c == "TenYearCHD":
            continue
        各組 = [d.loc[d.TenYearCHD == g, c] for g in (0, 1)]
        if "codes" in 設定:
            名稱 = list(設定["codes"].values())
            筆數 = [[int((s == k).sum()) for k in 設定["codes"]] for s in 各組]
        else:
            切點 = 設定["edges"]
            名稱 = 設定.get("names") or [f"{a}–<{b}" for a, b in zip(切點, 切點[1:])]
            筆數 = [
                [int(((s >= a) & (s < b)).sum()) for a, b in zip(切點, 切點[1:])]
                for s in 各組
            ]
        # 防呆：每筆非遺漏值都必須落在某一個區間
        for s, k in zip(各組, 筆數):
            if sum(k) != s.notna().sum():
                sys.exit(f"錯誤：{c} 有數值沒有被圖表區間涵蓋")
        結果[c] = dict(
            label=設定["label"], unit=設定.get("unit", ""),
            type="cat" if "codes" in 設定 else "num", bins=名稱, counts=筆數,
            stats=[{k: round(float(v), 4) for k, v in 摘要(s).items()} for s in 各組],
        )
    return 結果


def 表格(標題列, 列, 數字欄起=1, 樣式=""):
    頭 = "".join(
        f'<th scope="col"{" class=n" if i >= 數字欄起 else ""}>{html.escape(str(h))}</th>'
        for i, h in enumerate(標題列))
    身 = "".join(
        "<tr>" + "".join(
            f'<td{" class=n" if i >= 數字欄起 else ""}>{html.escape(str(x))}</td>'
            for i, x in enumerate(r)) + "</tr>" for r in 列)
    return (f'<div class="scroll"><table class="{樣式}"><thead><tr>{頭}</tr></thead>'
            f"<tbody>{身}</tbody></table></div>")


def 規則表(d, 規則, 缺值):
    圖示 = {"遺漏": "○", "超出合理範圍": "✕", "少見但可能是真的": "△", "欄位矛盾": "⇄"}
    說明 = {
        "遺漏": f"原始檔以文字 NA 表示缺值，共 {缺值['na']} 格；空白格 {缺值['blank']} 個。NA 不等於 0，也不等於錯誤。",
        "超出合理範圍": "幾乎不可能是真實測量值，或代碼不在定義內。",
        "少見但可能是真的": "極端但生理上可能。只標記供查證，沒有刪除或修改。",
        "欄位矛盾": "兩個以上欄位互相比對後不一致或需要解釋，不代表一定有錯。",
    }
    輸出 = []
    for 類 in 圖示:
        輸出.append(f"<h3><span aria-hidden=true>{圖示[類]}</span> {類}</h3><p>{說明[類]}</p>")
        列 = []
        for r in (r for r in 規則 if r["kind"] == 類):
            筆 = int(r["mask"].sum())
            明細 = ""
            if 筆 and 類 != "遺漏":
                取 = d.loc[r["mask"], r["cols"]].head(20)
                內容 = 表格(["資料列"] + r["cols"],
                          [[i + 1] + [數字(x) for x in v]
                           for i, v in zip(取.index, 取.itertuples(index=False))], 0)
                註 = f"前 20 筆，共 {筆:,} 筆" if 筆 > 20 else f"全部 {筆} 筆"
                明細 = f"<details><summary>查看紀錄（{註}）</summary>{內容}</details>"
            列.append(
                f"<tr><td>{r['id']}</td><td>{html.escape(r['cond'])}</td>"
                f"<td class=n><b>{筆:,}</b></td><td class=n>{筆 / len(d):.2%}</td>"
                f"<td>{html.escape(r['why'])}{明細}</td></tr>")
        輸出.append(
            '<div class="scroll"><table class="rules"><thead><tr><th>編號</th><th>條件</th>'
            "<th class=n>筆數</th><th class=n>占比</th><th>理由</th></tr></thead><tbody>"
            + "".join(列) + "</tbody></table></div>")
    return "".join(輸出)


def 產生網頁(d, 雜湊, 規則, 時間, 缺值):
    完整 = int(d.notna().all(axis=1).sum())
    數值列, 類別列 = [], []
    for c, 設定 in 欄位.items():
        s = 摘要(d[c])
        遺漏 = f"{s['miss']:,}（{s['miss'] / len(d):.2%}）"
        名 = f"{c}　{設定['label']}"
        if "codes" in 設定:
            分布 = "；".join(
                f"{k} {v}：{int((d[c] == k).sum()):,}（{(d[c] == k).sum() / s['n']:.1%}）"
                for k, v in 設定["codes"].items())
            類別列.append([名, 分布, f"{s['n']:,}", 遺漏])
        else:
            數值列.append([f"{名}（{設定['unit']}）", f"{s['n']:,}", 遺漏] +
                       [數字(s[k]) for k in ("mean", "sd", "min", "q1", "med", "q3", "max")])
    組 = d.TenYearCHD.value_counts()
    範圍外 = sum(int(r["mask"].sum()) for r in 規則 if r["kind"] == "超出合理範圍")
    選項 = "".join(
        f'<option value="{c}"{" selected" if c == "sysBP" else ""}>{c}　{s["label"]}</option>'
        for c, s in 欄位.items() if c != "TenYearCHD")
    資料 = json.dumps(圖表資料(d), ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    替換 = {
        "@@雜湊@@": 雜湊, "@@時間@@": 時間, "@@筆數@@": f"{len(d):,}",
        "@@欄數@@": str(d.shape[1]), "@@完整@@": f"{完整:,}",
        "@@不完整@@": f"{len(d) - 完整:,}", "@@範圍外@@": f"{範圍外:,}",
        "@@數值表@@": 表格(["欄位", "有效筆數", "遺漏", "平均", "標準差", "最小", "P25",
                        "中位數", "P75", "最大"], 數值列),
        "@@類別表@@": 表格(["欄位", "分布（占有效筆數）", "有效筆數", "遺漏"], 類別列, 2, "cats"),
        "@@規則@@": 規則表(d, 規則, 缺值), "@@選項@@": 選項,
        "@@組0@@": f"{組[0]:,}", "@@組1@@": f"{組[1]:,}", "@@組率@@": f"{組[1] / len(d):.1%}",
        "@@定義@@": 定義網址, "@@資料@@": 資料,
    }
    頁 = 模板
    for k, v in 替換.items():
        頁 = 頁.replace(k, v)
    return 頁


模板 = r"""<!DOCTYPE html>
<html lang="zh-Hant-TW"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>第 1 題：描述性統計與資料檢視</title>
<style>
:root{color-scheme:light;--page:#f9f9f9;--card:#fff;--ink:#191919;--ink2:#666;--grid:#e7e7e7;--axis:#c2c2c2;--g0:#257de0;--g1:#f47230}
@media(prefers-color-scheme:dark){:root{color-scheme:dark;--page:#0b0b0b;--card:#191919;--ink:#efefef;--ink2:#9c9c9c;--grid:#303030;--axis:#474747;--g0:#338ced;--g1:#e76624}}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);font:16px/1.65 system-ui,"Microsoft JhengHei","PingFang TC",sans-serif}
main{max-width:1080px;margin:auto;padding:32px 20px 64px}
h1{font-size:28px;line-height:1.3;margin:0 0 16px}h2{font-size:21px;margin:48px 0 8px}h3{font-size:17px;margin:28px 0 0}
p{margin:4px 0 12px;max-width:46em}.muted{color:var(--ink2);font-size:14px}
dl{display:grid;grid-template-columns:max-content 1fr;gap:4px 20px;margin:0}dt{color:var(--ink2)}dd{margin:0;overflow-wrap:anywhere}
.scroll{overflow-x:auto;background:var(--card);border:1px solid var(--grid);border-radius:8px;margin:8px 0 16px}
table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:7px 12px;text-align:left;vertical-align:top;border-bottom:1px solid var(--grid)}
tbody tr:last-child>td{border-bottom:0}th{color:var(--ink2);font-weight:600;white-space:nowrap}
.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}td:first-child{white-space:nowrap}
.rules{min-width:760px}.rules>tbody>tr>td:nth-child(2){min-width:210px}.rules>tbody>tr>td:nth-child(5){min-width:300px}.cats{min-width:640px}
summary{cursor:pointer;color:var(--ink2)}
.card{background:var(--card);border:1px solid var(--grid);border-radius:8px;padding:16px;margin:12px 0}
label{font-weight:600}select{font:inherit;padding:6px 10px;margin-left:8px;max-width:100%;color:var(--ink);background:var(--card);border:1px solid var(--axis);border-radius:6px}
.legend{display:flex;gap:20px;flex-wrap:wrap;font-size:14px;color:var(--ink2)}.legend i{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px}
svg{display:block;width:100%;min-width:620px;height:auto}svg text{fill:var(--ink2);font-size:12px}
.hit{fill:transparent;outline:none}.hit:hover,.hit:focus{fill:var(--ink);fill-opacity:.07}
#tip{position:fixed;display:none;pointer-events:none;background:var(--card);border:1px solid var(--axis);border-radius:6px;padding:8px 12px;font-size:13px;box-shadow:0 4px 14px #0003;z-index:9;white-space:pre-line}
.plot{overflow-x:auto}
</style></head><body><main>
<h1>第 1 題：Framingham 資料的描述性統計與檢視</h1>
<dl>
<dt>資料檔案</dt><dd>data/framingham.csv（只讀取，未修改）</dd>
<dt>SHA-256</dt><dd>@@雜湊@@</dd>
<dt>產生時間</dt><dd>@@時間@@</dd>
<dt>資料大小</dt><dd>@@筆數@@ 筆，@@欄數@@ 欄</dd>
<dt>完整列數</dt><dd>@@完整@@ 筆沒有任何遺漏；@@不完整@@ 筆至少缺一欄</dd>
<dt>超出合理範圍</dt><dd>@@範圍外@@ 筆次</dd>
<dt>欄位定義</dt><dd><a href="@@定義@@" style="color:inherit">FraminghamHeartStudy-description.pdf</a>（連結需要網路，報告本身不需要）</dd>
</dl>

<h2>每一欄的摘要統計</h2>
<h3>數值欄位</h3>@@數值表@@
<h3>類別欄位</h3><p>類別代碼的平均值沒有直接意義，因此列出各類別的筆數。</p>@@類別表@@

<h2>依十年冠心病分組</h2>
<p>TenYearCHD 未發生 @@組0@@ 筆，發生 @@組1@@ 筆（@@組率@@）。兩組人數差很多，所以圖中比較的是各組內的百分比。這裡只描述差異，沒有做統計檢定，也不代表因果。</p>
<p><label for="v">選擇變項</label><select id="v">@@選項@@</select></p>
<div class="card"><b id="title"></b>
<div class="legend"><span><i style="background:var(--g0)"></i>未發生（TenYearCHD = 0）</span><span><i style="background:var(--g1)"></i>發生（TenYearCHD = 1）</span></div>
<div class="plot" id="bar"></div><div id="boxwrap"><b>五數摘要</b><p class="muted">細線為最小值到最大值，方塊為 P25 到 P75，直線為中位數。</p><div class="plot" id="box"></div></div>
<div id="stats"></div><details><summary>查看圖表資料</summary><div id="data"></div></details></div>
<noscript><p>互動圖表需要啟用 JavaScript；其他內容不受影響。</p></noscript>

<h2>可疑值清單</h2>
<p>同一筆資料可能符合多條規則，所以各條筆數不能相加。條件中的欄位若為遺漏，該次比較視為不成立。「資料列」從 1 起算，不含標題列。切點是本報告設定的檢查條件，並非來自欄位定義文件。</p>
@@規則@@

<h2>版本更正</h2>
<p>v2 更正 v1 的缺值描述：v1 的 M01–M07 誤寫為「為空白」，實際上原始檔以文字 NA 表示缺值，沒有空白格。各項統計與規則筆數都沒有改變。</p>

<h2>限制</h2>
<p>沒有原始病歷或受試者編號，因此無法逐筆確認可疑值是否為真。遺漏原因、血糖是否空腹、高血壓註記的完整判定方式，皆未驗證。欄位定義文件把 TenYearCHD 描述為「十年風險」，但實際值只有 0 和 1，本報告依此解讀為是否發生。</p>
</main><div id="tip" role="status"></div>
<script>
const D=@@資料@@,G=["未發生","發生"],C=["var(--g0)","var(--g1)"],NS="http://www.w3.org/2000/svg";
const $=i=>document.getElementById(i),tip=$("tip");
function el(p,t,a,s){const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);if(s!=null)e.textContent=s;p.append(e);return e}
const f=(x,d=2)=>x.toLocaleString("en-US",{maximumFractionDigits:d});
const pct=(d,g,i)=>100*d.counts[g][i]/d.stats[g].n;
function step(m,n){const r=m/n,p=10**Math.floor(Math.log10(r));return [1,2,5,10].map(k=>k*p).find(s=>s>=r)}
function hover(e,t){
  e.setAttribute("tabindex","0");e.setAttribute("role","img");e.setAttribute("aria-label",t);
  const put=(x,y)=>{tip.textContent=t;tip.style.display="block";
    tip.style.left=Math.max(4,Math.min(x+14,innerWidth-tip.offsetWidth-8))+"px";tip.style.top=Math.max(4,Math.min(y+14,innerHeight-tip.offsetHeight-8))+"px"};
  const off=()=>tip.style.display="none";
  e.onpointermove=v=>put(v.clientX,v.clientY);e.onpointerleave=off;e.onblur=off;
  e.onfocus=()=>{const r=e.getBoundingClientRect();put(r.left+r.width/2,r.top+20)};
}
function svg(id,h,name){const b=$(id);b.replaceChildren();return el(b,"svg",{viewBox:`0 0 960 ${h}`,role:"group","aria-label":name})}
function col(p,x,y,w,h,c){if(h<=0)return;const r=Math.min(4,h,w/2);el(p,"path",{fill:c,d:`M${x},${y+h}V${y+r}Q${x},${y} ${x+r},${y}H${x+w-r}Q${x+w},${y} ${x+w},${y+r}V${y+h}Z`})}
function table(id,head,rows){const w=document.createElement("div"),t=document.createElement("table");w.className="scroll";
  const add=(p,tag,cells)=>{const r=p.insertRow();cells.forEach((c,i)=>{const e=document.createElement(tag);e.textContent=c;if(i)e.className="n";r.append(e)})};
  add(t.createTHead(),"th",head);const b=t.createTBody();rows.forEach(r=>add(b,"td",r));w.append(t);$(id).replaceChildren(w)}
function draw(k){
  const d=D[k],n=d.bins.length,L=52,R=948,T=16,B=286,u=d.unit?`（${d.unit}）`:"";
  $("title").textContent=`${k}　${d.label}${u}：各組內百分比`;
  const s=svg("bar",346,`${d.label}依十年冠心病分組的長條圖`);
  const m=Math.max(...d.bins.flatMap((_,i)=>[pct(d,0,i),pct(d,1,i)])),st=step(m,5),top=Math.ceil(m/st)*st,y=v=>B-(B-T)*v/top;
  for(let v=0;v<=top+1e-9;v+=st){el(s,"line",{x1:L,x2:R,y1:y(v),y2:y(v),stroke:v?"var(--grid)":"var(--axis)"});el(s,"text",{x:L-8,y:y(v)+4,"text-anchor":"end"},f(v)+"%")}
  const bw=(R-L)/n,w=Math.min(24,(bw-8)/2),tilt=n>12;
  d.bins.forEach((b,i)=>{const c=L+bw*(i+.5);
    for(const g of [0,1])col(s,g?c+1:c-1-w,y(pct(d,g,i)),w,B-y(pct(d,g,i)),C[g]);
    if(tilt)el(s,"text",{x:c+4,y:B+16,"text-anchor":"end",transform:`rotate(-35 ${c+4} ${B+16})`},b);else el(s,"text",{x:c,y:B+20,"text-anchor":"middle"},b);
    if(n<=4)for(const g of [0,1])el(s,"text",{x:c+(g?1:-1)*(w/2+1)+(g?3:-3),y:y(pct(d,g,i))-5,"text-anchor":g?"start":"end"},f(pct(d,g,i),1)+"%");
    hover(el(s,"rect",{class:"hit",x:c-bw/2,y:T,width:bw,height:B-T}),`${b}${d.unit&&" "+d.unit}\n`+G.map((q,g)=>`${f(pct(d,g,i),1)}%　${q}（${f(d.counts[g][i])} 筆）`).join("\n"))});
  const num=d.type=="num";$("boxwrap").hidden=!num;
  if(num){const q=svg("box",134,`${d.label}五數摘要`),lo=Math.min(...d.stats.map(a=>a.min)),hi=Math.max(...d.stats.map(a=>a.max)),x=v=>70+870*(v-lo)/(hi-lo),t=step(hi-lo,8);
    for(let v=Math.ceil(lo/t)*t;v<=hi;v+=t){el(q,"line",{x1:x(v),x2:x(v),y1:6,y2:106,stroke:"var(--grid)"});el(q,"text",{x:x(v),y:124,"text-anchor":"middle"},f(v))}
    d.stats.forEach((a,g)=>{const c=32+g*48;el(q,"text",{x:0,y:c+4},G[g]);
      el(q,"line",{x1:x(a.min),x2:x(a.max),y1:c,y2:c,stroke:C[g],"stroke-width":2});
      el(q,"rect",{x:x(a.q1),y:c-11,width:Math.max(1,x(a.q3)-x(a.q1)),height:22,rx:4,fill:C[g]});
      el(q,"line",{x1:x(a.med),x2:x(a.med),y1:c-14,y2:c+14,stroke:"var(--ink)","stroke-width":2});
      hover(el(q,"rect",{class:"hit",x:66,y:c-20,width:880,height:40}),`${G[g]}\n`+[["最小","min"],["P25","q1"],["中位數","med"],["P75","q3"],["最大","max"]].map(z=>`${f(a[z[1]])}　${z[0]}`).join("\n"))})}
  table("stats",["組別","有效筆數","遺漏"].concat(num?["平均","標準差","中位數","P25","P75"]:[]),
    d.stats.map((a,g)=>[G[g],f(a.n),`${f(a.miss)}（${f(100*a.miss/(a.n+a.miss))}%）`].concat(num?["mean","sd","med","q1","q3"].map(z=>f(a[z])):[])));
  table("data",[d.label+u,"未發生 筆數","未發生 %","發生 筆數","發生 %"],d.bins.map((b,i)=>[b,f(d.counts[0][i]),f(pct(d,0,i),1),f(d.counts[1][i]),f(pct(d,1,i),1)]));
}
$("v").onchange=e=>{tip.style.display="none";draw(e.target.value)};draw($("v").value);
</script></body></html>
"""


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    d, 雜湊, 缺值 = 讀取資料()
    規則 = 建立規則(d)
    時間 = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")
    報告路徑.parent.mkdir(exist_ok=True)
    報告路徑.write_text(產生網頁(d, 雜湊, 規則, 時間, 缺值), encoding="utf-8", newline="\n")

    print(f"資料：{len(d)} 筆，{d.shape[1]} 欄；完整列數：{int(d.notna().all(axis=1).sum())}")
    print(f"原始檔缺值寫法：文字 NA {缺值['na']} 格，空白格 {缺值['blank']} 個")
    print("各欄遺漏筆數：")
    for c, n in d.isna().sum().items():
        print(f"  {c}: {n}")
    print("規則筆數：")
    for r in 規則:
        print(f"  {r['id']} [{r['kind']}] {r['cond']}: {int(r['mask'].sum())}")
    if 計算雜湊() != 雜湊:
        sys.exit("錯誤：執行後原始檔 SHA-256 已改變")
    print(f"執行後 SHA-256 未改變：{雜湊}")
    print(f"報告已產生：{報告路徑}")


if __name__ == "__main__":
    main()
