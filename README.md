# Framingham 十年冠心病預測

用 Framingham Heart Study 的公開資料子集，示範從資料檢視、清理、模型實驗到網頁報告的完整流程。研究問題是：能否用一次健檢的 15 個欄位，區分哪些人十年內會發生冠心病？

> **這是課程模擬專案，不可用於臨床決策。** 模型的預測機率未校準，也沒有外部驗證，不能當成個人風險。

網站：<https://mmq0827.github.io/framingham-mock/>（已上線，驗證日期：2026-12-26）

## 主要結果

- 最終模型在 test set 的 AUC 為 **0.700176**（95% CI 0.651500–0.746480），區分能力中等。test set 有 848 筆，其中 129 筆發生冠心病。
- autoresearch 跑了 5 輪，交叉驗證 AUC 只從 0.731157 提高到 0.732453，約 0.0013，不宜宣稱明顯變好。
- 對外應報告 test AUC。交叉驗證分數曾用來挑選模型，會偏樂觀。

詳細說明見 [answers.md](answers.md)，過程見 [logs/執行紀錄.md](logs/執行紀錄.md)。

## 資料來源

- 網址：<https://raw.githubusercontent.com/GauravPadawe/Framingham-Heart-Study/43cda49873de043c4f155e7cde17d6be9a196d0a/framingham.csv>
- 欄位定義：<https://pengdsci.github.io/datasets/FraminghamHeartStudy/FraminghamHeartStudy-description.pdf>
- 大小：4,240 筆、16 欄
- SHA-256：`2c0e57dc0361b420becf1facec0a054af06c420eae0ae2faf0fdc8591fadb018`
- 授權：未驗證。來源 repo 沒有標示授權條款，使用或再散布前請自行確認。

## 重新執行

開發時使用 Python 3.13.5。以下指令都在專案根目錄執行。

**1. 安裝套件**

Windows PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Windows Git Bash：

```bash
python -m venv .venv
source .venv/Scripts/activate
python -m pip install -r requirements.txt
```

macOS／Linux：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**2. 核對模型與正式結果**

請在重新產生報告之前執行。`final_test.py` 會先確認工作區沒有未 commit 的修改，否則拒絕執行。

```bash
python guard.py
python evaluate.py
python final_test.py --verify
```

正式 test 已經執行過一次，請只用 `--verify` 重算比對；它不會改動結果檔。

**3. 重新產生資料與報告**

```bash
python src/q1_report.py
python src/q2_clean.py
python src/q3_split.py
python src/q4_report.py
python src/q4_check.py
```

第 1 題與第 4 題的網頁會寫入新的產生時間，因此 Git 會顯示這些檔案有變動；資料檔與切分結果應該完全相同。

## 資料夾與檔案

| 位置 | 用途 |
|---|---|
| `data/` | 原始資料（不可修改）；`data/split/` 是切分後的 train 與 test |
| `QC/` | 清理後的資料、可疑值標記、逐格修改明細與資料修改紀錄 |
| `src/` | 第 1 到 4 題的程式 |
| `reports/` | 第 1 題的描述性統計報告（v1 保留供對照，v2 為更正版） |
| `autoresearch/` | 各輪模型實驗的原始紀錄 |
| `results/` | 正式 test 結果 |
| `docs/` | 公開網站的內容 |
| `logs/` | 執行紀錄 |
| `model.py` | 已鎖定的最終模型 |
| `evaluate.py` | 用 train set 計算 5 折交叉驗證 AUC |
| `guard.py`、`guard_hashes.json` | 檢查評估程式與切分資料沒有被改動、模型沒有讀取檔案 |
| `final_test.py` | 正式 test 評分與重算比對 |
