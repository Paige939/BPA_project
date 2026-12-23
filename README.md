# Enhancing the Blend Pixel Algorithm with Adaptive Color Correction and Edge-Aware Processing

本專案在原始混合像素演算法（Blend Pixel Algorithm, BPA）的基礎上，新增自適應閾值（AT）、邊緣感知混合（EB）及選擇性邊緣增強（SEE）三個模組。CartoonGAN 模型維持凍結，所有改良皆在後處理階段執行，無須重新訓練模型。

目前專案包含原始基準方法與改良方法的實作、實驗圖片生成及視覺比較。改良方法的定量評估將由另一位組員完成。

## 1. 專案結構

```text
BPA_Project/
├── baseline/
│   ├── cv_project.ipynb          # 調整後的基準方法 Notebook
│   ├── cv_project_original.ipynb # 原始 Notebook
│   ├── bpa_eval.py               # 原始 BPA 與 LPIPS 評估
│   ├── sample_dogs.py            # 原始資料抽樣
│   ├── prepare_data.py           # 重用或重建圖片配對
│   └── report.py                 # 原始論文 Table I 比較
├── bpa_project/
│   ├── method.py                 # AT、EB、SEE 方法實作
│   ├── data.py                   # 圖片配對與固定資料分組
│   ├── inference.py              # 實驗圖片生成
│   ├── visuals.py                # 視覺比較與診斷圖
│   └── __main__.py               # 實驗執行指令
├── configs/
│   └── initial.json              # 初始參數
├── notebooks/
│   └── run_method.ipynb         # Colab 實驗 Notebook
├── tests/                        # 單元測試
├── .github/workflows/            # 自動化測試
├── requirements.txt
├── requirements-baseline.txt
├── .gitignore
└── README.md
```

## 2. 環境設定

本機環境建議使用 Python 3.11。改良方法使用 NumPy 與 OpenCV，可於 CPU 執行。若需要重新生成 CartoonGAN 圖片，或執行 LPIPS、CLIP 等深度學習評估，建議使用 GPU。

## 3. 執行方式

### 3.1 Google Colab（推薦）

**步驟 1：準備 Google Drive**   

（若沒有壓縮檔需事先壓縮成`BPA_Project_Method.zip`）  

將 `BPA_Project_Method.zip` 上傳至 Google Drive，並重用基準實驗已完成的 350 組原始圖片與 Hayao CartoonGAN 圖片。

如果沒有bpa_results需先執行baseline notebook

```text
MyDrive/
├── BPA_Project_Method.zip
└── bpa_results/
    ├── orig/
    └── hayao/
```

若缺少圖片配對，先執行 `baseline/cv_project.ipynb`。如果圖片已經準備完成，則不必重複執行基準實驗或重新生成 CartoonGAN 圖片。

**步驟 2：開啟 Notebook 並設定路徑**

在本機解壓縮專案，將 `notebooks/run_method.ipynb` 上傳至 Colab。執行第一個程式儲存格以掛載 Google Drive，並設定以下路徑：

```python
from google.colab import drive
drive.mount("/content/drive")

from pathlib import Path

REPO_URL = ""  # 使用 ZIP，或填入公開 GitHub repository 網址
ZIP_PATH = "/content/drive/MyDrive/BPA_Project_Method.zip"
DATA_ROOT = Path("/content/drive/MyDrive/bpa_results")
RUN_ROOT = Path("/content/drive/MyDrive/BPA_method_runs")
MANIFEST = RUN_ROOT / "split.csv"
```

保留原本儲存格中的其他程式，包括匯入套件、建立輸出目錄以及 `call()` 函式。若 Google Drive 的儲存位置不同，請依實際路徑修改。

**步驟 3：依序執行 Notebook**

| Notebook 章節 | 執行內容 |
|---|---|
| 1. 載入專案 | 解壓縮 ZIP 或複製公開 GitHub 專案 |
| 2. 安裝與測試 | 安裝套件並執行單元測試 |
| 3. 重用基準圖片配對 | 建立或讀取固定分組，驗證原始 BPA 一致性 |
| 4. 開發集預覽 | 使用 6 張開發集圖片產生 54 張結果 |
| 5. 參數敏感度分析 | 使用 50 張開發集圖片測試 26 組配置，產生 1,300 張結果 |
| 6. 選擇並鎖定參數 | 填入配置 ID 與選擇原因 |
| 7. 最終消融實驗 | 使用 288 張測試集圖片產生 2,592 張結果 |
| 8. 整理及分享結果 | 確認各項實驗狀態與輸出位置 |

在第 6 節中，從 `dev/configurations.csv` 選擇已經測試過的參數配置 ID。以先前檢視的兩張開發集範例為例：

```python
SELECTED_CONFIG = "alpha_max_0p6"
SELECTION_BASIS = "qualitative_dev"
SELECTION_REASON = (
    "根據兩張已檢視的開發集範例，"
    "alpha_max = 0.6 能減輕 Bluetick 圖片中的不自然黃色區塊，"
    "同時保留卡通化輪廓，因此其餘參數維持原始設定。"
)
```

這是根據兩張範例進行的定性選擇，不代表已證實是全部 50 張開發集圖片的最佳配置。請依實際開發集選擇結果填寫，並保留該儲存格其餘鎖定程式。開始檢視測試集結果後，不得再調整已鎖定的參數。

**步驟 4：確認實驗結果**

最後一個儲存格的預期輸出：

```text
preview complete 6 images; 54 outputs
dev complete 50 images; 1300 outputs
test complete 288 images; 2592 outputs
```

各項結果預設儲存在 `MyDrive/BPA_method_runs/`。若 Colab 中途斷線，可使用相同路徑、程式及設定重新執行 Notebook；已完成的實驗會被重用，符合條件的未完成實驗則可從中斷處繼續。

### 3.2 VSCode／本機執行 （需要GPU)

**步驟 1：建立環境**

使用 VSCode 開啟專案資料夾，在終端機執行：

```bash
cd BPA_Project
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

Windows PowerShell 使用 `.venv\Scripts\Activate.ps1` 啟用虛擬環境，建立時請使用已安裝的 Python 3.11 直譯器。

**步驟 2：準備資料及固定分組**

將原本的 350 組圖片放入：

```text
data/
├── orig/
└── hayao/
```

```bash
python -m baseline.prepare_data --data-root data
python -m bpa_project prepare --seed 0
python -m bpa_project audit
```

若已從組員取得共用的 `manifests/split.csv`，請跳過 `prepare`，直接使用該分組執行 `audit`。

若沒有原始圖片配對，可使用 `python -m baseline.prepare_data --data-root data --build` 重建資料，但需要上游 CartoonGAN 模型和資料集資源。

如需重現歷史基準實驗，可另外執行（已完成則可跳過）：

```bash
python -m pip install -r requirements-baseline.txt

python -m baseline.bpa_eval --orig_dir data/orig --cartoon_dir data/hayao --out_dir runs/baseline/bpa --thresh 50 --alpha 0.5 --csv runs/baseline/lpips_results.csv

python -m baseline.report --csv runs/baseline/lpips_results.csv --data-root data --bpa-dir runs/baseline/bpa --out runs/baseline/paper12
```

**步驟 3：產生預覽及參數敏感度實驗結果**

```bash
python -m bpa_project preview --out runs/preview --limit 6

python -m bpa_project sensitivity --out runs/dev --qualitative 2
```

**步驟 4：鎖定開發集選擇的參數**

檢視開發集結果後執行鎖定指令。以下以 Colab 章節的範例配置為例：

```bash
python -m bpa_project lock --dev-run runs/dev --config-id alpha_max_0p6 --basis qualitative_dev --reason "根據兩張開發集範例，適度提高 alpha_max 可減輕黃色失真，同時保留卡通風格。" --out configs/selected.json
```

請填入實際選擇的配置及原因。如果已經有有效的共用鎖定檔案，例如從 Colab 複製的 `selected.json`，直接重用即可，不必再次選擇參數。

**步驟 5：執行測試集消融實驗**

```bash
python -m bpa_project ablation --lock configs/selected.json --out runs/test --qualitative 6
```

所有生成圖片會自動儲存。如果執行中斷，可在原指令後加入 `--resume`，並維持原本的設定。如果要執行不同設定的實驗，請使用新的輸出目錄。

## 4. 實驗設計

### 資料集分組

| 資料集 | 圖片數量 | 用途 |
|---|---:|---|
| 參考集（Reference） | 12 | 重現原始論文 Table I |
| 開發集（Development） | 50 | 參數敏感度分析及選擇 |
| 測試集（Test） | 288 | 最終方法比較及消融實驗 |

### 參數敏感度分析

採用單因子分析（One-Factor-at-a-Time, OFAT），每次僅修改一項參數，其餘保持初始值，共測試 26 組不重複配置。

| 參數 | 初始值 | 候選值 |
|---|---:|---|
| q | 75 | 50, 60, 75, 85, 95 |
| K | 30 | 10, 20, 30, 40, 50 |
| αmin | 0.1 | 0, 0.05, 0.1, 0.2 |
| αmax | 0.5 | 0.3, 0.4, 0.5, 0.6, 0.7 |
| β | 0.8 | 0, 0.2, 0.4, 0.6, 0.8, 1.0 |
| λ | 0.4 | 0, 0.2, 0.4, 0.6, 0.8, 1.0 |

### 消融實驗

所有八種 BPA 配置皆使用相同的測試集與鎖定參數，另外加入未經 BPA 處理的 CartoonGAN 進行比較。

| 方法 | AT | EB | SEE |
|---|:---:|:---:|:---:|
| 原始 BPA | – | – | – |
| AT | ✓ | – | – |
| EB | – | ✓ | – |
| SEE | – | – | ✓ |
| AT + EB | ✓ | ✓ | – |
| AT + SEE | ✓ | – | ✓ |
| EB + SEE | – | ✓ | ✓ |
| 完整改良方法（Full） | ✓ | ✓ | ✓ |

為維持基準一致性，實作使用有效校正候選值 Ic = Io + C − Ig，其中 C 為經 HSV 色彩校正後的卡通圖片。停用 AT、EB、SEE 三項模組時，輸出與提供的原始 BPA 實作完全一致。

### 實驗輸出

以下路徑相對於 Colab 的 `RUN_ROOT`，或本機的 `runs/`：

| 輸出檔案／目錄 | 說明 |
|---|---|
| `preview/qualitative/` | 預覽比較圖及診斷圖 |
| `dev/configurations.csv` | 已測試的參數配置 |
| `dev/sweep_grid.csv` | 單因子分析參數表 |
| `dev/outputs.csv` | 開發集圖片索引 |
| `dev/diagnostics.csv` | 方法內部診斷資料（非圖片品質分數） |
| `dev/qualitative/` | 參數敏感度比較圖 |
| `test/outputs.csv` | 測試集結果圖片索引 |
| `test/qualitative/` | 最終方法比較及診斷圖 |

在 Colab，`split.csv` 與 `selected.json` 儲存在 `RUN_ROOT` 下；本機執行則使用 `manifests/split.csv` 和 `configs/selected.json`。每個實驗資料夾均包含 `metadata.json` 和生成圖片的 `images/` 目錄。

目前方法實作已通過單元測試及合成資料的端對端流程測試。實際定量結果需要對生成的 Stanford Dogs 圖片進行評估；定量評估尚未包含在此版本中。

## 5. 參考資料

- Choi, Kim, and Lee. *Proposing the Blend Pixel Algorithm (BPA) for Enhancing 2D Image Quality of CartoonGAN*. IEEE GCCE, 2024.（原始 BPA 論文）
- [CartoonGAN PyTorch 實作](https://github.com/Yijunmaverick/CartoonGAN-Test-Pytorch-Torch)
- [Stanford Dogs 資料集](https://www.kaggle.com/datasets/jessicali9530/stanford-dogs-dataset)


