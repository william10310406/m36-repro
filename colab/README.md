# Colab 筆記本：看懂 M36、跑消融實驗、逐支看懂學長的程式

九本筆記本，點下面的連結就會在 Google Colab 打開，**不用在自己電腦安裝任何東西**（需要 Google 帳號）。打開後從上往下按每一格左邊的 ▶ 執行；每一格前面都有白話說明。

| 筆記本 | 內容 | 在 Colab 打開 | 時間 |
|---|---|---|---|
| **M36 模型解說與消融實驗** | 用真實資料和圖，一步一步解釋最終模型 M36（從雷達 IQ 到 56 個輸出機率），標出論文和程式不一致的地方；第二部分是消融實驗，每個變體都可以切換、重跑 | [打開](https://colab.research.google.com/github/william10310406/m36-repro/blob/colab/colab/M36_%E6%A8%A1%E5%9E%8B%E8%A7%A3%E8%AA%AA%E8%88%87%E6%B6%88%E8%9E%8D%E5%AF%A6%E9%A9%97.ipynb) | 解說部分約 5 分鐘；消融實驗每個模型約 1–3 分鐘（GPU） |
| **M36 消融實驗第 1 階段（執行步驟）** | 研究室包 `消融實驗/` 的 Colab 版：同一份程式（`ablation_package/scripts/`）。A 部分依錄製段 5 折：檢查資料、示範訓練並和 A100 比對、CFAR 調參、重建完整結果表；B 部分學長的切法（前 80% 訓練、後 20% 測試）：M36 vs CFAR、示範訓練、重建結果表、兩種切法並排。每一格之前寫明要按哪裡、要等多久、正常會看到什麼 | [打開](https://colab.research.google.com/github/william10310406/m36-repro/blob/colab/colab/M36_%E6%B6%88%E8%9E%8D%E5%AF%A6%E9%A9%97%E7%AC%AC1%E9%9A%8E%E6%AE%B5_%E5%9F%B7%E8%A1%8C%E6%AD%A5%E9%A9%9F.ipynb) | 準備約 5 分鐘；不含訓練約 15–30 分鐘；每個示範模型約 5–20 分鐘（CPU） |
| **M36 消融實驗第 1 階段** | 同上一本，程式格完全相同，說明比較精簡 | [打開](https://colab.research.google.com/github/william10310406/m36-repro/blob/colab/colab/M36_%E6%B6%88%E8%9E%8D%E5%AF%A6%E9%A9%97%E7%AC%AC1%E9%9A%8E%E6%AE%B5.ipynb) | 同上 |
| **M36 消融實驗第 2 階段（執行步驟）** | 第 2 階段的 11 個變體：CFAR 視窗大小（A2）、多幀輸入（B2）、BN／tanh（B3）、訓練標籤（C1、C2）。同一份程式；A 部分依錄製段：示範訓練並和 A100 比對、重建完整結果表（規則 a、c）；B 部分學長切法：示範訓練（選做）、重建結果表、兩種切法並排；C 部分對照實驗「CFAR 也看多幀」：標籤跳格檢查、重跑多幀 CFAR（選做）、和 LSTM 同表比較。每一格之前寫明要按哪裡、要等多久、正常會看到什麼 | [打開](https://colab.research.google.com/github/william10310406/m36-repro/blob/colab/colab/M36_%E6%B6%88%E8%9E%8D%E5%AF%A6%E9%A9%97%E7%AC%AC2%E9%9A%8E%E6%AE%B5_%E5%9F%B7%E8%A1%8C%E6%AD%A5%E9%A9%9F.ipynb) | 準備約 5 分鐘；不含訓練約 15 分鐘；示範模型約 10–30 分鐘（CPU） |
| **M36 消融實驗第 2 階段** | 同上一本，程式格完全相同，說明比較精簡 | [打開](https://colab.research.google.com/github/william10310406/m36-repro/blob/colab/colab/M36_%E6%B6%88%E8%9E%8D%E5%AF%A6%E9%A9%97%E7%AC%AC2%E9%9A%8E%E6%AE%B5.ipynb) | 同上 |
| **M36 消融實驗報告（執行步驟）** | meeting 報告用：神經網路與 LSTM 入門（M36 和變體用到的每一種層、參數量和 A100 對答案）、實驗方法、第 1、2 階段結果、兩種切法、多幀 CFAR 對照、結論與要揭露的事、參考文獻。不訓練模型，數字全部從 `ablation_package/expected/` 讀出；每張圖表下面有「出處」連結（結果檔、程式行號）。每一格之前寫明要按哪裡、要等多久、正常會看到什麼、口頭重點 | [打開](https://colab.research.google.com/github/william10310406/m36-repro/blob/colab/colab/M36_%E6%B6%88%E8%9E%8D%E5%AF%A6%E9%A9%97%E5%A0%B1%E5%91%8A_%E5%9F%B7%E8%A1%8C%E6%AD%A5%E9%A9%9F.ipynb) | 約 3–5 分鐘（CPU 即可） |
| **M36 消融實驗報告** | 同上一本，程式格完全相同，上台用的精簡版 | [打開](https://colab.research.google.com/github/william10310406/m36-repro/blob/colab/colab/M36_%E6%B6%88%E8%9E%8D%E5%AF%A6%E9%A9%97%E5%A0%B1%E5%91%8A.ipynb) | 同上 |
| **學長程式：Python 包逐支解說與執行** | 學長 Python 包的 19 個程式檔，每支說明用途、位置、直接執行會怎樣、容易誤解的地方，並用學長當年的環境（Python 3.10 + TensorFlow 2.11）實際執行 | [打開](https://colab.research.google.com/github/william10310406/m36-repro/blob/colab/colab/%E5%AD%B8%E9%95%B7%E7%A8%8B%E5%BC%8F_Python%E5%8C%85_%E9%80%90%E6%94%AF%E8%A7%A3%E8%AA%AA%E8%88%87%E5%9F%B7%E8%A1%8C.ipynb) | 準備約 5 分鐘；全部跑完約 1 小時 |
| **學長程式：MATLAB 包逐支解說與執行** | 學長 MATLAB 包的 31 個程式檔，同上；能跑的用 Octave（免費的 MATLAB 相容軟體）實際執行，並和學長存下的結果檔比對 | [打開](https://colab.research.google.com/github/william10310406/m36-repro/blob/colab/colab/%E5%AD%B8%E9%95%B7%E7%A8%8B%E5%BC%8F_MATLAB%E5%8C%85_%E9%80%90%E6%94%AF%E8%A7%A3%E8%AA%AA%E8%88%87%E5%9F%B7%E8%A1%8C.ipynb) | 準備約 5 分鐘；全部跑完約 20–30 分鐘 |

## 資料從哪裡來

- 第一本和《消融實驗第 1、2 階段》只用這個資料夾裡的 `data/`（約 3 MB：23 段錄製的 IQ、16 段原始 IQ、M36 的 `.h5` 與三個 `.tflite`），筆記本第 0 步會自動從 GitHub 抓下來。
- 第二、三本要用學長完整的兩個資料包（Python 包 2.8 GB、MATLAB 包 5.1 GB），筆記本會自動從 Google Drive 下載並核對 SHA-256（和上一層 `tools/data_sources.txt` 相同）。

## 檔案

| 檔案 | 用途 |
|---|---|
| `m36lab.py` | 第一本用的程式庫：讀資料、特徵、標籤、建模型、訓練、評估、消融變體設定 |
| `senior.py` | 第二、三本用的工具：下載資料、建立學長當年的環境、在複本裡執行學長的程式、印出改了哪幾行、列出寫了哪些檔 |
| `requirements_tf211.txt` | 學長當年的 Python 環境（版本全部寫死） |
| `octave_shims/` | Octave 沒有的 MATLAB 函式的相容檔：`findpeaks`、`xline`、`phased.CFARDetector`；`pause` 在 Colab 上不停 |
| `runtime/sitecustomize.py` | 執行學長的 `.py` 時，把 `plt.show()` 改成存圖（Colab 背後沒有螢幕） |
| `rt_common.py`、`ft_port.py` | 從重現套件複製來的共用函式 |
| `tools/build_nb*.py` | 產生九本筆記本的程式（`build_nb4.py`、`build_nb5.py` 產生消融實驗第 1、2 階段各兩本，`build_nb6.py` 產生消融實驗報告兩本；它執行的程式在上一層的 `ablation_package/scripts/`）（改筆記本請改這裡再重新產生）；`tools/cards.json` 是第二、三本的說明文字 |
| `tools/run_nb_test.py` | 在自己的機器上整本執行一次做測試 |

## 驗證到哪裡

前三本都在一台 Linux 機器上用和 Colab 相同的版本（Python 3.12、TensorFlow 2.19）從頭到尾執行過，沒有錯誤；學長的程式用 Python 3.10 + TensorFlow 2.11、Octave 8.4。資料是真的從 Google Drive 下載並核對 SHA-256。

## 改筆記本

不要直接在 Colab 改完存回來；改 `tools/build_nb1.py`（或 2、3）再執行 `python tools/build_nb1.py` 重新產生，這樣說明文字和程式才會一致。
