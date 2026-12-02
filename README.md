# M36 論文結果重現（FMCW 雷達 LSTM 偵測器）

重新跑出學長碩士論文（LSTM 取代 CFAR、M36 模型、Int8 TFLite）裡的數字，並和論文逐項比對，共 133 項。

需要：Windows 10/11、網路、C 槽約 18 GB 可用空間（資料下載 7.3 GB 解開時暫時要兩倍，Python 環境約 1.4 GB）。不需要顯卡，全程用 CPU。

## 下載這個專案

- 執行：本頁右上 **Code → Download ZIP**，解壓縮到桌面（或用 `git clone`）。
- 預期結果：資料夾裡有 `一鍵重現.bat`、`打開notebook.bat`、`repro_package/`、`tools/`。

## 用法一：雙擊跑完

- 執行：雙擊 `一鍵重現.bat`。
- 第一次用：電腦沒有 Ubuntu 的話會先安裝，跳出「是否允許變更」按「是」。
  - 電腦連 WSL 都沒有時，會先裝 WSL：照視窗指示重開機，再雙擊一次 `一鍵重現.bat`。
  - 接著裝 Ubuntu：在跳出的 Ubuntu 視窗設帳號密碼（需要的話再重開機），再雙擊一次 `一鍵重現.bat`。
- 會輸出：下載資料、裝套件，接著照順序執行 notebook 每一格，每格的說明和輸出都印在視窗裡。
- 預期結果：最後印出
  ```
  133 項：在誤差內 121、不在誤差內 9、缺 0、只記錄 3
  結果：和已知的 9 個不符完全一樣，重現完成。
  ```
- 結果檔：Ubuntu 裡的 `~/repro_check_auto/out/summary.md`（檔案總管網址列輸入 `\\wsl$` 找得到）。另存一份已執行的 notebook：`~/repro_check_auto/repro_package/重現教學_本機_CPU_已執行.ipynb`。
- 每次雙擊都會清掉上次一鍵執行的結果，從頭跑一次（資料和 Python 環境保留，不會重新下載）。

## 用法二：在 Jupyter 一步一步看

- 執行：雙擊 `打開notebook.bat`（第一次一樣會先裝 Ubuntu、下載資料）。
- 預期結果：瀏覽器打開 `重現教學_本機_CPU.ipynb`。沒打開就把視窗裡 `http://localhost:8888/...` 那行貼到瀏覽器。視窗不要關。
- 執行：一格一格按 Shift+Enter，或 **Run → Run All Cells**。每格下面寫了預期結果。

兩種用法執行的是同一份 notebook，結果相同。兩者用不同的工作資料夾（一鍵：`~/repro_check_auto`；notebook：`~/repro_check`），先跑哪一個都不影響另一個；資料只下載一次，兩邊共用。

## 出錯時

- 會停在出錯的那一格。把視窗（或那一格）最後一段輸出截圖給負責人。
- 下載中斷：再雙擊一次，會接著下載。

## 說明

- 9 項「不在誤差內」是已知的論文與檔案不一致（例如論文寫 1000 幀、檔案是 1113 幀），每項出處見 `repro_package/expected_values.csv`。
- 範圍是 SOP 的 S1–S9。S0（雷達韌體）、S10（MCU 部署）沒有檔案，無法重現。
- 環境版本固定：Python 3.10.22、tensorflow-cpu 2.11.0（`repro_package/requirements.txt`）。
- 資料（學長的 `original/python`、`original/matlab`，669 個檔）放在 Google Drive，由 `tools/get_data.sh` 自動下載，`tools/data_sources.txt` 記錄位置與 SHA-256；notebook 的 B2 會再逐檔核對。
- 執行時間依電腦而定，還沒有 Windows 電腦的實測數字。
