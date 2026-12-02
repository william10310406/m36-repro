# M36 論文結果重現（FMCW 雷達 LSTM 偵測器）

重新跑出學長碩士論文（LSTM 取代 CFAR、M36 模型、Int8 TFLite）裡的數字，並和論文逐項比對，共 133 項。

需要：Windows 10/11、網路、C 槽約 18 GB 可用空間。不需要顯卡，全程用 CPU。

## 步驟

1. 本頁右上 **Code → Download ZIP**，解壓縮到桌面。
2. 雙擊 `一鍵重現.bat`。
   - 第一次用會先安裝 WSL 和 Ubuntu。跳出「是否允許變更」按「是」；視窗要求重開機就重開機，然後再雙擊一次 `一鍵重現.bat`（可能要重複兩次）。Ubuntu 第一次打開會要你設帳號密碼，密碼打字時不會顯示。
   - 接著會下載資料（約 7.3 GB，只有第一次）、裝套件，然後照順序執行每一步，說明和輸出都印在視窗裡。視窗不要關。
3. 等視窗最後印出：
   ```
   133 項：在誤差內 121、不在誤差內 9、缺 0、只記錄 3
   結果：和已知的 9 個不符完全一樣，重現完成。
   ```
   看到這兩行就是成功。9 項「不在誤差內」是已知的，見 `對照/說明.md`。

結果檔在 Ubuntu 的 `~/repro_check_auto/out/summary.md`（檔案總管網址列輸入 `\\wsl$` 找得到）。每次雙擊都會從頭重跑一次，資料不會重新下載。

## 出錯或看不懂輸出時

先看 `對照/說明.md`：裡面有每個階段應該看到什麼、常見問題，以及一份完整的正常執行紀錄可以逐行對照。對照後還是不行，把視窗最後一段截圖給負責人。

## 檔案

- `一鍵重現.bat`、`tools/`：Windows 端與 Ubuntu 端的執行腳本
- `repro_package/重現教學_本機_CPU.ipynb`：實際執行的步驟（.bat 從第一格跑到最後一格）
- `repro_package/scripts/`：S1–S9 的程式；`expected_values.csv`：133 項預期值與出處
- `tools/data_sources.txt`：資料在 Google Drive 的位置與 SHA-256
- 環境版本固定：Python 3.10.22、tensorflow-cpu 2.11.0（`repro_package/requirements.txt`）
- 範圍是 SOP 的 S1–S9。S0（雷達韌體）、S10（MCU 部署）沒有檔案，無法重現。
