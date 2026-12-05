@echo off
chcp 65001 >nul
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0..\..\tools\ablation_launcher.ps1" -Step 3
pause
exit /b

------------------------------------------------------------------
以上是程式，以下是說明（Windows 不會執行這一段，只是給人看的）
------------------------------------------------------------------

M36 消融實驗第 1 階段　第 3 步（共 11 步）：建立Python環境

建立一個獨立的 Python 3.10 環境，裝上學長當年用的套件版本（TensorFlow 2.11 等）。
版本全部固定在 repro_package/requirements.txt，和 A100 上驗收過的環境相同，
數字才對得起來。只用 CPU，不用顯卡：TF 2.11 不支援 50 系列顯卡，預期數字也都是 CPU 跑的。
第一次要下載套件，大約幾分鐘；之後再跑只會確認已經裝好。
和 M36 重現共用同一個 Python 環境（~/repro_check/venv）。

跑完後接著雙擊 4_檢查資料和程式.bat。

視窗裡每一步印出的「應該：…」，可以和 消融實驗/消融實驗執行步驟.md 對照。
