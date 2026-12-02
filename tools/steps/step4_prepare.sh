#!/bin/bash
#: 把雷達原始資料整理成神經網路和 CFAR 要用的格式，並和論文的數字對答案。
#:   S1 檢查 IQ 資料。IQ 是雷達收到的原始訊號，這裡檢查錄製段數、幀數是否和論文一致（圖 3.2、3.5、3.6）。
#:   S2 做出 LSTM 的輸入 X 和答案 y（每段錄製前 80% 當訓練、後 20% 當測試）。
#:   S4 做出 CFAR 用的測試集。CFAR 是傳統的雷達偵測方法，這篇論文拿 LSTM 和它比。
#:   S5 算出三種傳統 CFAR（CA、GOCA、OS）的門檻。
#: 每個小步跑完會印「N 項：在誤差內 …」，和論文的數字逐項比對。
source "$(dirname "$0")/common.sh"
header "第 4 步（共 8 步）：準備資料（S1、S2、S4、S5）"
need "$PY" 3
sync_pkg
rm -rf "$RC"/out/s1 "$RC"/out/s2 "$RC"/out/s4 "$RC"/out/s5   # 清掉上次這一步的結果，從頭跑

echo "--- S1 檢查 IQ 資料（應該：13 項，在誤差內 12、不在誤差內 1；S1-13 是已知不符）"
run s1_check_iq.py
check S1
echo
echo "--- S2 做 LSTM 的輸入和答案（應該：11 項，在誤差內 10、只記錄 1；訓練 11527、測試 2892）"
run s2_features_labels.py
check S2
echo
echo "--- S4 CFAR 測試集（應該：7 項，在誤差內 7）"
run s4_test_set.py
check S4
echo
echo "--- S5 傳統 CFAR 門檻（應該：14 項，在誤差內 14）"
echo "    出現 Killed 代表記憶體不夠，見 對照/說明.md 的「常見狀況」"
run s5_cfar_thresholds.py
check S5
