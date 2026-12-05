#!/bin/bash
#: 訓練之前先檢查：消融程式從雷達 IQ 重新算出來的特徵和標籤，是不是和學長存下來的檔案一模一樣。
#: 消融實驗每次只改一個零件，所以「什麼都不改」的版本必須和學長的完全相同，比較才有意義。
#:   1. 23 段錄製（走廊 15 段、會議室 SF736 8 段）：特徵和標籤逐位元相同（每一個數字都一樣）。
#:   2. 用另一種寫法（學長的迴圈寫法）算 CFAR 視窗，結果相同。
#:   3. 消融計畫的 20 個變體都建得出模型，印出參數量。
#: 不訓練，只要幾分鐘。最後應該印出 ALL_OK。
source "$(dirname "$0")/ab_common.sh"
header "消融實驗 第 4 步（共 11 步）：檢查資料和程式"
need "$PY" 3
need "$DATA_IQ/Rx1_bg_IQ_1m.mat" 2
sync_ab
(cd "$ASCR" && "$PY" -c "
import sys, ab_common as A
m = [n for n in A.C.CORRIDOR + A.C.SF736 if not A._iq_path(n).exists()]
print('IQ 資料：', A.C.DATA_IQ, '；要用的 23 段', '都在' if not m else '缺 ' + str(m))
sys.exit(1 if m else 0)") || { echo "缺 IQ 檔：重跑第 2 步"; exit 1; }
echo
echo "--- 檢查（應該：23 段都「特徵相同 標籤相同」、視窗索引「全部相同」、20 個變體「數值正常」，最後 ALL_OK）"
echo "    M36（base）的參數應該是 35976"
arun step4_check0 ab_check0.py
grep -q '^ALL_OK' "$LOGS/step4_check0.log" || { echo "檢查沒有通過：把 $LOGS/step4_check0.log 給負責人"; exit 1; }
echo "第 4 步完成：ALL_OK"
