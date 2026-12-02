#!/bin/bash
#: 用學長訓練好的 M36 模型和三種傳統 CFAR 偵測測試資料，算出論文第 4 章的表和圖。
#: 偵測效果看三個數字：PD（有人時抓到的比例，越高越好）、PFA（沒人卻說有人的比例，越低越好）、
#: PTA（判斷正確的比例）。
#:   S6 走廊資料：表 4.4、圖 4.6、4.7、4.9–4.14。
#:   S9 走廊＋會議室合併的資料（4.4 節）。
#: 結果圖在 Ubuntu 的 ~/repro_check/out/s6/。
source "$(dirname "$0")/common.sh"
header "第 5 步（共 8 步）：評估偵測效果（S6、S9）"
need "$PY" 3
need "$RC/out/s4/result.json" 4
need "$RC/out/s5/result.json" 4
sync_pkg
rm -rf "$RC"/out/s6 "$RC"/out/s9

echo "--- S6a 表 4.4"
run s6a_table44.py
echo "--- S6b M36 在不同門檻下的效果，再套上 CFAR"
run s6b_m36_eval.py
echo "--- S6c 傳統 CFAR 的 ROC 曲線"
run s6c_classic_cfar.py
echo "--- S6d 圖 4.6"
run s6d_fig4_6.py
echo "--- S6 對答案（應該：44 項，在誤差內 38、不在誤差內 6；6 個都是已知不符）"
echo "    M36 門檻 0.5 應該是 PD 94.27、PFA 0.09、PTA 89.49（表 4.4）"
check S6
echo
echo "--- S9 走廊＋會議室（應該：11 項，在誤差內 10、只記錄 1；PD 92.04、PFA 0.14、PTA 83.72）"
run s9_combined_eval.py
check S9
