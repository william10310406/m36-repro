#!/bin/bash
#: 把 M36 轉成可以放進微控制器（Cortex-M4）的 TFLite 格式，並做 Int8 量化，對應論文第 5 章表 5.1。
#: 量化是把模型裡的小數改用 8 位元整數存，模型變小、在小晶片上跑得動，代價是準確度可能掉一點。
#:   S7 轉檔：Float32（不量化）、Int8 全量化、選擇性量化三種，檢查檔案大小。
#:   S8 用轉好的模型重新偵測一次，看 PD／PFA／PTA 掉了多少。
source "$(dirname "$0")/common.sh"
header "第 6 步（共 8 步）：轉 TFLite、Int8 量化（S7、S8）"
need "$PY" 3
need "$RC/out/s6/y_pred_m36.npy" 5
sync_pkg
rm -rf "$RC"/out/s7 "$RC"/out/s8

echo "--- S7 轉檔（應該：6 項，在誤差內 6；大小 149372／51520／46024 bytes）"
run s7_convert_tflite.py
check S7
echo
echo "--- S8 用 TFLite 模型評估（應該：18 項，在誤差內 15、不在誤差內 2、只記錄 1）"
echo "    選擇性量化應該是 PD 93.42、PFA 0.09、PTA 88.24（表 5.1）；S8-02、S8-10 是已知不符"
run s8_tflite_eval.py
check S8
