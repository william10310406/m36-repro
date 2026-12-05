#!/bin/bash
#: 訓練 8 個變體。每個變體只改 M36 的一個零件，其他完全一樣（同樣的資料切法、種子、訓練設定）：
#:   B1a  LSTM 換成逐格 Dense（沒有「沿距離傳遞」的記憶）：檢驗 LSTM 是不是效能的來源
#:   B1b  LSTM 換成 SimpleRNN；B1c  換成 GRU：換別種會記憶的層
#:   B1d  Akhtar 論文的逐格小網路（19→50→50→1，4,001 個參數）：學長參考的原始做法
#:   B4   Flatten＋全連接換成「每格共用的輸出」（每格只看自己附近）：檢驗模型是不是記住了「人常站在哪幾格」
#:   B4b  同 B4，但加寬到和 M36 一樣多的參數：排除「只是模型變小」的解釋
#:   A1a  每幀各自 min-max 縮放 → 整個訓練集共用一組 min-max
#:   A1b  取 log 後，用訓練集的平均和標準差標準化
#: 快速版 8×5 = 40 個模型，完整版 8×25 = 200 個。和上一步一樣會先印粗估時間；中途關掉，重跑會接著跑。
source "$(dirname "$0")/ab_common.sh"
header "消融實驗 第 6 步（共 11 步）：訓練 8 個變體"
need "$OUT_AB/check0.json" 4
sync_ab
pick_seeds; pick_workers
echo
"$PY" "$ASCR/ab_runs.py" estimate --variants "$VARIANTS8" --seeds "$SEEDS" --workers "$WORKERS"
echo
echo "--- 訓練（每個模型的完整輸出在 $LOGS/step6/<變體>_f*_s*.log）"
arun step6_launch ab_launch.py --variants "$VARIANTS8" --folds 0-4 --seeds "$SEEDS" --workers "$WORKERS" --threads $THREADS --tag step6
echo
echo "--- 和 A100 比對每個模型的訓練過程"
"$PY" "$ASCR/ab_runs.py" compare --variants "$VARIANTS8" --seeds "$SEEDS"
