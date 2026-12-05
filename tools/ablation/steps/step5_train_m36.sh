#!/bin/bash
#: 訓練基準模型 M36（學長的最終模型，什麼都不改）。後面每個變體都要和它比。
#: 切資料的方式是「依錄製段 5 折交叉驗證」：15 段走廊錄製分成 5 組，每次 1 組考試、1 組挑門檻和決定何時停、其餘 3 組訓練，輪 5 次。
#: 同一段錄製不會同時出現在訓練和考試，這是和學長原本做法（每段前 80% 訓練、後 20% 考試）最大的不同。
#: 快速版：1 個種子 × 5 折 = 5 個模型；完整版：5 個種子 × 5 折 = 25 個（種子＝隨機起點，不同種子訓練出來的模型會有點不同）。
#: 這一步和下一步最久，會先印出粗估的時間；中途關掉沒關係，重跑會從沒做完的模型接著跑。
#: 每做完一個模型印一行「完成 base_f0_s1（xx 分）進度 1/5」。最後應該印出 ALL_DONE。
source "$(dirname "$0")/ab_common.sh"
header "消融實驗 第 5 步（共 11 步）：訓練基準模型 M36"
need "$OUT_AB/check0.json" 4
sync_ab
pick_seeds; pick_workers
echo
"$PY" "$ASCR/ab_runs.py" estimate --variants base --seeds "$SEEDS" --workers "$WORKERS"
echo
echo "--- 訓練（每個模型的完整輸出在 $LOGS/step5/base_f*_s*.log）"
arun step5_launch ab_launch.py --variants base --folds 0-4 --seeds "$SEEDS" --workers "$WORKERS" --threads $THREADS --tag step5
echo
echo "--- 和 A100 比對每個模型的訓練過程（同一種 CPU 會完全相同；不同 CPU 出現「不同」是正常的）"
"$PY" "$ASCR/ab_runs.py" compare --variants base --seeds "$SEEDS"
