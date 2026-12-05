#!/bin/bash
#: 用學長的切法重訓 M36 和 8 個變體（變體和第 6 步相同）。訓練設定照學長：前 80% 訓練、固定 150 輪、
#: 沒有驗證集、沒有早停；其他（特徵、網路、種子、3 執行緒、確定性模式）和第 5、6 步相同。
#: 快速版 9 個模型，完整版 45 個。每個模型比依錄製段的久（A100 上 B1a 約 8 分鐘、M36 約 50 分鐘、B4b 約 100 分鐘）。
#: 訓練完會把每個模型的 6 個數字和 A100 的同一個模型比對；換一台電腦「不同」是正常的，要看的是第 11 步。
#: 中途關掉，重跑會從沒做完的模型接著跑。
source "$(dirname "$0")/ab_common.sh"
header "消融實驗 第 10 步（共 11 步）：學長切法下重訓 M36 和 8 個變體"
need "$OUT_AB/check0.json" 4
sync_ab
pick_seeds; pick_workers
echo
echo "--- A100 上每個模型花多久（3 執行緒、同時 15 個）"
"$PY" - "$EXP/origsplit/runs_origsplit_A100.csv" <<'PYEOF'
import csv, sys, collections
t = collections.defaultdict(list)
for r in csv.DictReader(open(sys.argv[1])):
    t[r['variant']].append(float(r['train_seconds']) / 60)
for v, x in t.items():
    print(f'  {v:18s} 平均 {sum(x) / len(x):6.1f} 分鐘')
PYEOF
echo "  這台電腦同時跑 $WORKERS 個；最慢的 B4b 決定總時間，粗估是 A100 的 1～2 倍。"
echo
echo "--- 訓練（每個模型的完整輸出在 $LOGS/origsplit/<變體>_s<種子>.log）"
arun step10_orig_launch ab_launch_orig.py --variants "base,$VARIANTS8" --seeds "$SEEDS" --workers "$WORKERS" --threads $THREADS
echo
echo "--- 每個模型和 A100 比對，並彙整成表（$OUT_AB/origsplit/table_origsplit_nn.csv）"
arun step10_orig_compare ab_compare_orig.py --seeds "$SEEDS" --ref "$EXP/origsplit/per_model_origsplit.csv"
