#!/bin/bash
#: 從這一步開始（第 9～11 步）改用學長的資料切法：每段走廊錄製前 80% 的幀訓練、後 20% 的幀測試（學長 LSTM_norm.py 第 87–91 行）。
#: 同一段錄製前後的幀幾乎一樣，等於考古題；這三步是為了說明學長的 98.8% 怎麼來的，以及在這個切法下消融的結論會怎麼變。
#: 照學長的做法，門檻和 CFAR 的設定都在測試集（後 20%）上挑。
#: 這一步：學長的 M36 模型檔 vs CFAR（固定 18/6，和參考格 8～54、保護格 0～6 裡挑出來的設定）。
#: 沒有訓練、沒有隨機性，數字應該和 A100 相同。A100 上約 2 分鐘。
source "$(dirname "$0")/ab_common.sh"
header "消融實驗 第 9 步（共 11 步）：學長切法下的 M36 vs CFAR"
need "$OUT_AB/check0.json" 4
sync_ab
M36="$DATA_PY/LSTM_norm_model36_epoch150.h5"
need "$M36" 2
rm -f "$OUT_AB/origsplit/table_origsplit.csv" "$OUT_AB/origsplit/per_config.csv"
echo "--- 應該（A100）：M36 後 20% 98.81；CA-CFAR 固定 18/6 28.54、調參 51.71（54/0）；GOCA 調參 49.64；OS 調參 41.06"
arun step9_orig_cfar ab_origsplit_cfar.py --model "$M36"
echo
echo "--- 和 A100 比對（應該相同）"
"$PY" - "$EXP/origsplit/table_origsplit.csv" "$OUT_AB/origsplit/table_origsplit.csv" <<'PYEOF'
import csv, sys
ref, mine = (list(csv.DictReader(open(p))) for p in sys.argv[1:3])
worst, txt_ok = 0.0, len(ref) == len(mine)
for r, m in zip(ref, mine):
    for k, v in r.items():
        try:
            worst = max(worst, abs(float(v) - float(m[k])))
        except ValueError:
            txt_ok &= (v == m[k])
print('和 A100 相同' if txt_ok and worst < 1e-6 else f'和 A100 不同（數字最多差 {worst:.2e}，挑到的設定{"相同" if txt_ok else "不同"}）：把 logs/step9_orig_cfar.log 給負責人')
PYEOF
