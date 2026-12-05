#!/bin/bash
#: 彙整成結果表，並和 A100 的結果逐項比對。
#: 每個變體：走廊的偵測率 PD（門檻在驗證集上定在誤報率 1%）、和 M36 的差（同一個種子配對相減）、
#: 用 15 段考試錄製重抽樣 2,000 次得到的 95% 信賴區間、會議室 SF736 的 PD。
#: 和 A100 比對時，只拿 A100 同樣那幾個種子的結果來比，所以快速版也有對照。
#: 神經網路換一台電腦數字會有一點不同，所以有容許誤差；CFAR 應該完全相同。
#: 最後檢查第 1 階段報告的 4 個結論在你的結果上是否仍然成立。
source "$(dirname "$0")/ab_common.sh"
header "消融實驗 第 8 步（共 11 步）：彙整與對答案"
need "$OUT_AB/cfar_tune/table_cfar_tuned.csv" 7
sync_ab
pick_seeds
echo
echo "--- 彙整這台電腦的結果（$OUT_AB/compare/table_ablation.csv）"
arun step8_compare ab_compare.py --variants "$VARIANTS8" --seeds "$SEEDS" --workers "$(( $(nproc) < 8 ? $(nproc) : 8 ))"
echo
echo "--- 用 A100 的計數、同樣的種子，重建 A100 的對照表（不用模型，幾十秒）"
arun step8_reference ab_compare.py --variants "$VARIANTS8" --seeds "$SEEDS" --from-counts "$EXP/counts.csv" --out "$OUT_AB/compare_A100_same_seeds"
echo
echo "--- 對答案"
"$PY" "$ASCR/ab_check_expected.py" --mine "$OUT_AB/compare/table_ablation.csv" --ref "$OUT_AB/compare_A100_same_seeds/table_ablation.csv" \
  --full "$EXP/table_ablation.csv" --cfar-mine "$OUT_AB/cfar_tune/table_cfar_tuned.csv" --cfar-ref "$EXP/table_cfar_tuned.csv" \
  --seeds "$SEEDS" --out "$OUT_AB/summary.md" | tee "$LOGS/step8_check.log"
