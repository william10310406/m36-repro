#!/bin/bash
#: 學長切法的結果和 A100 逐項比對，並檢查 3 個結論是否成立。
#: 第 9 步（M36 vs CFAR）應該和 A100 相同；第 10 步重訓的 9 個設定，換一台電腦會有一點不同，所以有容許誤差。
#: A100 的對照值只取這次跑的那幾個種子，所以快速版也有對照。
#: 注意：學長切法沒有做重抽樣信賴區間（每重抽一次都要在測試集上重畫 ROC、重定門檻），只看種子之間的標準差和配對差。
source "$(dirname "$0")/ab_common.sh"
header "消融實驗 第 11 步（共 11 步）：學長切法的彙整與對答案"
need "$OUT_AB/origsplit/table_origsplit.csv" 9
need "$OUT_AB/origsplit/table_origsplit_nn.csv" 10
sync_ab
pick_seeds
echo "--- 用 A100 的每模型結果、同樣的種子，重建 A100 的對照表"
arun step11_reference ab_compare_orig.py --seeds "$SEEDS" --from-per-model "$EXP/origsplit/per_model_origsplit.csv" --out "$OUT_AB/origsplit_A100_same_seeds"
echo
echo "--- 對答案"
"$PY" "$ASCR/ab_check_expected_orig.py" --mine "$OUT_AB/origsplit/table_origsplit_nn.csv" --ref "$OUT_AB/origsplit_A100_same_seeds/table_origsplit_nn.csv" \
  --full "$EXP/origsplit/table_origsplit_nn.csv" --cfar-mine "$OUT_AB/origsplit/table_origsplit.csv" --cfar-ref "$EXP/origsplit/table_origsplit.csv" \
  --seeds "$SEEDS" --out "$OUT_AB/summary_origsplit.md" | tee "$LOGS/step11_check.log"
