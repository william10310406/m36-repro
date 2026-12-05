#!/bin/bash
#: 讓傳統 CFAR 也「調參數」，和神經網路公平比較（E1）。
#: CFAR 判斷一格有沒有人的方法：拿這一格的功率，除以旁邊「參考格」的平均（或排序後的某一個），超過門檻就算有人。
#: 學長的比較用固定的 18 個參考格、6 個保護格，但 M36 是從 36 組設定裡挑出來的，這樣不公平。
#: 這一步讓 CFAR 也在驗證集上挑：參考格 8～54、保護格 0～6（OS 再加排序位置），每一折挑驗證集上最好的，
#: 再原封不動套到考試的錄製段和會議室。（揭露：參考格的範圍是看了前兩輪「挑到邊界」之後才擴大的。）
#: CFAR 沒有隨機性，所以數字應該和 A100 完全相同。A100 上約 2 分鐘。
source "$(dirname "$0")/ab_common.sh"
header "消融實驗 第 7 步（共 11 步）：CFAR 也在驗證集上挑參數"
need "$OUT_AB/check0.json" 4
sync_ab
rm -rf "$OUT_AB/cfar_tune"
echo "--- CFAR 調參（每折每種 CFAR 印兩行：tuned＝挑出來的、default_18_6＝原本固定的；最後 6 行是總表）"
echo "    應該（A100）：CA 調參 走廊 56.89／會議室 39.04；GOCA 調參 55.27／36.63；OS 調參 43.32／28.34；固定 18/6 的 CA 28.63、GOCA 25.79、OS 34.35"
arun step7_cfar_tune ab_cfar_tune.py
echo
echo "--- 和 A100 比對（應該完全相同）"
if diff <(cut -d, -f1-5 "$EXP/table_cfar_tuned.csv") <(cut -d, -f1-5 "$OUT_AB/cfar_tune/table_cfar_tuned.csv"); then
  echo "和 A100 完全相同"
else
  echo "和 A100 不同（上面 < 是 A100、> 是這台）：把 $LOGS/step7_cfar_tune.log 給負責人"
fi
