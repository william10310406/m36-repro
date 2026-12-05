#!/bin/bash
# 消融實驗第 1 階段：由 消融實驗/ 裡的 .bat 在 WSL 的 Ubuntu 裡呼叫。
#   bash tools/ablation/run.sh all   一鍵：第 2 到第 11 步依序全部跑（第 9～11 步是學長的切法）（第 1 步裝 Ubuntu 在 Windows 那邊做）
#   bash tools/ablation/run.sh 5     只跑第 5 步
# 種子數由環境變數 SEEDS 決定（.bat 會先問）：SEEDS=1 快速版、SEEDS=1-5 完整版。
# 和 M36 重現（一鍵重現.bat）不同，這裡「不會」清掉之前的訓練結果：訓練很久，中斷後重跑會從沒做完的模型接著跑。
# 想全部重來：在 Ubuntu 執行 rm -rf ~/repro_check/out_ablation
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
if [ "$1" = all ]; then
  for n in 2 3 4 5 6 7 8 9 10 11; do bash "$HERE/run.sh" $n; done
  exit 0
fi
case "$1" in
  2) bash "$HERE/../steps/step2_data.sh" ;;      # 下載資料：和 M36 重現共用（同一份 ~/repro_check/original）
  3) bash "$HERE/../steps/step3_python.sh" ;;    # Python 環境：和 M36 重現共用（同一個 ~/repro_check/venv）
  *) bash "$HERE"/steps/step${1}_*.sh ;;
esac
