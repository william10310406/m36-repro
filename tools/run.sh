#!/bin/bash
# 由 .bat 在 WSL 的 Ubuntu 裡呼叫。
#   bash tools/run.sh all   一鍵重現：第 2 到第 8 步依序全部跑（第 1 步裝 Ubuntu 在 Windows 那邊做）
#   bash tools/run.sh 4     只跑第 4 步
set -e
STEPS="$(cd "$(dirname "$0")" && pwd)/steps"
if [ "$1" = all ]; then
  rm -rf "$HOME/repro_check/out" "$HOME/repro_check/logs"   # 一鍵重現每次都從頭跑；資料和 Python 環境保留
  for n in 2 3 4 5 6 7 8; do bash "$STEPS"/step${n}_*.sh; done
else
  bash "$STEPS"/step${1}_*.sh
fi
