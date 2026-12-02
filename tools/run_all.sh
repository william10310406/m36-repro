#!/bin/bash
# 由 一鍵重現.bat 在 WSL 的 Ubuntu 裡呼叫：準備環境與資料 → 照順序執行整份 notebook（和在 Jupyter 按 Run All 相同）。
# 也可以在 Ubuntu 裡直接跑：bash tools/run_all.sh
# 用自己的工作資料夾 ~/repro_check_auto，和 打開notebook.bat 的 ~/repro_check 分開；每次都清掉上次的輸出從頭跑。
set -e
REPO="$(cd "$(dirname "$0")/.." && pwd)"
export WORK_DIR="$HOME/repro_check_auto"
NB="$WORK_DIR/repro_package/重現教學_本機_CPU.ipynb"
export PATH="$HOME/.local/bin:$PATH"

echo "== 準備環境與資料"
NO_LAB=1 bash "$REPO/repro_package/start.sh"

echo "== 清掉上次一鍵執行的輸出（out/、logs/），從頭跑；資料和 Python 環境保留"
rm -rf "$WORK_DIR/out" "$WORK_DIR/logs" "${NB%.ipynb}_已執行.ipynb"

echo "== 開始執行 notebook"
cd "$WORK_DIR/repro_package"
uvx --python 3.12 --from nbclient==0.11.0 --with nbformat==5.11.1 --with ipykernel==7.4.0 python "$REPO/tools/run_notebook.py" "$NB"

echo
echo "結果：$WORK_DIR/out/summary.md"
echo "已執行的 notebook：${NB%.ipynb}_已執行.ipynb"
