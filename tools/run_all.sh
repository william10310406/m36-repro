#!/bin/bash
# 由 一鍵重現.bat 在 WSL 的 Ubuntu 裡呼叫：準備環境與資料 → 照順序執行整份 notebook（和在 Jupyter 按 Run All 相同）。
# 也可以在 Ubuntu 裡直接跑：bash tools/run_all.sh
set -e
REPO="$(cd "$(dirname "$0")/.." && pwd)"
NB="$HOME/repro_check/repro_package/重現教學_本機_CPU.ipynb"
export PATH="$HOME/.local/bin:$PATH"

echo "== 準備環境與資料"
NO_LAB=1 bash "$REPO/repro_package/start.sh"

echo "== 開始執行 notebook"
cd "$HOME/repro_check/repro_package"
uvx --python 3.12 --from nbclient==0.11.0 --with nbformat==5.11.1 --with ipykernel==7.4.0 python "$REPO/tools/run_notebook.py" "$NB"

echo
echo "結果：$HOME/repro_check/out/summary.md"
echo "已執行的 notebook：${NB%.ipynb}_已執行.ipynb"
