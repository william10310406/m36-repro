#!/bin/bash
# 準備環境：裝 uv（沒有才裝）→ 把 repro_package 複製到 Ubuntu 家目錄 ~/repro_check → 資料沒有就從 Google Drive 下載
# → 開 Jupyter Lab（NO_LAB=1 時不開，給 一鍵重現.bat 用）。
# 用法：bash <repo 資料夾>/repro_package/start.sh
# 開了 Jupyter 之後，這個視窗在跑 notebook 的期間不要關。
set -e
REPO="$(cd "$(dirname "$0")/.." && pwd)"
DST="$HOME/repro_check"

export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
  echo "== 安裝 uv"
  command -v curl >/dev/null || sudo apt-get install -y curl
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
uv --version

mkdir -p "$DST"
if [ "$REPO" != "$DST" ]; then
  echo "== 複製 repro_package 到 $DST"
  cp -ru "$REPO/repro_package" "$DST/"
fi

if [ -d "$DST/original/python" ] && [ -d "$DST/original/matlab" ]; then
  echo "資料已在 $DST/original"
else
  bash "$REPO/tools/get_data.sh" "$DST" "$REPO/tools/data_sources.txt"
fi

cd "$DST/repro_package"
[ -n "${NO_LAB:-}" ] && exit 0

# WSL：用 Windows 的瀏覽器自動打開
if command -v explorer.exe >/dev/null; then export BROWSER=explorer.exe; fi
echo "== 開 Jupyter Lab（瀏覽器沒有自動打開的話，複製下面印出的 http://localhost:8888/... 網址貼到瀏覽器）"
exec uvx --from jupyterlab jupyter lab --ServerApp.use_redirect_file=False 重現教學_本機_CPU.ipynb
