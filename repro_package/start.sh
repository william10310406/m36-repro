#!/bin/bash
# 準備環境：裝 uv（沒有才裝）→ 資料沒有就從 Google Drive 下載到 ~/repro_check/original
# → 把 repro_package 複製到工作資料夾 → 開 Jupyter Lab（NO_LAB=1 時不開，給 一鍵重現.bat 用）。
# 工作資料夾：一鍵重現.bat 用 ~/repro_check_auto（WORK_DIR）；沒設 WORK_DIR 時用 ~/repro_check（想自己開 Jupyter 一格一格看時用）。
# 兩邊的輸出（out/、logs/、venv/）分開，誰先跑都不影響另一邊；資料只放一份，auto 那邊用連結指過去。
# 用法：bash <repo 資料夾>/repro_package/start.sh
# 開了 Jupyter 之後，這個視窗在跑 notebook 的期間不要關。
set -e
REPO="$(cd "$(dirname "$0")/.." && pwd)"
DATA="$HOME/repro_check"                  # 資料（original/）放這裡，只下載一次
DST="${WORK_DIR:-$HOME/repro_check}"      # 這次的工作資料夾

export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
  echo "== 安裝 uv"
  command -v curl >/dev/null || sudo apt-get install -y curl
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
uv --version

mkdir -p "$DATA" "$DST"
if [ -d "$DATA/original/python" ] && [ -d "$DATA/original/matlab" ]; then
  echo "資料已在 $DATA/original"
else
  bash "$REPO/tools/get_data.sh" "$DATA" "$REPO/tools/data_sources.txt"
fi
if [ "$DST" != "$DATA" ]; then
  ln -sfn "$DATA/original" "$DST/original"   # 不複製 7 GB，用連結
fi

if [ "$REPO" != "$DST" ]; then
  echo "== 複製 repro_package 到 $DST"
  cp -ru "$REPO/repro_package" "$DST/"
fi

cd "$DST/repro_package"
[ -n "${NO_LAB:-}" ] && exit 0

# WSL：用 Windows 的瀏覽器自動打開
if command -v explorer.exe >/dev/null; then export BROWSER=explorer.exe; fi
echo "== 開 Jupyter Lab（瀏覽器沒有自動打開的話，複製下面印出的 http://localhost:8888/... 網址貼到瀏覽器）"
exec uvx --from jupyterlab jupyter lab --ServerApp.use_redirect_file=False 重現教學_本機_CPU.ipynb
