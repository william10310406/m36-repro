# 每一步共用的設定與小工具。各步驟腳本開頭用 source 載入，不單獨執行。
set -e
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # 下載下來的專案資料夾
RC="$HOME/repro_check"        # Ubuntu 裡的工作資料夾，所有東西都放這裡：
                              #   original/ 學長的原始資料   venv/ Python 環境
                              #   out/ 每一步的結果          logs/ 每支程式的完整輸出
PKG="$RC/repro_package"       # 程式（每次從專案複製一份過來）
SCR="$PKG/scripts"
PY="$RC/venv/bin/python"
LOGS="$RC/logs"
export PATH="$HOME/.local/bin:$PATH"
export RC MPLBACKEND=Agg PYTHONUNBUFFERED=1   # RC：程式靠它找資料和輸出位置；Agg：畫圖直接存檔；UNBUFFERED：輸出馬上顯示

bar() { printf '%70s\n' '' | tr ' ' '='; }

# 印出這一步的標題和說明（說明就是腳本開頭 #: 開頭的那幾行）
header() {
  echo; bar; echo "$1"; bar
  sed -n 's/^#: \{0,1\}//p' "$0"
  echo
}

# 這一步需要前面某一步的結果；沒有就停下來，說要先跑哪一步
need() {  # need <檔案> <步驟編號>
  [ -e "$1" ] || { echo "缺少 $1"; echo "請先執行第 $2 步（分步執行資料夾裡的 $2_*.bat），再跑這一步。"; exit 1; }
}

# 把專案裡的程式複製到工作資料夾（每次整份換新，確保用的是這次下載的版本）
sync_pkg() {
  rm -rf "$PKG"; mkdir -p "$RC" "$LOGS"
  cp -r "$REPO/repro_package" "$RC/"
}

# 跑一支程式：畫面即時顯示，同時存到 logs/<名稱>.log
run() {  # run <程式.py> [參數...]
  local name="${1%.py}" t0=$SECONDS
  echo "\$ python $*"
  set +e
  (cd "$SCR" && "$PY" "$@") 2>&1 | tee "$LOGS/$name.log"
  local rc=${PIPESTATUS[0]}
  set -e
  echo "[耗時] $((SECONDS - t0)) 秒"
  [ "$rc" -eq 0 ] || { echo "$1 失敗（結束碼 $rc），完整輸出在 $LOGS/$name.log"; exit 1; }
}

# 拿這一步的結果和論文的數字逐項比對
check() {  # check S1 [S2 ...]
  echo "\$ 對答案 $*"
  (cd "$SCR" && "$PY" check.py "$@")
}
