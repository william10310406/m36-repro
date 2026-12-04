# 消融實驗各步驟共用的設定。各步驟腳本開頭用 source 載入，不單獨執行。
# 先載入 M36 重現的共用設定（REPO、RC=~/repro_check、PY、LOGS、header、need、run…），再加上消融用的。
source "$(dirname "${BASH_SOURCE[0]}")/../../steps/common.sh"
ABP="$RC/ablation_package"          # 消融程式（每次從專案複製一份過來）
ASCR="$ABP/scripts"
EXP="$ABP/expected"                 # A100 上跑出來的對照值
export OUT_AB="$RC/out_ablation"    # 所有消融結果：<變體>/runs/B/f<折>_s<種子>_w1/、cache/、cfar_tune/、compare/、logs/
export DATA_PY="$RC/original/python"                 # 學長的 X/y .mat（只有第 4 步檢查用）
export DATA_IQ="$RC/original/matlab/正式實驗"        # 23 段 IQ（特徵、標籤、CFAR 都從這裡算）
export RT_SCRIPTS="$ASCR"
export LOGS="$OUT_AB/logs"
VARIANTS8="B1a_tddense,B1b_rnn,B1c_gru,B1d_mlp,B4_cellhead,B4b_cellhead174,A1a_globalminmax,A1b_logstd"
THREADS=3                           # 每個模型用 3 個執行緒（和 A100 相同；執行緒數不同，數字可能不同）

sync_ab() {
  rm -rf "$ABP"; mkdir -p "$OUT_AB" "$LOGS"
  cp -r "$REPO/ablation_package" "$RC/"
}

# 這次要跑哪些種子：.bat 問過的會放在環境變數 SEEDS；沒有就用上次記下的；都沒有就用快速版（種子 1）
pick_seeds() {
  if [ -n "$SEEDS" ]; then echo "$SEEDS" > "$OUT_AB/seeds.txt"
  elif [ -f "$OUT_AB/seeds.txt" ]; then SEEDS=$(cat "$OUT_AB/seeds.txt")
  else SEEDS=1; echo "$SEEDS" > "$OUT_AB/seeds.txt"; fi
  export SEEDS
  if [ "$SEEDS" = 1 ]; then echo "種子：1（快速版，每個變體 5 個模型）"; else echo "種子：$SEEDS（完整版，每個變體 25 個模型）"; fi
}

# 同時跑幾個模型：每個 3 執行緒；CPU 執行緒數 ÷ 3，且每個模型留 2 GB 記憶體（A100 實測每個約 1 GB）。可用環境變數 WORKERS 指定。
pick_workers() {
  local cpu mem
  cpu=$(( $(nproc) / THREADS )); mem=$(( $(awk '/MemTotal/ {print int($2/1024/1024)}' /proc/meminfo) / 2 ))
  WORKERS=${WORKERS:-$(( cpu < mem ? cpu : mem ))}
  [ "$WORKERS" -ge 1 ] || WORKERS=1
  echo "這台電腦：$(nproc) 個執行緒、$(awk '/MemTotal/ {printf "%.0f", $2/1024/1024}' /proc/meminfo) GB 記憶體 → 同時跑 $WORKERS 個模型 × $THREADS 執行緒"
}

# 跑一支消融程式：畫面即時顯示，同時存到 logs/<名稱>.log
arun() {  # arun <log 名稱> <程式.py> [參數...]
  local name="$1" t0=$SECONDS; shift
  echo "\$ python $*"
  set +e
  (cd "$ASCR" && "$PY" "$@") 2>&1 | tee "$LOGS/$name.log"
  local rc=${PIPESTATUS[0]}
  set -e
  echo "[耗時] $(( (SECONDS - t0) / 60 )) 分 $(( (SECONDS - t0) % 60 )) 秒"
  [ "$rc" -eq 0 ] || { echo "$1 失敗（結束碼 $rc），完整輸出在 $LOGS/$name.log"; exit 1; }
}
