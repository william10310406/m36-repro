#!/bin/bash
#: 建立一個獨立的 Python 3.10 環境，裝上學長當年用的套件版本（TensorFlow 2.11 等）。
#: 版本全部固定在 repro_package/requirements.txt，和 A100 上驗收過的環境相同，
#: 數字才對得起來。只用 CPU，不用顯卡：TF 2.11 不支援 50 系列顯卡，預期數字也都是 CPU 跑的。
#: 第一次要下載套件，大約幾分鐘；之後再跑只會確認已經裝好。
source "$(dirname "$0")/common.sh"
header "第 3 步（共 8 步）：建立 Python 環境"
need "$RC/original/python" 2
sync_pkg

echo "== 這台電腦"
echo "作業系統 : $(uname -s) $(uname -r)"
echo "CPU 核心 : $(nproc)"
echo "記憶體   : $(awk '/MemTotal/ {printf "%.1f GB", $2/1024/1024}' /proc/meminfo)"
echo "硬碟剩餘 : $(df -BG --output=avail "$RC" | tail -1 | tr -d ' ')"
echo "（硬碟至少要 5 GB；記憶體建議 16 GB 以上，這是推估，沒有實測）"

echo "== 建環境、裝套件（完整輸出在 $LOGS/pip.log）"
if [ ! -x "$PY" ]; then
  uv python install 3.10
  uv venv --seed --python 3.10 "$RC/venv"
fi
set +e
"$PY" -m pip install -r "$PKG/requirements.txt" 2>&1 | tee "$LOGS/pip.log"
rc=${PIPESTATUS[0]}; set -e
[ "$rc" -eq 0 ] || { echo "套件安裝失敗，把 $LOGS/pip.log 最後 30 行給負責人"; exit 1; }

echo "== 確認版本（應該是 3.10.x、2.11.0 1.23.5 1.11.4、只有 CPU、is_cuda_build = False）"
"$PY" -c "import sys, tensorflow as tf, numpy, scipy; print(sys.version.split()[0]); print(tf.__version__, numpy.__version__, scipy.__version__, tf.config.list_physical_devices()); print('is_cuda_build =', tf.test.is_built_with_cuda())"

echo "== 顯卡（只是記錄型號，這套流程不用顯卡）"
SMI=$(command -v nvidia-smi || ls /usr/lib/wsl/lib/nvidia-smi 2>/dev/null || true)
if [ -z "$SMI" ]; then
  echo "找不到 nvidia-smi：正常，不影響結果。"
else
  "$SMI" --query-gpu=name,driver_version,compute_cap,memory.total --format=csv || true
fi
