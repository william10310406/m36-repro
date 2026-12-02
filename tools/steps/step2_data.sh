#!/bin/bash
#: 從 Google Drive 下載學長留下的原始資料，約 7.3 GB：雷達錄下來的 IQ 資料、
#: 學長的 MATLAB 和 Python 程式、他訓練好的模型。
#: 下載完先核對 SHA-256 再解開。SHA-256 可以想成檔案的指紋，內容差一個位元組，指紋就不一樣，
#: 所以指紋對得上就代表檔案和學長留下的一模一樣。最後再逐一核對解開後的 669 個檔。
#: 只有第一次會下載（看網速，可能要幾十分鐘）；之後再跑這步只會重新核對。
source "$(dirname "$0")/common.sh"
header "第 2 步（共 8 步）：下載並核對資料"

if ! command -v uv >/dev/null; then
  echo "== 安裝 uv（管理 Python 版本和套件的工具）"
  command -v curl >/dev/null || sudo apt-get install -y curl
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
uv --version

mkdir -p "$RC"
if [ -d "$RC/original/python" ] && [ -d "$RC/original/matlab" ]; then
  echo "資料已在 $RC/original，不用重新下載"
else
  bash "$REPO/tools/get_data.sh" "$RC" "$REPO/tools/data_sources.txt"
fi
sync_pkg

echo "== 逐一核對 669 個檔的 SHA-256（要幾分鐘）"
n_list=$(grep -c . "$PKG/checksums.txt")
n_files=$(cd "$RC/original" && find python matlab -type f | wc -l)
echo "檔案數: $n_files | checksums 列數: $n_list"
if (cd "$RC/original" && sha256sum -c --quiet "$PKG/checksums.txt"); then
  echo "ALL_OK"
else
  echo "上面列出的檔案缺少或損壞。在 Ubuntu 執行 rm -rf ~/repro_check/original ~/repro_check/download，再跑一次這一步重新下載。"
  exit 1
fi
