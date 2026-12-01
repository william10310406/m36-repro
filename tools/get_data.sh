#!/bin/bash
# 從 Google Drive 下載資料，核對壓縮檔的 SHA-256 後解開到 <目的地>/original/。
# 669 個檔的逐檔核對在 notebook 的 B2 做。
# 用法：bash tools/get_data.sh <目的地資料夾> <data_sources.txt>
set -e
DST="$1"
LIST="$2"     # 每行：<Google Drive 檔案 ID>  <檔名>  <SHA-256>
DL="$DST/download"
export PATH="$HOME/.local/bin:$PATH"
mkdir -p "$DL"

grep -v '^#' "$LIST" | while read -r id name sha; do
  [ -z "$id" ] && continue
  sub="${name#data_}"; sub="${sub%.tar}"         # data_python.tar → python
  if [ -f "$DL/$name.done" ] && [ -d "$DST/original/$sub" ]; then echo "已解開過：$name"; continue; fi
  if [ -f "$DL/$name" ] && echo "$sha  $DL/$name" | sha256sum -c --quiet 2>/dev/null; then
    echo "已下載過：$name"
  else
    echo "== 下載 $name（大檔，可能要幾十分鐘，看網速；中斷了重跑會接著下載）"
    uvx --python 3.12 --from gdown==6.5.2 gdown --continue "https://drive.google.com/uc?id=$id" -O "$DL/$name"
    echo "== 核對 $name 的 SHA-256"
    echo "$sha  $DL/$name" | sha256sum -c || { echo "$name 內容不對（下載不完整？）：刪掉 $DL/$name 後重跑"; exit 1; }
  fi
  echo "== 解開 $name"
  tar --warning=no-unknown-keyword -xf "$DL/$name" -C "$DST"
  rm -f "$DL/$name"            # 解開後刪掉壓縮檔，省一半空間
  touch "$DL/$name.done"       # 中途中斷重跑時，已解開的不用重新下載
done

[ -d "$DST/original/python" ] && [ -d "$DST/original/matlab" ] || { echo "解開後還是找不到 original/python 或 original/matlab"; exit 1; }
echo "資料準備完成：$DST/original"
