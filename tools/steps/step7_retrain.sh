#!/bin/bash
#: 照論文的設定，從頭重新訓練一次 M36（150 輪），看重訓出來的效果和論文是否在誤差範圍內。
#: 前面幾步用的是學長訓練好的模型；這一步確認「用同樣的方法訓練，能得到差不多的模型」。
#: 訓練有隨機性，數字不會和論文完全一樣，只要在誤差內就算重現成功。
#: 這是最久的一步：每一輪印一行（epoch 1/150 … 150/150），A100 的 CPU 約 23 分鐘，一般電腦可能更久。
source "$(dirname "$0")/common.sh"
header "第 7 步（共 8 步）：重新訓練 M36（S3）"
need "$PY" 3
need "$RC/out/s2/result.json" 4
sync_pkg
rm -rf "$RC"/out/s3

echo "--- S3 訓練（第 1 輪應該是 loss=0.34 左右；A100 是 0.340386）"
run s3_train_m36.py --seed 0
echo
echo "--- S3 對答案（應該：9 項，在誤差內 9）"
check S3
