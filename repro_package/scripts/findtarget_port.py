"""正式實驗/FindTarget.m（＋Feature_Label.m 的功率計算）的 Python 版，只有函式、沒有副作用。

逐字來源：workspace/work/verify_matlab/v1_labels.py:10-38（2026-10-23）。
規則（對照 FindTarget.m）：
  - 每幀功率先做 min-max 正規化（FindTarget.m:8-11）
  - 每一格的特徵 = 左邊 9 個參考格 + 自己 + 右邊 9 個參考格，左右各隔 3 個保護格；超出 1..56 的格補 0
  - 標籤：每個人的距離換成格號 round(r/0.0833)+1（MATLAB 1 起算），取前後各 3 格交給 findpeaks，
    取其中最高的峰標 1；找不到峰就不標（這是論文沒寫的行為）
"""
import numpy as np


def matlab_round(x):
    return np.floor(x + 0.5)  # MATLAB round：正數時四捨五入（.5 進位）


def findpeaks(v):
    """MATLAB findpeaks 預設行為：嚴格區域極大、端點不算、平頂取最小索引。"""
    pk = []; n = len(v); i = 1
    while i < n - 1:
        if v[i] > v[i - 1]:
            j = i
            while j + 1 < n and v[j + 1] == v[i]:
                j += 1
            if j + 1 < n and v[j + 1] < v[i]:
                pk.append(i)
            i = j + 1
        else:
            i += 1
    return pk


def find_target(data, rng, W=18, G=6):
    d = (data - data.min()) / (data.max() - data.min())
    X = np.zeros((56, W + 1))
    for i in range(1, 57):
        lag = [d[k - 1] if k >= 1 else 0 for k in range(i - W // 2 - G // 2, i - G // 2)]
        lead = [d[k - 1] if k <= 56 else 0 for k in range(i + G // 2 + 1, i + G // 2 + W // 2 + 1)]
        X[i - 1] = lag + [d[i - 1]] + lead
    y = np.zeros(56); status = []
    for r in rng:
        t = int(matlab_round(r / 0.0833)) + 1
        roi = np.arange(t - 3, t + 4)               # 1 起算
        pk = findpeaks(d[roi - 1])
        if not pk:
            status.append('nopeak'); continue
        best = max(pk, key=lambda p: (d[roi[p] - 1], -p))  # 同高時取第一個（MATLAB max）
        idx = roi[best]
        status.append('dup' if y[idx - 1] == 1 else 'ok')
        y[idx - 1] = 1
    return X, y, status


def power(iq):
    iq = iq.astype(float)
    return np.sqrt(iq[0::2] ** 2 + iq[1::2] ** 2) ** 2
