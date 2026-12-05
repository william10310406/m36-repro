"""消融實驗共用：變體設定表、從 IQ 重算特徵與標籤、各種網路結構。

設計原則：
  - 不改 retrain_package 的任何檔；這裡 import 它的 rt_common（路徑、5 折、評估、create_model）。
  - 特徵從 retrain_package/data/iq/*Rx1_bg_IQ_*.mat 重算，演算法逐行照 work/t3_eval/ft_port.py
    （report_5、verify_matlab/v1_labels.json：和學長 X_*_R18G6_norm.mat／y_*_R18G6.mat 逐位元相同），只是向量化並加上可調參數。
  - 評估用的標籤（y 存檔、早停的目標格）一律是學長原本的標籤（ROI ±3 格），只有「訓練用的標籤」會隨 C 組變體改變。
  - 'base' 變體必須和 11/29 的 M36 完全相同（第 0 階段驗證）。

環境變數：
  RT_SCRIPTS  rt_common.py 所在的資料夾（預設：同一個資料夾有 rt_common.py 就用它，否則 ../../retrain_package/scripts）
  OUT_AB      消融輸出根目錄（預設 $RC/out_ablation）；每個變體的輸出在 $OUT_AB/<變體>/（就是那個變體的 OUT_RT）
"""
import os
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat

HERE = Path(__file__).resolve().parent
_rt_default = HERE if (HERE / 'rt_common.py').exists() else HERE.parents[1] / 'retrain_package' / 'scripts'   # 實驗室包：rt_common.py 就放在同一個資料夾
RT_SCRIPTS = Path(os.environ.get('RT_SCRIPTS', _rt_default))
sys.path.insert(0, str(RT_SCRIPTS))
import rt_common as C  # noqa: E402

OUT_AB = Path(os.environ.get('OUT_AB', C.RC / 'out_ablation'))
N_CELLS = C.N_CELLS

# ---------------------------------------------------------------------------------------------
# 變體設定表。feat：W 參考格數、G 保護格數、norm 正規化方式、label 訓練標籤、K 幀數；arch：網路結構
# ---------------------------------------------------------------------------------------------
BASE_FEAT = dict(W=18, G=6, norm='frame', label='roi3', K=1)
BASE_ARCH = dict(rec='lstm', head='flatten', bn=True, tanh=True, head_units=50)


def _v(feat=None, arch=None, note=''):
    return dict(feat={**BASE_FEAT, **(feat or {})}, arch={**BASE_ARCH, **(arch or {})}, note=note)


VARIANTS = {
    'base':           _v(note='M36 原樣（特徵從 IQ 重算）；必須和 11/29 相同'),
    # A 組：輸入與前處理
    'A1a_globalminmax': _v(feat=dict(norm='global_minmax'), note='每幀 min-max → 訓練集共用 min-max'),
    'A1b_logstd':     _v(feat=dict(norm='global_logstd'), note='log10(P+1) 後用訓練集平均／標準差標準化'),
    'A2_W0':          _v(feat=dict(W=0), note='只有受測格'),
    'A2_W8':          _v(feat=dict(W=8)),
    'A2_W12':         _v(feat=dict(W=12)),
    'A2_W24':         _v(feat=dict(W=24)),
    'A2_W18G0':       _v(feat=dict(G=0), note='拿掉保護格'),
    # B 組：網路結構
    'B1a_tddense':    _v(arch=dict(rec='tddense'), note='LSTM → 逐格 Dense(10)×2（沒有沿距離的記憶）'),
    'B1b_rnn':        _v(arch=dict(rec='rnn'), note='LSTM → SimpleRNN(10)×2'),
    'B1c_gru':        _v(arch=dict(rec='gru'), note='LSTM → GRU(10)×2'),
    'B1d_mlp':        _v(arch=dict(rec='none', head='cell'), note='Akhtar [18] 逐格 MLP 19→50→50→1'),
    'B2_K4':          _v(feat=dict(K=4), note='目前幀 + 前 3 幀（特徵串接）'),
    'B2_K8':          _v(feat=dict(K=8), note='目前幀 + 前 7 幀（特徵串接）'),
    'B3a_notanh':     _v(arch=dict(tanh=False), note='拿掉 LSTM 區塊 BN 後的 tanh'),
    'B3b_nobn':       _v(arch=dict(tanh=False, bn=False), note='拿掉 LSTM 區塊的 BN 和 tanh'),
    'B4_cellhead':    _v(arch=dict(head='cell'), note='Flatten+Dense → 逐格共用 Dense(50)×2 → Dense(1)'),
    'B4b_cellhead174': _v(arch=dict(head='cell', head_units=174), note='同 B4，但逐格 Dense 加寬到 174，使參數量和 M36 相近（排除「只是參數變少」的解釋）'),
    # C 組：訓練標籤
    'C1_nominal':     _v(feat=dict(label='nominal'), note='訓練標籤 = 測距儀名目格'),
    'C2_roi2':        _v(feat=dict(label='roi2'), note='訓練標籤 ROI ±2 格（論文 p.69 的寫法）'),
}


def n_features(feat):
    return (feat['W'] + 1) * feat['K']


# ---------------------------------------------------------------------------------------------
# 原始功率與標籤（每段錄製算一次，存 cache）
# ---------------------------------------------------------------------------------------------
def _iq_path(name):
    if name.startswith('SF736_'):
        return C.DATA_IQ / f'SF736_Rx1_bg_IQ_{name[6:]}.mat'
    return C.DATA_IQ / f'Rx1_bg_IQ_{name}.mat'


def power_from_iq(name):
    """(幀數, 56) float64。公式和 ft_port.power 相同：sqrt(I²+Q²)²（為了和 MATLAB Feature_Label.m 逐位元相同）。"""
    iq = loadmat(str(_iq_path(name)))['Rx1_bg_IQ'].astype(float)
    return (np.sqrt(iq[0::2] ** 2 + iq[1::2] ** 2) ** 2).T


def avg_frames(P, K):
    """多幀平均（非同調積分）：每一幀換成「這一幀和前 K−1 幀」功率的平均，只看過去。
    錄製開頭不到 K 幀的地方，用已經有的幀平均（不補 0，避免背景被壓低）。K=1 原樣傳回。"""
    if K <= 1:
        return P
    cs = np.cumsum(P, axis=0)
    out = np.empty_like(P, dtype=float)
    out[:K] = cs[:K] / np.arange(1, min(K, len(P)) + 1)[:, None]
    out[K:] = (cs[K:] - cs[:-K]) / K
    return out


def frame_minmax(P):
    """每幀 min-max（ft_port.find_target 第一行，向量化）。"""
    mn = P.min(1, keepdims=True); mx = P.max(1, keepdims=True)
    return (P - mn) / (mx - mn)


def _findpeaks(v):
    """MATLAB findpeaks 預設：嚴格局部最大、端點不算、平頂取最左（ft_port.findpeaks 原樣）。"""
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


def labels(P, rng, mode):
    """訓練標籤（幀數, 56）。roi3 = ft_port.find_target（學長的標籤）；roi2 = ROI ±2 格；nominal = 名目格。"""
    d = frame_minmax(P)
    y = np.zeros(P.shape)
    for f in range(P.shape[0]):
        for r in rng:
            t = int(np.floor(r / C.CELL_M + 0.5)) + 1          # 1-based，matlab_round
            if mode == 'nominal':
                y[f, t - 1] = 1; continue
            h = {'roi3': 3, 'roi2': 2}[mode]
            roi = np.arange(t - h, t + h + 1)
            pk = _findpeaks(d[f, roi - 1])
            if not pk:
                continue
            best = max(pk, key=lambda p: (d[f, roi[p] - 1], -p))
            y[f, roi[best] - 1] = 1
    return y


def recording(name):
    """回傳 dict(P=功率, y_roi3, y_roi2, y_nominal)，存在 $OUT_AB/cache/<name>.npz。"""
    path = OUT_AB / 'cache' / f'{name}.npz'
    if path.exists():
        z = np.load(path)
        return {k: z[k] for k in z.files}
    P = power_from_iq(name)
    rng = C.ranges_of(name)
    out = dict(P=P, **{f'y_{m}': labels(P, rng, m).astype(np.uint8) for m in ('roi3', 'roi2', 'nominal')})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp.npz'); np.savez(tmp, **out); os.replace(tmp, path)
    return out


# ---------------------------------------------------------------------------------------------
# 特徵
# ---------------------------------------------------------------------------------------------
def norm_stats(feat, train_names):
    """A1 用：只用訓練錄製段算縮放參數。"""
    if feat['norm'] == 'frame':
        return None
    P = np.concatenate([recording(n)['P'] for n in train_names])
    if feat['norm'] == 'global_minmax':
        return dict(mn=float(P.min()), mx=float(P.max()))
    L = np.log10(P + 1)
    return dict(mu=float(L.mean()), sd=float(L.std()))


def transform(P, feat, stats):
    if feat['norm'] == 'frame':
        return frame_minmax(P)
    if feat['norm'] == 'global_minmax':
        return (P - stats['mn']) / (stats['mx'] - stats['mn'])
    return (np.log10(P + 1) - stats['mu']) / stats['sd']


def window_index(W, G, n=N_CELLS):
    """每格的輸入索引（0-based），超出範圍為 -1（補 0）。順序和 ft_port.find_target 相同：左參考格、受測格、右參考格。"""
    idx = np.full((n, W + 1), -1, int)
    for i in range(1, n + 1):
        lag = list(range(i - W // 2 - G // 2, i - G // 2))
        lead = list(range(i + G // 2 + 1, i + G // 2 + W // 2 + 1))
        ks = lag + [i] + lead
        idx[i - 1] = [k - 1 if 1 <= k <= n else -1 for k in ks]
    return idx


def features(D, feat):
    """D：(幀數, 56) 已縮放的功率 → (幀數, 56, (W+1)·K)。"""
    idx = window_index(feat['W'], feat['G'])
    Dp = np.concatenate([D, np.zeros((len(D), 1))], 1)       # 索引 -1 → 最後一欄 = 0
    X = Dp[:, idx]                                            # (幀數, 56, W+1)
    if feat['K'] > 1:                                         # 串接前 K−1 幀（只看過去；錄製開頭補 0）
        parts = [X]
        for j in range(1, feat['K']):
            parts.append(np.concatenate([np.zeros((j,) + X.shape[1:]), X[:-j]], 0))
        X = np.concatenate(parts, 2)
    return X


def assemble(names, feat, stats):
    """回傳 X (float32)、訓練標籤、評估標籤（學長原本的 roi3）、來源錄製段名稱。"""
    Xs, ytr, yev, src = [], [], [], []
    for n in names:
        r = recording(n)
        Xs.append(features(transform(r['P'], feat, stats), feat).astype(np.float32))
        ytr.append(r[f'y_{feat["label"]}']); yev.append(r['y_roi3']); src += [n] * len(r['P'])
    return (np.concatenate(Xs), np.concatenate(ytr).astype(np.float32),
            np.concatenate(yev).astype(np.float32), np.array(src))


# ---------------------------------------------------------------------------------------------
# 網路結構
# ---------------------------------------------------------------------------------------------
def build_model(arch, n_feat, loss=None):
    """arch 等於 BASE_ARCH 時，直接呼叫學長的 create_model(2, 10, 2, 50)（rt_common 逐字複製），保證和 11/29 相同。"""
    import tensorflow as tf
    if arch == BASE_ARCH and n_feat == C.N_FEAT:
        return C.create_model(2, 10, 2, 50, loss=loss)
    if arch == BASE_ARCH:                                    # 只有輸入維度不同（A2、B2）
        old = C.N_FEAT
        try:
            C.N_FEAT = n_feat
            return C.create_model(2, 10, 2, 50, loss=loss)
        finally:
            C.N_FEAT = old
    L = tf.keras.layers
    m = tf.keras.Sequential()
    first = dict(input_shape=(N_CELLS, n_feat))

    def rec_layer(**kw):
        return {'lstm': L.LSTM, 'rnn': L.SimpleRNN, 'gru': L.GRU}[arch['rec']](units=10, return_sequences=True, **kw)

    if arch['rec'] != 'none':
        for i in range(2):
            kw = first if i == 0 else {}
            m.add(L.Dense(10, **kw) if arch['rec'] == 'tddense' else rec_layer(**kw))
            if arch['bn']:
                m.add(L.BatchNormalization())
            if arch['tanh'] or arch['rec'] == 'tddense':     # tddense 的 tanh 是它本身的啟動函數，不拿掉
                m.add(L.Activation('tanh'))
            m.add(L.Dropout(0.2))
        first = {}
    if arch['head'] == 'flatten':
        m.add(L.Flatten(**first))
        for _ in range(2):
            m.add(L.Dense(arch['head_units'])); m.add(L.BatchNormalization()); m.add(L.Activation('tanh')); m.add(L.Dropout(0.2))
        m.add(L.Dense(N_CELLS, activation=tf.nn.sigmoid))
    else:                                                     # 逐格共用：Dense 作用在最後一軸
        for i in range(2):
            m.add(L.Dense(arch['head_units'], **(first if i == 0 else {})))
            m.add(L.BatchNormalization()); m.add(L.Activation('tanh')); m.add(L.Dropout(0.2))
        m.add(L.Dense(1, activation=tf.nn.sigmoid))
        m.add(L.Reshape((N_CELLS,)))
    m.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
              loss=loss if loss is not None else tf.losses.binary_crossentropy)
    return m
