"""重新訓練（依錄製段切分）共用程式：路徑、錄製段清單、交叉驗證的折、資料載入、CFAR、偵測評估。

路徑（可用環境變數覆寫）：
  RC        工作根目錄（預設：retrain_package 的上一層；A100 上是 /root/notebooks/radar/repro_check）
  DATA_PY   特徵／標籤 .mat（預設 retrain_package/data/python，46 檔，從學長 Python 包原樣複製）
  DATA_IQ   IQ .mat（預設 retrain_package/data/iq，23 檔，從學長 MATLAB 包 正式實驗/ 原樣複製；CFAR 用）
            69 個檔的 SHA-256 在 checksums_data.txt，和 repro_package/checksums.txt 裡同名檔的值相同
  OUT_RT    本包的所有輸出（預設 $RC/out_retrain）

來源（都是先前已驗證過的程式，這裡只合併成一個檔，沒有改演算法）：
  - create_model：逐字複製自 LSTM_norm.py:259-286（與 repro_package/scripts/s3_train_m36.py 相同）
  - 錄製段清單、距離：repro_package/scripts/common.py
  - CFAR 視窗、比例因子：workspace/work/verify_matlab/cfar_py.py、workspace/work/t3_eval/data_t3.py（已和 MATLAB 對齊）
  - 偵測評估（規則 a/b/c、實際 PFA）：workspace/work/t3_eval/eval_detect.py（已重現論文附錄 C、D，見 report_7 §2.2）
  - 論文定義的 PD／PFA／PTA：repro_package/scripts/common.py 的 metrics_fast（= LSTM_norm_performance.py:257-311）
"""
import json
import os
from math import comb
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.optimize import brentq

PKG = Path(__file__).resolve().parents[1]
RC = Path(os.environ.get('RC', PKG.parent))
DATA_PY = Path(os.environ.get('DATA_PY', PKG / 'data' / 'python'))
DATA_IQ = Path(os.environ.get('DATA_IQ', PKG / 'data' / 'iq'))
OUT = Path(os.environ.get('OUT_RT', RC / 'out_retrain'))

N_CELLS, N_FEAT = 56, 19
CELL_M = 0.0833

# ---- 錄製段（每一段 = 一次錄製 = 一個場景）----
RANGES_CORRIDOR = {'no_one': [], '0_5m': [0.5], '1m': [1], '1_5m': [1.5], '2m': [2], '2_5m': [2.5], '3m': [3],
                   '1_3m_1_7m': [1.3, 1.7], '1_5m_2_3m': [1.5, 2.3], '1m_1_9m': [1, 1.9], '1m_2_13m': [1, 2.13],
                   '1m_2_95m': [1, 2.95], '0_85m_1_45m_2_32m': [0.85, 1.45, 2.32],
                   '1_32m_2_4m_2_8m': [1.32, 2.4, 2.8], '1_3m_1_7m_2_28m': [1.3, 1.7, 2.28]}
RANGES_SF736 = {'no_one': [], '1_86m': [1.86], '2_76m': [2.76], '1_24m_1_9m': [1.24, 1.9],
                '0_75m_2_86m': [0.75, 2.86], '0_53m_1_17m_2_07m': [0.53, 1.17, 2.07],
                '0_7m_1_16m_2_11m': [0.7, 1.16, 2.11], '0_7m_1_16m_1_88m_2_63m': [0.7, 1.16, 1.88, 2.63]}
CORRIDOR = list(RANGES_CORRIDOR)
SF736 = ['SF736_' + n for n in RANGES_SF736]


def ranges_of(name):
    return RANGES_SF736[name[6:]] if name.startswith('SF736_') else RANGES_CORRIDOR[name]


# ---- 5 折交叉驗證（以錄製段為單位）----
# 15 段走廊錄製分成 5 組、每組 3 段；每組盡量各有 1 人、2 人、3 人（或無人）的錄製，距離也盡量分散。
# 第 k 折：測試 = GROUPS[k]，驗證 = GROUPS[(k+1) % 5]，訓練 = 其餘 3 組（9 段）。
# 每一段錄製在 5 折裡剛好當 1 次測試、1 次驗證、3 次訓練。
GROUPS = [
    ['0_5m', '1m_1_9m', '0_85m_1_45m_2_32m'],
    ['1m', '1_5m_2_3m', '1_32m_2_4m_2_8m'],
    ['1_5m', '1m_2_13m', '1_3m_1_7m_2_28m'],
    ['2m', '1m_2_95m', 'no_one'],
    ['2_5m', '3m', '1_3m_1_7m'],
]
N_FOLDS = len(GROUPS)
assert sorted(sum(GROUPS, [])) == sorted(CORRIDOR)


def fold_split(k):
    test, val = GROUPS[k], GROUPS[(k + 1) % N_FOLDS]
    train = [n for g in range(N_FOLDS) if g not in (k, (k + 1) % N_FOLDS) for n in GROUPS[g]]
    return {'train': train, 'val': val, 'test': test}


# ---- 資料 ----
_cache = {}


def load_xy(name):
    """一段錄製的特徵 X（幀數, 56, 19）與標籤 y（幀數, 56）。X 是 MATLAB 已做好每幀 min-max 的 _norm 版。"""
    if name not in _cache:
        pre, base = ('SF736_', name[6:]) if name.startswith('SF736_') else ('', name)
        X = loadmat(str(DATA_PY / f'{pre}X_{base}_R18G6_norm.mat'))['X_feature_matrix']
        y = loadmat(str(DATA_PY / f'{pre}y_{base}_R18G6.mat'))['y_label_matrix']
        X = X.reshape(-1, N_CELLS, N_FEAT).astype(np.float32)
        assert X.shape[0] == y.shape[0], (name, X.shape, y.shape)
        _cache[name] = (X, y.astype(np.float32))
    return _cache[name]


def load_power(name):
    """一段錄製的原始功率 I²+Q²（幀數, 56），來自 Rx1_bg_IQ（CFAR 用；和 report_cfar_recording 相同）。"""
    iq = loadmat(str(DATA_IQ / f'{name.replace("SF736_", "SF736_Rx1_bg_IQ_") if name.startswith("SF736_") else "Rx1_bg_IQ_" + name}.mat'))
    key = [k for k in iq if not k.startswith('__')][0]
    iq = iq[key].astype(float)
    return (iq[0::2] ** 2 + iq[1::2] ** 2).T


def assemble(names):
    Xs, ys, src = [], [], []
    for n in names:
        X, y = load_xy(n)
        Xs.append(X); ys.append(y); src += [n] * len(X)
    return np.concatenate(Xs), np.concatenate(ys), np.array(src)


def nominal_bins(src):
    """每一幀「實際在場的人」的捲尺距離格（FindTarget.m:46 的規則：round(r/0.0833)）。"""
    memo = {}
    out = []
    for n in src:
        if n not in memo:
            memo[n] = [int(np.floor(r / CELL_M + 0.5)) for r in ranges_of(n)]
        out.append(memo[n])
    return out


# ---- 模型（LSTM_norm.py:259-286 逐字複製；只改兩處：loss 可加權、compile 時不掛 Accuracy/Precision/Recall/AUC 這些「只顯示用」的 metrics，它們不影響訓練）----
def create_model(LSTM_layer, LSTM_unit, hidden_layer, hidden_size, loss=None):
    import tensorflow as tf
    radar_sample_num, feature_size, output_size = N_CELLS, N_FEAT, N_CELLS
    model = tf.keras.Sequential()
    for layer in range(LSTM_layer):
        if layer == 0:
            model.add(tf.keras.layers.LSTM(units=LSTM_unit, return_sequences=True, input_shape=(radar_sample_num, feature_size)))
            model.add(tf.keras.layers.BatchNormalization())
            model.add(tf.keras.layers.Activation('tanh'))
            model.add(tf.keras.layers.Dropout(0.2))
        else:
            model.add(tf.keras.layers.LSTM(units=LSTM_unit, return_sequences=True))
            model.add(tf.keras.layers.BatchNormalization())
            model.add(tf.keras.layers.Activation('tanh'))
            model.add(tf.keras.layers.Dropout(0.2))
    model.add(tf.keras.layers.Flatten())
    for layer in range(hidden_layer):
        model.add(tf.keras.layers.Dense(hidden_size))
        model.add(tf.keras.layers.BatchNormalization())
        model.add(tf.keras.layers.Activation('tanh'))
        model.add(tf.keras.layers.Dropout(0.2))
    model.add(tf.keras.layers.Dense(output_size, activation=tf.nn.sigmoid))
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                  loss=loss if loss is not None else tf.losses.binary_crossentropy)
    return model


def weighted_bce(pos_weight):
    """類別加權的 BCE：有人的格（y=1）的損失乘上 pos_weight。pos_weight=1 時等於原本的 BCE。"""
    import tensorflow as tf

    def loss(y_true, y_pred):
        eps = tf.keras.backend.epsilon()
        p = tf.clip_by_value(y_pred, eps, 1 - eps)
        l = -(pos_weight * y_true * tf.math.log(p) + (1 - y_true) * tf.math.log(1 - p))
        return tf.reduce_mean(l, axis=-1)
    loss.__name__ = f'weighted_bce_{pos_weight:g}'
    return loss


# ---- CFAR（參考格 18、保護格 6、OS rank 14；和 report_cfar_recording 的主要比較相同）----
def cfar_window(i, n=56, Ntr=18, G=0):
    g = G // 2
    L = [k for k in range(i - Ntr // 2 - g, i - g) if k >= 0]
    R = [k for k in range(i + g + 1, i + g + Ntr // 2 + 1) if k < n]
    need = Ntr - len(L) - len(R)
    if len(L) < Ntr // 2:
        R += [k for k in range(i + g + Ntr // 2 + 1, i + g + Ntr // 2 + 1 + need) if k < n]
    elif len(R) < Ntr // 2:
        L = [k for k in range(i - Ntr // 2 - g - need, i - Ntr // 2 - g) if k >= 0] + L
    return L, R


def ca_alpha(p, n=18): return n * (p ** (-1 / n) - 1)


def go_alpha(p, n=9):
    return brentq(lambda t: 2 * ((1 + t / n) ** -n - (2 + t / n) ** -n * sum(comb(n - 1 + k, k) * (2 + t / n) ** -k for k in range(n))) - p,
                  1e-12, 1e12, maxiter=500)


def os_alpha(p, n=18, k=14):
    return brentq(lambda t: np.log(np.prod([(n - i) / (n - i + t) for i in range(k)])) - np.log(p), 1e-12, 1e20, maxiter=500)


ALPHA = {'CA': ca_alpha, 'GOCA': go_alpha, 'OS': os_alpha}
_LIN = np.round(np.arange(1, 1000) / 1000, 3)
PFA_GRID = {'CA': np.unique(np.concatenate([np.logspace(-20, -3, 171), _LIN])),
            'GOCA': np.unique(np.concatenate([np.logspace(-15, -3, 121), _LIN])),
            'OS': np.unique(np.concatenate([np.logspace(-20, -3, 171), _LIN]))}
CFAR_KINDS = ('CA', 'GOCA', 'OS')
_alpha_cache = {}


def cfar_alphas(kind):
    """CFAR 的比例因子 α：預期 PFA 網格對應的 α，再往上延伸到 1e4（report_cfar_recording §4.1：只用網格的 α，
    走廊錄製段切分的實際 PFA 最低只到 0.51%–0.80%，到不了 0.5%；延伸後才有 0.5% 的點。CFAR 規則本身不變）。"""
    if kind not in _alpha_cache:
        a = np.array([ALPHA[kind](p) for p in PFA_GRID[kind]])
        _alpha_cache[kind] = np.unique(np.concatenate([a, np.geomspace(a.max(), 1e4, 600)]))
    return _alpha_cache[kind]


def cfar_score(P, kind, guard=6, ref=18, rank=14):
    """score = 功率 ÷ 參考格統計量；判定「score > α」等於「功率 > α × 統計量」。"""
    S = np.empty_like(P, dtype=float)
    for i in range(P.shape[1]):
        L, R = cfar_window(i, P.shape[1], ref, guard)
        if kind == 'CA':
            S[:, i] = P[:, L + R].mean(1)
        elif kind == 'GOCA':
            S[:, i] = np.max(np.vstack([P[:, s].mean(1) for s in (L, R) if len(s)]), 0)
        else:
            S[:, i] = np.sort(P[:, L + R], 1)[:, rank - 1]
    with np.errstate(divide='ignore', invalid='ignore'):
        sc = P / S
    return np.where(np.isnan(sc), -np.inf, sc)


# ---- 偵測評估（eval_detect.py，邏輯不變）----
RULES = {'a_per_cell': (False, 0), 'b_merge_tol1': (True, 1), 'c_merge_tol2': (True, 2)}
PFA_POINTS = (0.005, 0.01, 0.02)


def build_targets(labels, nominal, max_dist=3):
    out = []
    for f in range(len(labels)):
        lab = list(np.where(labels[f])[0])
        free, tg = lab[:], []
        for nb in sorted(nominal[f], key=lambda b: min([abs(b - l) for l in free] or [99])):
            if free:
                l = min(free, key=lambda x: abs(x - nb))
                if abs(l - nb) <= max_dist:
                    tg.append(l); free.remove(l); continue
            tg.append(nb)
        out.append(sorted(tg + free))
    return out


def merge_peaks(det, merge_score):
    det = np.asarray(det, bool); N, C = det.shape
    starts = det & ~np.concatenate([np.zeros((N, 1), bool), det[:, :-1]], 1)
    idx = np.flatnonzero(det)
    if idx.size == 0:
        return np.zeros_like(det)
    rid = np.cumsum(starts.ravel())[idx] - 1
    ms = np.asarray(merge_score, float).ravel()[idx]
    runmax = np.full(rid.max() + 1, -np.inf); np.maximum.at(runmax, rid, ms)
    cand = ms == runmax[rid]
    _, first = np.unique(rid[cand], return_index=True)
    out = np.zeros(N * C, bool); out[idx[cand][first]] = True
    return out.reshape(N, C)


def _count(det, targets, tmask, tol):
    if tol == 0:
        tp = int((det & tmask).sum())
        return tp, int(det.sum()) - tp
    tp = fp = 0
    for f in np.flatnonzero(det.any(1)):
        dets = np.flatnonzero(det[f]); tg = targets[f]
        if not tg:
            fp += len(dets); continue
        pairs = sorted((abs(a - b), a, b) for a in dets for b in tg if abs(a - b) <= tol)
        ud, ut = set(), set()
        for _, a, b in pairs:
            if a not in ud and b not in ut:
                ud.add(a); ut.add(b)
        tp += len(ut); fp += len(dets) - len(ud)
    return tp, fp


def evaluate_counts(score, targets, thresholds, merge_score=None, cmp='>=', rules=tuple(RULES)):
    """每個門檻、每種規則的 (門檻, 配對到的目標數, 誤報數)；另回傳 目標總數、非目標格總數。"""
    score = np.asarray(score, float); N, C = score.shape
    merge_score = score if merge_score is None else np.asarray(merge_score, float)
    nt = sum(len(t) for t in targets); neg = N * C - nt
    tmask = np.zeros((N, C), bool)
    for f, t in enumerate(targets):
        tmask[f, t] = True
    op = np.greater_equal if cmp == '>=' else np.greater
    rows = {r: [] for r in rules}
    with np.errstate(invalid='ignore'):
        for t in thresholds:
            det = op(score, t); dm = None
            for r in rules:
                mg, tol = RULES[r]
                if mg and dm is None:
                    dm = merge_peaks(det, merge_score)
                tp, fp = _count(dm if mg else det, targets, tmask, tol)
                rows[r].append((t, tp, fp))
    return {r: np.array(v, float) for r, v in rows.items()}, nt, neg


def curve_from_counts(c, nt, neg):
    """(門檻, PD, PFA)。PD = 配對到的目標 ÷ 目標總數；PFA = 誤報 ÷ 非目標格總數（標準定義，跨幀加總）。"""
    return np.column_stack([c[:, 0], c[:, 1] / nt, c[:, 2] / neg])


def threshold_at_pfa(curve, x):
    """在（驗證集的）曲線上，找出實際 PFA = x 的門檻（eval_detect.threshold_at_pfa，邏輯不變）。"""
    o = np.argsort(curve[:, 0]); prm, pd_, pf = curve[o, 0], curve[o, 1], curve[o, 2]
    inc = np.all(np.diff(pf) >= -1e-15); dec = np.all(np.diff(pf) <= 1e-15)
    if (inc or dec) and pf.min() <= x <= pf.max():
        if dec:
            prm, pf = prm[::-1], pf[::-1]
        j = min(max(int(np.searchsorted(pf, x)), 1), len(pf) - 1)
        w = 0.0 if pf[j] == pf[j - 1] else (x - pf[j - 1]) / (pf[j] - pf[j - 1])
        return float(prm[j - 1] + w * (prm[j] - prm[j - 1]))
    ok = pf <= x
    return float(prm[ok][np.argmax(pd_[ok])]) if ok.any() else None


def pd_at_pfa(curve, x):
    """同一份資料上「實際 PFA = x 時的 PD」（eval_detect.pd_at_pfa）。只用於畫 ROC、或當作「門檻在測試集上挑」的對照。"""
    o = np.argsort(curve[:, 0]); pd_, pf = curve[o, 1], curve[o, 2]
    inc = np.all(np.diff(pf) >= -1e-15); dec = np.all(np.diff(pf) <= 1e-15)
    if (inc or dec) and pf.min() <= x <= pf.max():
        if dec:
            pd_, pf = pd_[::-1], pf[::-1]
        j = min(max(int(np.searchsorted(pf, x)), 1), len(pf) - 1)
        w = 0.0 if pf[j] == pf[j - 1] else (x - pf[j - 1]) / (pf[j] - pf[j - 1])
        return float(pd_[j - 1] + w * (pd_[j] - pd_[j - 1]))
    ok = pf <= x
    return float(pd_[ok].max()) if ok.any() else None


NN_THR = np.unique(np.concatenate([np.geomspace(1e-8, 0.5, 600), np.linspace(0.5, 1, 201)]))


def metrics_thesis(y_true, y_bin):
    """論文定義的 PD／PFA／PTA（逐幀算再平均；= LSTM_norm_performance.py:257-311 的向量化版）。"""
    t = np.asarray(y_true) == 1
    p = np.asarray(y_bin) == 1
    npos = t.sum(1)
    tp = (t & p).sum(1)
    fp = (~t & p).sum(1)
    ds = np.where(npos == 0, (p.sum(1) == 0).astype(float), tp / np.maximum(npos, 1))
    neg = t.shape[1] - npos
    fas = np.where(neg == 0, 0.0, fp / np.maximum(neg, 1))
    tas = (t == p).all(1)
    return float(ds.mean()), float(fas.mean()), float(tas.mean())


def parse_list(s, typ=int):
    """'0-4' -> [0,1,2,3,4]；'1,5,20' -> [1,5,20]"""
    out = []
    for part in str(s).split(','):
        if '-' in part and typ is int:
            a, b = part.split('-'); out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(typ(part))
    return out


# ---- 存檔 ----
def run_dir(stage, fold, seed, pos_weight):
    return OUT / 'runs' / stage / f'f{fold}_s{seed}_w{pos_weight:g}'


def dump_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, default=float)


def env_info():
    import platform, sys
    info = {'python': sys.version.split()[0], 'platform': platform.platform()}
    try:
        import tensorflow as tf
        info['tensorflow'] = tf.__version__
    except Exception:
        pass
    return info
