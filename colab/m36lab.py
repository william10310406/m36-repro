"""m36lab：M36 解說筆記本與消融實驗共用的程式。

這個檔只把「已經驗證過的程式」接起來，演算法本身沒有改：
  - ft_port.py      ：學長 MATLAB FindTarget.m／Feature_Label.m 的 Python 改寫（和學長存下的
                      X_*_R18G6_norm.mat、y_*_R18G6.mat 逐位元相同；本筆記本第 7、8 部分會當場再驗一次）
  - rt_common.py    ：11/28 依錄製段 5 折重訓的共用程式（M36 架構逐字複製自 LSTM_norm.py:259-286、
                      CFAR、偵測評估、論文定義的 PD/PFA/PTA）
新增的只有：
  1. 從 IQ 直接算特徵／標籤，而且可以換設定（消融實驗 A、C 組要用）
  2. 各種網路變體（消融實驗 B 組）
  3. 在 Colab 上訓練一個模型、存結果、彙整成表（流程和 rt_train.py / rt_eval.py 相同）
"""
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
from scipy.io import loadmat

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get('M36_DATA', HERE / 'data'))
os.environ.setdefault('DATA_IQ', str(DATA / 'iq'))       # rt_common.load_power 讀這裡
os.environ.setdefault('DATA_PY', str(DATA / 'py'))       # 本筆記本不用學長的 X/y .mat，改從 IQ 重算

import ft_port as FT          # noqa: E402
import rt_common as C         # noqa: E402

N_CELLS, CELL_M, FPS = 56, 0.0833, 15

def setup_plots():
    """讓圖可以顯示中文。Colab 沒有中文字型，第一次會自動安裝 Noto CJK（約 20 秒）。"""
    import glob, subprocess, warnings
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    warnings.filterwarnings('ignore')
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
    pats = ['/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', '/usr/share/fonts/**/NotoSansCJK*.ttc',
            '/System/Library/Fonts/PingFang.ttc', '/usr/share/fonts/**/wqy*.ttc']
    found = [f for p in pats for f in glob.glob(p, recursive=True)]
    if not found and os.path.exists('/content'):
        subprocess.run('apt-get -qq update && apt-get -qq install -y fonts-noto-cjk', shell=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        found = [f for p in pats for f in glob.glob(p, recursive=True)]
    if found:
        font_manager.fontManager.addfont(found[0])
        name = font_manager.FontProperties(fname=found[0]).get_name()
        plt.rcParams['font.sans-serif'] = [name, 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['figure.dpi'] = 100
    plt.rcParams['font.size'] = 11
    import logging
    logging.getLogger('tensorflow').setLevel(logging.ERROR)
    return bool(found)


# ---------------------------------------------------------------- 讀 IQ
def iq_path(name, kind='bg'):
    """name：'1m'、'SF736_1_86m' 這種錄製段名稱。kind='bg'：背景相減後（雷達板送出）；'raw'：原始（只有走廊）。"""
    if kind == 'raw':
        alias = {'1_32m_2_4m_2_8m': '1m_1_32m_2_4m_2_8m'}   # 原始檔的檔名多了一個 1m（學長的檔名，report_raw_inventory）
        return DATA / 'raw' / f'Rx1_IQ_{alias.get(name, name)}.mat'
    if name.startswith('SF736_'):
        return DATA / 'iq' / f'SF736_Rx1_bg_IQ_{name[6:]}.mat'
    return DATA / 'iq' / f'Rx1_bg_IQ_{name}.mat'


def load_iq(name, kind='bg'):
    """回傳 int16 陣列 (112, 幀數)：第 1、3、5… 列是 I，第 2、4、6… 列是 Q，對應 56 個距離格。"""
    m = loadmat(str(iq_path(name, kind)))
    key = [k for k in m if not k.startswith('__')][0]
    return m[key]


def power(iq):
    """|I + jQ|²，寫法和 Feature_Label.m:2,7 相同（先開根號再平方，為了和 MATLAB 逐位元相同）。回傳 (幀數, 56)。"""
    return FT.power(iq).T


# ---------------------------------------------------------------- 特徵與標籤
def window_features(d, W=18, G=6):
    """FindTarget.m:13-42 的向量化版本。d：(幀數, 56) 已縮放的功率。回傳 (幀數, 56, W+1)，邊界外補 0。
    每一格的特徵 = 左邊 W/2 個參考格 + 自己（受測格） + 右邊 W/2 個參考格；左右各跳過 G/2 個保護格。"""
    n, L = d.shape
    pad = W // 2 + G // 2
    dp = np.concatenate([np.zeros((n, pad)), d, np.zeros((n, pad))], 1)
    cols = []
    for i in range(L):
        c = i + pad
        lag = dp[:, c - G // 2 - W // 2: c - G // 2]
        lead = dp[:, c + G // 2 + 1: c + G // 2 + W // 2 + 1]
        cols.append(np.concatenate([lag, dp[:, c:c + 1], lead], 1))
    return np.stack(cols, 1)


def frame_minmax(P):
    """論文式 (3.2)：每一幀自己做 min-max（FindTarget.m:9-11）。"""
    mn, mx = P.min(1, keepdims=True), P.max(1, keepdims=True)
    return (P - mn) / (mx - mn)


def roi_labels(d, ranges, roi=3, mode='peak'):
    """標籤（FindTarget.m:45-80）。mode='peak'：在測距儀距離 ±roi 格內找最大的局部峰值，該格標 1；
    mode='nominal'：直接把測距儀距離換算成的那一格標 1（消融 C1）。回傳 (幀數, 56)。"""
    y = np.zeros(d.shape)
    for f in range(d.shape[0]):
        for r in ranges:
            t = int(FT.matlab_round(r / CELL_M)) + 1          # 1-based，和 MATLAB 一樣
            if mode == 'nominal':
                y[f, t - 1] = 1; continue
            idx = np.arange(t - roi, t + roi + 1)
            pk = FT.findpeaks(d[f, idx - 1])
            if pk:
                best = max(pk, key=lambda p: (d[f, idx[p] - 1], -p))
                y[f, idx[best] - 1] = 1
    return y


def senior_features(name):
    """完全照學長的做法（每幀 min-max、W18 G6、ROI ±3）算一段錄製的 X、y。用 ft_port.find_target 逐幀跑（慢但最忠實）。"""
    P = power(load_iq(name))
    rng = C.ranges_of(name)
    X, y = [], []
    for f in range(P.shape[0]):
        x1, y1, _ = FT.find_target(P[f], rng)
        X.append(x1); y.append(y1)
    return np.array(X), np.array(y)


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


# ---------------------------------------------------------------- 實驗設定（消融的開關都在這裡）
BASE = dict(norm='frame', W=18, G=6, roi=3, label='peak', K=1,
            net='lstm', units=10, n_rnn=2, bn_tanh='bn_tanh', head='flatten', dense=50, n_dense=2, dropout=0.2)

VARIANTS = {
    'E0':      dict(desc='基準：照學長的 M36（每幀 min-max、W18G6、ROI±3、2×LSTM10、Flatten、2×Dense50）'),
    'A1a':     dict(norm='global', desc='每幀 min-max → 整個訓練集共用一組 min-max'),
    'A1b':     dict(norm='log_z', desc='log10(功率+1) 後用訓練集平均、標準差標準化'),
    'A2_W0':   dict(W=0, desc='CFAR 視窗：只有受測格（參考格 0）'),
    'A2_W8':   dict(W=8, desc='參考格 8、保護格 6'),
    'A2_W12':  dict(W=12, desc='參考格 12、保護格 6'),
    'A2_W24':  dict(W=24, desc='參考格 24、保護格 6'),
    'A2_G0':   dict(G=0, desc='參考格 18、保護格 0'),
    'B1a':     dict(net='td_dense', desc='LSTM → 逐格 Dense(10)（沒有沿距離傳遞的記憶）'),
    'B1b':     dict(net='simplernn', desc='LSTM → SimpleRNN(10)'),
    'B1c':     dict(net='gru', desc='LSTM → GRU(10)'),
    'B1d':     dict(net='akhtar_mlp', desc='Akhtar [18] 逐格 MLP：19→50→50→1，每格共用權重（ML_CFAR_FNN.py 的結構）'),
    'B2_K4':   dict(K=4, desc='每格特徵再接上前 3 幀（約 0.2 秒的過去）'),
    'B2_K8':   dict(K=8, desc='每格特徵再接上前 7 幀（約 0.47 秒的過去）'),
    'B3a':     dict(bn_tanh='bn', desc='拿掉 LSTM 區塊 BN 後面多接的 tanh'),
    'B3b':     dict(bn_tanh='none', desc='LSTM 區塊的 BN 和 tanh 都拿掉'),
    'B4':      dict(head='per_cell', desc='Flatten＋全連接 → 每格共用的輸出頭（每格只看自己的 LSTM 狀態）'),
    'C1':      dict(label='nominal', desc='訓練標籤改用測距儀距離換算的格（不找峰值）；評估標準不變'),
    'C2':      dict(roi=2, desc='ROI 改成 ±2 格（論文 p.69 寫的）；評估標準不變'),
}


def cfg_of(variant, **over):
    c = dict(BASE); c.update({k: v for k, v in VARIANTS[variant].items() if k != 'desc'}); c.update(over)
    c['variant'] = variant
    return c


# ---------------------------------------------------------------- 資料集
_P, _Y0 = {}, {}


def get_power(name):
    if name not in _P:
        _P[name] = power(load_iq(name))
    return _P[name]


def eval_labels(name):
    """評估用的標籤：一律用學長原本的規則（每幀 min-max、ROI ±3、找峰值），不管訓練時改了什麼。"""
    if name not in _Y0:
        _Y0[name] = roi_labels(frame_minmax(get_power(name)), C.ranges_of(name), roi=3, mode='peak')
    return _Y0[name]


def fit_norm(cfg, train_names):
    """A1：只用訓練錄製段算縮放參數（避免測試資料洩漏）。"""
    if cfg['norm'] == 'frame':
        return {}
    P = np.concatenate([get_power(n) for n in train_names])
    if cfg['norm'] == 'global':
        return dict(mn=float(P.min()), mx=float(P.max()))
    L = np.log10(P + 1)
    return dict(mu=float(L.mean()), sd=float(L.std()))


def scale(P, cfg, st):
    if cfg['norm'] == 'frame':
        return frame_minmax(P)
    if cfg['norm'] == 'global':
        return (P - st['mn']) / (st['mx'] - st['mn'])
    return (np.log10(P + 1) - st['mu']) / st['sd']


def build_xy(names, cfg, st):
    Xs, ys, src = [], [], []
    for n in names:
        P = get_power(n)
        d = scale(P, cfg, st)
        X = window_features(d, cfg['W'], cfg['G'])
        if cfg['K'] > 1:      # B2：接上前 K-1 幀（錄製開頭不夠的補 0；只看過去）
            Z = np.zeros_like(X)
            X = np.concatenate([X] + [np.concatenate([Z[:k], X[:-k]]) for k in range(1, cfg['K'])], 2)
        if cfg['label'] == 'peak' and cfg['roi'] == 3:
            y = eval_labels(n)
        else:
            y = roi_labels(frame_minmax(P), C.ranges_of(n), roi=cfg['roi'], mode=cfg['label'])
        Xs.append(X.astype(np.float32)); ys.append(y.astype(np.float32)); src += [n] * len(X)
    return np.concatenate(Xs), np.concatenate(ys), np.array(src)


# ---------------------------------------------------------------- 網路
def build_model(cfg, n_feat):
    """cfg 全部是預設值時，和 rt_common.create_model(2, 10, 2, 50) 層層相同（35,976 個參數）。"""
    import tensorflow as tf
    L = tf.keras.layers
    m = tf.keras.Sequential([tf.keras.Input((N_CELLS, n_feat))])
    if cfg['net'] == 'akhtar_mlp':
        for _ in range(2):
            m.add(L.TimeDistributed(L.Dense(50, activation='tanh')))
        m.add(L.TimeDistributed(L.Dense(1, activation='sigmoid')))
        m.add(L.Reshape((N_CELLS,)))
        return m
    for _ in range(cfg['n_rnn']):
        if cfg['net'] == 'lstm':
            m.add(L.LSTM(cfg['units'], return_sequences=True))
        elif cfg['net'] == 'gru':
            m.add(L.GRU(cfg['units'], return_sequences=True))
        elif cfg['net'] == 'simplernn':
            m.add(L.SimpleRNN(cfg['units'], return_sequences=True))
        elif cfg['net'] == 'td_dense':
            m.add(L.TimeDistributed(L.Dense(cfg['units'])))
        if cfg['bn_tanh'] in ('bn_tanh', 'bn'):
            m.add(L.BatchNormalization())
        if cfg['bn_tanh'] == 'bn_tanh':
            m.add(L.Activation('tanh'))
        m.add(L.Dropout(cfg['dropout']))
    if cfg['head'] == 'flatten':
        m.add(L.Flatten())
        for _ in range(cfg['n_dense']):
            m.add(L.Dense(cfg['dense'])); m.add(L.BatchNormalization()); m.add(L.Activation('tanh')); m.add(L.Dropout(cfg['dropout']))
        m.add(L.Dense(N_CELLS, activation='sigmoid'))
    else:   # B4：每格共用的輸出頭
        for _ in range(cfg['n_dense']):
            m.add(L.TimeDistributed(L.Dense(cfg['dense']))); m.add(L.BatchNormalization()); m.add(L.Activation('tanh')); m.add(L.Dropout(cfg['dropout']))
        m.add(L.TimeDistributed(L.Dense(1, activation='sigmoid')))
        m.add(L.Reshape((N_CELLS,)))
    return m


def load_senior_h5(path, cfg=None):
    """讀學長用 TF 2.11 存的 .h5。Colab 的 Keras 3 不認得舊檔的 LSTM 設定（time_major），
    所以先用同樣的架構建一個新模型，再把 .h5 裡的權重依原本的層順序逐層放進去（數值一個都不改）。"""
    import h5py
    cfg = cfg or dict(BASE, variant='E0')
    m = build_model(cfg, (cfg['W'] + 1) * cfg['K'])
    with h5py.File(path, 'r') as f:
        g = f['model_weights']
        names = [n.decode() if isinstance(n, bytes) else n for n in g.attrs['layer_names']]
        blobs = []
        for n in names:
            wn = [w.decode() if isinstance(w, bytes) else w for w in g[n].attrs['weight_names']]
            if wn:
                blobs.append((n, [np.array(g[n][w]) for w in wn]))
    layers = [l for l in m.layers if l.weights]
    assert len(layers) == len(blobs), (len(layers), [b[0] for b in blobs])
    for l, (n, ws) in zip(layers, blobs):
        assert [w.shape for w in l.get_weights()] == [w.shape for w in ws], (l.name, n)
        l.set_weights(ws)
    return m


# ---------------------------------------------------------------- 訓練一個模型（= rt_train.py 的流程）
def train_one(cfg, fold, seed, out_root, epochs=150, patience=20, batch=32, verbose=True, max_frames=0):
    """依錄製段 5 折的第 fold 折、種子 seed，訓練一個模型。早停看驗證集 PD@實際 PFA 1%（規則 a）。
    測試集只預測、存檔，不拿來選任何東西。已經有 DONE 就略過（Colab 斷線後可以接著跑）。"""
    import tensorflow as tf
    run = Path(out_root) / cfg['variant'] / f'f{fold}_s{seed}'
    if (run / 'DONE').exists():
        if verbose: print('已完成，略過：', run)
        return run
    run.mkdir(parents=True, exist_ok=True)
    tf.keras.utils.set_random_seed(seed)
    sp = C.fold_split(fold)
    st = fit_norm(cfg, sp['train'])
    D = {k: build_xy(v, cfg, st) for k, v in sp.items()}
    D['sf736'] = build_xy(C.SF736, cfg, st)
    if max_frames:
        for k, (X, y, s) in D.items():
            keep = np.concatenate([np.flatnonzero(s == n)[:max_frames] for n in dict.fromkeys(s)])
            D[k] = (X[keep], y[keep], s[keep])
    Xtr, ytr, _ = D['train']; Xva, _, sva = D['val']
    yva0 = np.concatenate([eval_labels(n)[:int((sva == n).sum())] for n in dict.fromkeys(sva)])
    tg = C.build_targets(yva0, C.nominal_bins(sva))
    tmask = np.zeros(yva0.shape, bool)
    for i, t in enumerate(tg):
        tmask[i, t] = True

    model = build_model(cfg, Xtr.shape[2])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss='binary_crossentropy')
    hist = {'loss': [], 'val_pd1': [], 'sec': []}
    best, best_w, wait = -1, None, 0
    t0 = time.time()
    for ep in range(epochs):
        t1 = time.time()
        h = model.fit(Xtr, ytr, epochs=1, batch_size=batch, verbose=0, shuffle=True)
        p = model.predict(Xva, verbose=0, batch_size=1024)
        thr = np.quantile(p[~tmask], 0.99)
        pd1 = float((p[tmask] >= thr).mean())
        hist['loss'].append(float(h.history['loss'][0])); hist['val_pd1'].append(pd1); hist['sec'].append(time.time() - t1)
        if pd1 > best:
            best, best_w, wait = pd1, model.get_weights(), 0
        else:
            wait += 1
        if verbose and (ep % 10 == 0 or wait == 0):
            print(f'  {cfg["variant"]} 折{fold} 種子{seed} epoch {ep + 1}: loss={hist["loss"][-1]:.4f} 驗證PD@1%={pd1:.3f}'
                  f'{"  ←目前最好" if wait == 0 else ""}', flush=True)
        if wait >= patience:
            break
    model.set_weights(best_w)
    for k in ('val', 'test', 'sf736'):
        X, y, s = D[k]
        np.save(run / f'pred_{k}.npy', model.predict(X, verbose=0, batch_size=1024).astype(np.float32))
        np.save(run / f'src_{k}.npy', s)
    model.save(run / 'model.keras')
    C.dump_json(dict(cfg=cfg, fold=fold, seed=seed, epochs_run=len(hist['loss']), best_epoch=int(np.argmax(hist['val_pd1'])) + 1,
                     best_val_pd1=best, params=int(model.count_params()), minutes=round((time.time() - t0) / 60, 2),
                     history=hist, norm_stats=st, env=C.env_info()), run / 'manifest.json')
    (run / 'DONE').write_text('ok\n')
    if verbose: print(f'完成 {run}：{len(hist["loss"])} epochs，{(time.time() - t0) / 60:.1f} 分鐘，參數 {model.count_params():,}')
    return run


# ---------------------------------------------------------------- 評估（= rt_eval.py 的主要指標）
def _targets(src):
    y0 = np.concatenate([eval_labels(n)[:int((src == n).sum())] for n in dict.fromkeys(src)])
    return C.build_targets(y0, C.nominal_bins(src)), y0


def fold_result(score_val, src_val, score_test, src_test, cmp='>=', grid=None, merge=(None, None), x=0.01):
    """在驗證集找實際 PFA = x 的門檻（規則 a，逐格），原封不動套到測試集。回傳 (tp, 目標數, fp, 非目標格數, 門檻)。"""
    grid = C.NN_THR if grid is None else grid
    tgv, _ = _targets(src_val); tgt, _ = _targets(src_test)
    cnt, nt, neg = C.evaluate_counts(score_val, tgv, grid, merge[0], cmp, rules=('a_per_cell',))
    thr = C.threshold_at_pfa(C.curve_from_counts(cnt['a_per_cell'], nt, neg), x)
    if thr is None:
        return None
    cnt, nt, neg = C.evaluate_counts(score_test, tgt, [thr], merge[1], cmp, rules=('a_per_cell',))
    return int(cnt['a_per_cell'][0, 1]), nt, int(cnt['a_per_cell'][0, 2]), neg, thr


def summarize(out_root, variants=None, x=0.01):
    """每個變體、每個種子：5 折測試計數加總 → 走廊 PD 與實際 PFA；再對種子算平均 ± 標準差。
    同時列出和 E0 的配對差（同一折、同一種子）。"""
    import pandas as pd
    out_root = Path(out_root)
    variants = variants or sorted(p.name for p in out_root.iterdir() if p.is_dir())
    per = {}
    for v in variants:
        for run in sorted((out_root / v).glob('f*_s*')):
            if not (run / 'DONE').exists():
                continue
            f, s = int(run.name.split('_')[0][1:]), int(run.name.split('_')[1][1:])
            r = fold_result(np.load(run / 'pred_val.npy'), np.load(run / 'src_val.npy'),
                            np.load(run / 'pred_test.npy'), np.load(run / 'src_test.npy'), x=x)
            m = json.load(open(run / 'manifest.json'))
            per[(v, f, s)] = (r, m['params'])
    rows = []
    for v in variants:
        seeds = sorted({s for (vv, f, s) in per if vv == v})
        pds, pfs, full = [], [], []
        for s in seeds:
            items = [per.get((v, f, s)) for f in range(C.N_FOLDS)]
            if any(i is None or i[0] is None for i in items):
                continue
            tp = sum(i[0][0] for i in items); nt = sum(i[0][1] for i in items)
            fp = sum(i[0][2] for i in items); neg = sum(i[0][3] for i in items)
            pds.append(100 * tp / nt); pfs.append(100 * fp / neg); full.append(s)
        params = next((p for (vv, _, _), (_, p) in per.items() if vv == v), None)
        diff = []
        if v != 'E0':
            for s in full:
                a = [per.get((v, f, s)) for f in range(C.N_FOLDS)]; b = [per.get(('E0', f, s)) for f in range(C.N_FOLDS)]
                if all(i and i[0] for i in a + b):
                    pa = sum(i[0][0] for i in a) / sum(i[0][1] for i in a); pb = sum(i[0][0] for i in b) / sum(i[0][1] for i in b)
                    diff.append(100 * (pa - pb))
        rows.append(dict(變體=v, 說明=VARIANTS[v]['desc'], 參數量=params, 完整的種子數=len(full),
                         **{'測試集 PD (%)': np.mean(pds) if pds else np.nan,
                            'PD 標準差': np.std(pds, ddof=1) if len(pds) > 1 else np.nan,
                            '測試集實際 PFA (%)': np.mean(pfs) if pfs else np.nan,
                            '和 E0 的配對差 (PD 百分點)': np.mean(diff) if diff else np.nan,
                            '比 E0 好的種子數': f'{sum(d > 0 for d in diff)}/{len(diff)}' if diff else ''}))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- CFAR（基準與 E1）
def cfar_fold_result(kind, fold, ref=18, guard=6, rank=14, x=0.01):
    sp = C.fold_split(fold)
    out = []
    for part in ('val', 'test'):
        names = sp[part]
        P = np.concatenate([get_power(n) for n in names])
        src = np.concatenate([[n] * len(get_power(n)) for n in names])
        out.append((C.cfar_score(P, kind, guard=guard, ref=ref, rank=rank), src, P))
    (sv, srcv, Pv), (st, srct, Pt) = out
    return fold_result(sv, srcv, st, srct, cmp='>', grid=C.cfar_alphas(kind), merge=(Pv, Pt), x=x)
