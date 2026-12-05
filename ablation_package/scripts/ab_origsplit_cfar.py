"""學長的切法（每段走廊錄製前 80% 幀訓練、後 20% 測試；LSTM_norm.py:87-91）下，M36 vs CFAR（固定 18/6 與調參）。

兩種定門檻／挑設定的方式（規則 a，PFA 1%）：
  T：在「測試集」上定（學長的做法：M36 是用測試集從 36 組裡挑的）。
     每個方法 = 測試集 ROC 在實際 PFA 1% 的 PD（內插，rt_common.pd_at_pfa）；CFAR 的設定也在測試集上挑 PD 最高的。
  V：在「前 80%」上定，再原封不動套到後 20%。CFAR 沒有訓練，前 80% 就是乾淨的調參資料；
     M36 是用這 80% 訓練的，在它上面定門檻有偏差，所以 M36 的 V 只是參考。
會議室 SF736（8 段全部幀，從沒訓練）：用 V 方式定好的設定和門檻；M36 另外列出「門檻＝測試集實際 PFA 1% 那一點」。
資料：IQ（DATA_IQ）；特徵與標籤 = ab_common 從 IQ 重算（和學長 X/y .mat 逐位元相同）；M36 = 學長的 LSTM_norm_model36_epoch150.h5。
網格和 ab_cfar_tune.py 相同（參考格 8–54、保護格 0–6、OS rank = ref×{0.5,0.625,0.75} 加上 18/6/14）。
用法：python ab_origsplit_cfar.py --model <M36 .h5> [--K 4]     輸出：$OUT_AB/origsplit/（--K 4：$OUT_AB/origsplit_K4/）
--K：CFAR 的功率先做多幀平均（ab_common.avg_frames；整段錄製先平均再切 80/20，所以後 20% 開頭會用到前 80% 最後幾幀，
     這是「只看過去」的正常做法）。M36 那一列不受影響。
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ab_common as A
C = A.C

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True)
ap.add_argument('--K', type=int, default=1)
a = ap.parse_args()
OUT = A.OUT_AB / ('origsplit' if a.K == 1 else f'origsplit_K{a.K}'); OUT.mkdir(parents=True, exist_ok=True)
X_ = 0.01
REFS, GUARDS, QS = (8, 12, 18, 24, 32, 40, 48, 54), (0, 2, 4, 6), (0.5, 0.625, 0.75)


def configs(kind):
    out = []
    for ref in REFS:
        for g in GUARDS:
            if kind == 'OS':
                ranks = sorted({max(1, int(round(ref * q))) for q in QS} | ({14} if ref == 18 else set()))
                out += [(ref, g, k) for k in ranks]
            else:
                out.append((ref, g, None))
    return out


# ---- 資料：前 80% / 後 20%（k = int(幀數 × 0.8)，LSTM_norm.py 的寫法）、SF736 全部 ----
parts = {'train80': [], 'test20': [], 'sf736': []}
for n in C.CORRIDOR:
    r = A.recording(n); k = int(len(r['P']) * 0.8)
    parts['train80'].append((n, slice(0, k))); parts['test20'].append((n, slice(k, None)))
for n in C.SF736:
    parts['sf736'].append((n, slice(None)))


def gather(part):
    P, X, y, src = [], [], [], []
    for n, s in parts[part]:
        r = A.recording(n)
        Pf = A.avg_frames(C.load_power(n), a.K)[s]               # CFAR 用的功率（和 ab_cfar_tune 相同；--K 時先多幀平均）
        P.append(Pf); X.append(A.features(A.frame_minmax(r['P']), A.BASE_FEAT)[s].astype(np.float32))
        y.append(r['y_roi3'][s].astype(np.float32)); src += [n] * len(Pf)
    y = np.concatenate(y); src = np.array(src)
    return dict(P=np.concatenate(P), X=np.concatenate(X), y=y, src=src, tg=C.build_targets(y, C.nominal_bins(src)))


D = {p: gather(p) for p in parts}
print({p: len(d['y']) for p, d in D.items()}, flush=True)       # 應該 test20 = 2892 幀（論文 p.73）


def curve(score, tg, grid, cmp):
    cnt, nt, neg = C.evaluate_counts(score, tg, grid, None, cmp, rules=('a_per_cell',))
    return C.curve_from_counts(cnt['a_per_cell'], nt, neg)


def at(score, tg, thr, cmp):
    c, nt, neg = C.evaluate_counts(score, tg, [thr], None, cmp, rules=('a_per_cell',))
    return c['a_per_cell'][0, 1] / nt, c['a_per_cell'][0, 2] / neg


def qgrid(score, tg):
    m = np.ones(score.shape, bool)
    for i, t in enumerate(tg):
        m[i, t] = False
    fin = score[m & np.isfinite(score)]
    return np.unique(np.quantile(fin, np.linspace(0.95, 0.9995, 400)))


rows = []
# ---- M36 ----
import tensorflow as tf  # noqa: E402
tf.config.threading.set_intra_op_parallelism_threads(8)
m = tf.keras.models.load_model(a.model, compile=False)
pred = {p: m.predict(D[p]['X'], batch_size=512, verbose=0) for p in D}
cT = curve(pred['test20'], D['test20']['tg'], C.NN_THR, '>=')
pdT = C.pd_at_pfa(cT, X_); thrT = C.threshold_at_pfa(cT, X_)
cV = curve(pred['train80'], D['train80']['tg'], C.NN_THR, '>=')
thrV = C.threshold_at_pfa(cV, X_)
pdV, pfV = at(pred['test20'], D['test20']['tg'], thrV, '>=')
sfT = at(pred['sf736'], D['sf736']['tg'], thrT, '>=') if thrT is not None else (np.nan, np.nan)
sfV = at(pred['sf736'], D['sf736']['tg'], thrV, '>=')
pd05, pf05 = at(pred['test20'], D['test20']['tg'], 0.5, '>=')
rows.append(dict(method='M36', setting='學長的模型', T_test_PD=pdT, V_cfg='—', V_thr=thrV, V_test_PD=pdV, V_test_PFA=pfV,
                 sf736_PD_V=sfV[0], sf736_PFA_V=sfV[1], sf736_PD_T=sfT[0], sf736_PFA_T=sfT[1], thr05_test_PD=pd05, thr05_test_PFA=pf05))
print(rows[-1], flush=True)

# ---- CFAR ----
per = []
for kind in C.CFAR_KINDS:
    best = {'T': None, 'V': None}; default = None
    for cfg in configs(kind) + ([(18, 6, 14)] if kind == 'OS' else []):
        ref, g, k = cfg
        sc = {p: C.cfar_score(D[p]['P'], kind, guard=g, ref=ref, rank=k if k else 14) for p in D}
        ct = curve(sc['test20'], D['test20']['tg'], qgrid(sc['test20'], D['test20']['tg']), '>')
        cv = curve(sc['train80'], D['train80']['tg'], qgrid(sc['train80'], D['train80']['tg']), '>')
        tv = C.threshold_at_pfa(cv, X_)
        it = dict(kind=kind, ref=ref, guard=g, rank=k, T_test_PD=C.pd_at_pfa(ct, X_), V_train80_PD=C.pd_at_pfa(cv, X_), V_thr=tv)
        if tv is not None:
            it['V_test_PD'], it['V_test_PFA'] = at(sc['test20'], D['test20']['tg'], tv, '>')
            it['sf736_PD_V'], it['sf736_PFA_V'] = at(sc['sf736'], D['sf736']['tg'], tv, '>')
        per.append(it)
        if it['T_test_PD'] is not None and (best['T'] is None or it['T_test_PD'] > best['T']['T_test_PD']):   # None：這個設定到不了 PFA 1%
            best['T'] = it
        if tv is not None and it['V_train80_PD'] is not None and (best['V'] is None or it['V_train80_PD'] > best['V']['V_train80_PD']):
            best['V'] = it
        if cfg == (18, 6, 14 if kind == 'OS' else None):
            default = it
    for tag, T, V in (('固定 18/6', default, default), ('調參', best['T'], best['V'])):
        rows.append(dict(method=f'{kind}-CFAR', setting=tag,
                         T_cfg=f"{T['ref']}/{T['guard']}" + (f"/{T['rank']}" if T['rank'] else ''), T_test_PD=T['T_test_PD'],
                         V_cfg=f"{V['ref']}/{V['guard']}" + (f"/{V['rank']}" if V['rank'] else ''), V_thr=V['V_thr'],
                         V_test_PD=V['V_test_PD'], V_test_PFA=V['V_test_PFA'], sf736_PD_V=V['sf736_PD_V'], sf736_PFA_V=V['sf736_PFA_V']))
        print(rows[-1], flush=True)

keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
with open(OUT / 'table_origsplit.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(rows)
pk = sorted({k for r in per for k in r}, key=lambda k: list(per[0]).index(k) if k in per[0] else 99)
with open(OUT / 'per_config.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, pk); w.writeheader(); w.writerows(per)
print('done', OUT)
