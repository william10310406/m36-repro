"""S6b：最終模型 M36 的評估（論文 4.3 節：圖 4.9、4.12、4.13、4.14 與內文數字）。

取代：LSTM_norm_performance.py
  - :218-347 門檻 0.5 的 PD/PFA/PTA
  - :392、:435-463 固定門檻掃描（原檔是註解）→ 學長輸出 M36_PTA.xlsx
  - :394-429 把正規化 CFAR 門檻套在模型輸出上（原檔是註解，且只寫了 CA 的檔名）→ results(CA|GOCA|OS).xlsx
模型：$ORIG_PY/LSTM_norm_model36_epoch150.h5。
CFAR 門檻：用 S5 的 $OUT_DIR/s5/cfar_corridor_<種類>.npz 重建（與學長的 *_th_log_norm.mat 一致性已在 S5 核對）。
輸出：$OUT_DIR/s6/y_pred_m36.npy、m36_fixed_threshold_sweep.csv、m36_cfar_<種類>.csv、fig4_9_like.png、result.json
"""
import os

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import numpy as np
import pandas as pd
import tensorflow as tf

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from common import OUT as OUTROOT, PY, load_split, metrics_fast, metrics_verbatim, out_dir, save_result

OUT = out_dir('s6')
d = load_split('corridor')
Xte, yte = d['X_test'], d['y_test']
res = {'s6b.test_frames': int(Xte.shape[0])}

model = tf.keras.models.load_model(str(PY / 'LSTM_norm_model36_epoch150.h5'))
y_pred = model.predict(Xte, verbose=0)
np.save(OUT / 'y_pred_m36.npy', y_pred)
v = metrics_verbatim(yte, (y_pred >= 0.5).astype(int))
assert np.allclose(v, metrics_fast(yte, (y_pred >= 0.5).astype(int)))
res.update({'s6b.thr0.5_PD_pct': 100 * v[0], 's6b.thr0.5_PFA_pct': 100 * v[1], 's6b.thr0.5_PTA_pct': 100 * v[2]})

# ---- 固定門檻掃描（np.linspace(0, 1, 1000)，同 M36_PTA.xlsx 的 Thresholds 欄）----
thr = np.linspace(0, 1, 1000)
sw = pd.DataFrame([(t, *metrics_fast(yte, (y_pred >= t).astype(int))) for t in thr], columns=['Thresholds', 'TPR', 'FPR', 'PTA'])
sw.to_csv(OUT / 'm36_fixed_threshold_sweep.csv', index=False)
ref = pd.read_excel(PY / 'M36_PTA.xlsx')
res['s6b.sweep_thresholds_equal_xlsx'] = bool(np.allclose(ref['Thresholds'].values, sw['Thresholds'].values, atol=1e-12))
res['s6b.sweep_PTA_maxabsdiff_vs_M36_PTA_xlsx'] = float(np.abs(ref['PTA'].values - sw['PTA'].values).max())
inner = sw.iloc[1:-1]  # 論文 p.80 說掃描範圍 0.001–0.999；去掉 0 與 1 兩端
res['s6b.fixed_FPR_max_pct'] = 100 * float(inner.FPR.max())
res['s6b.fixed_TPR_at_FPR_max_pct'] = 100 * float(inner.TPR[inner.FPR.idxmax()])
res['s6b.fixed_TPR_min_pct'] = 100 * float(inner.TPR.min())
res['s6b.fixed_PTA_max'] = float(sw.PTA.max())
res['s6b.fixed_PTA_argmax_threshold'] = float(sw.Thresholds[sw.PTA.idxmax()])

# ---- 正規化 CFAR 門檻套在模型輸出（M36 (CA/GOCA/OS-CFAR)）----
n = y_pred.shape[0]
curves = {}
for kind in ('CA', 'GOCA', 'OS'):
    z = np.load(OUTROOT / 's5' / f'cfar_corridor_{kind}.npz')
    S, a, pfa, fmax = z['S'], z['alpha'], z['pfa'], z['frame_max']
    assert S.shape[0] == n
    scale = (fmax / 0.8)[:, None]
    rows = []
    for j in range(len(a)):
        seg = (a[j] * S / scale).astype(np.float32)
        rows.append((float(np.float32(pfa[j])), *metrics_fast(yte, (y_pred >= seg).astype(int))))
    df = pd.DataFrame(rows, columns=['PFA', 'TPR', 'FPR', 'PTA'])
    df.to_csv(OUT / f'm36_cfar_{kind}.csv', index=False)
    curves[kind] = df
    ref = pd.read_excel(PY / f'results({kind}).xlsx')
    for c in ('PFA', 'TPR', 'FPR', 'PTA'):
        res[f's6b.cfar_{kind}_{c}_maxabsdiff_vs_xlsx'] = float(np.abs(ref[c].values - df[c].values).max())
    res[f's6b.cfar_{kind}_FPR_max_pct'] = 100 * float(df.FPR.max())
    res[f's6b.cfar_{kind}_TPR_min_pct'] = 100 * float(df.TPR.min())
    res[f's6b.cfar_{kind}_PTA_at_pfa0.001'] = float(df.PTA.iloc[0])
res['s6b.cfar_FPR_max_of_three_pct'] = max(res[f's6b.cfar_{k}_FPR_max_pct'] for k in ('CA', 'GOCA', 'OS'))

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(100 * inner.FPR, 100 * inner.TPR, label='M36 (Fixed-Thr)')
for kind, df in curves.items():
    ax.plot(100 * df.FPR, 100 * df.TPR, label=f'M36 ({kind}-CFAR norm.)')
ax.set(xlabel='PFA (%)', ylabel='PD (%)', title='S6b: M36 ROC (cf. thesis Fig 4.9 / 4.12)')
ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(OUT / 'fig4_12_like.png', dpi=120)

for k, v in res.items():
    print(f'{k}: {v}')
save_result('s6', res)
