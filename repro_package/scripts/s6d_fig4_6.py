"""S6d：論文圖 4.6（單幀偵測範例）與圖 4.7（三個混淆矩陣），走廊測試集第 1816 幀（1 起算）。

取代：正式實驗/Three_frame.m（MATLAB）。
  (a) OS-CFAR 直接用在功率上：參考格 18、rank 14、預期 PFA 1e-6；保護格用程式實際的 0（Three_frame.m:149），
      另外也算論文寫的保護格 6 當對照
  (b) M36 輸出 ≥ 固定門檻 0.5
  (c) M36 輸出 ≥ 正規化 OS-CFAR 門檻：門檻 ÷ (6 個 PFA {1e-1..1e-6} × 56 格的最大值 / 0.8)（Three_frame.m:20-25、85-144）
  注意：Three_frame.m:199-200 畫 (b)(c) 時用的是寫死的機率向量；這裡用模型的真實輸出（偵測結果一樣）。
輸入：$OUT_DIR/s4/test_X.npy、test_label.npy；$OUT_DIR/s6/y_pred_m36.npy（S6b 的產物）
輸出：$OUT_DIR/s6/fig4_6_redrawn.png、result.json
"""
import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from cfar_lib import os_alpha, stats
from common import OUT as OUTROOT, out_dir, save_result

OUT = out_dir('s6')
F = 1816 - 1
tX = np.load(OUTROOT / 's4' / 'test_X.npy')
lab = np.load(OUTROOT / 's4' / 'test_label.npy')[F].astype(int)
x = tX[0::2, F].astype(float) ** 2 + tX[1::2, F].astype(float) ** 2
yp = np.load(OUTROOT / 's6' / 'y_pred_m36.npy')[F]


def os_th(p, G):
    return os_alpha(p) * stats(x[None, :], 'OS', G=G)[0]


def conf(det):
    p = np.zeros(56, int); p[det] = 1
    return dict(TP=int(((p == 1) & (lab == 1)).sum()), FP=int(((p == 1) & (lab == 0)).sum()),
                FN=int(((p == 0) & (lab == 1)).sum()), TN=int(((p == 0) & (lab == 0)).sum()))


th6 = os_th(1e-6, 0)
det_a = np.where(x > th6)[0]
det_a_g6 = np.where(x > os_th(1e-6, 6))[0]
thn = th6 / (max(os_th(p, 0).max() for p in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6)) / 0.8)
det_b = np.where(yp >= 0.5)[0]
det_c = np.where(yp >= thn)[0]
res = {}
for tag, det in (('a', det_a), ('a_guard6', det_a_g6), ('b', det_b), ('c', det_c)):
    for k, v in conf(det).items():
        res[f's6d.fig4_7{tag}_{k}'] = v
res['s6d.target_bins'] = np.where(lab == 1)[0].tolist()

r = np.arange(56) * 0.0833
fig, ax = plt.subplots(1, 3, figsize=(10, 3.2))
ax[0].plot(r, x, lw=.8, label='Range profile'); ax[0].plot(r, th6, '--r', lw=.8, label='OS-CFAR (1e-6, guard 0)')
ax[0].plot(det_a * .0833, x[det_a], 'r*'); ax[0].set(xlim=(0, 5), ylim=(0, 1500), xlabel='Range (m)\n(a)', ylabel='Power')
for i, (t, det) in enumerate(((np.full(56, .5), det_b), (thn, det_c))):
    a = ax[i + 1]; a.plot(r, yp, lw=.8, label='M36 output'); a.plot(r, t, '--r', lw=.8, label='threshold')
    a.plot(det * .0833, yp[det], 'r*'); a.set(xlim=(0, 5), ylim=(0, 1.02), xlabel=f'Range (m)\n({"bc"[i]})', ylabel='Probability')
for a in ax:
    for t in np.where(lab == 1)[0]:
        a.axvline(t * .0833, color='k', lw=.5)
    a.legend(fontsize=6)
fig.suptitle('S6d: corridor test frame 1816 (cf. thesis Fig 4.6)', fontsize=9); fig.tight_layout()
fig.savefig(OUT / 'fig4_6_redrawn.png', dpi=120)
for k, v in res.items():
    print(f'{k}: {v}')
save_result('s6', res)
