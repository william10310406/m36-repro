"""S6c：三種傳統 CFAR 直接用在功率上的 PD／PFA／PTA 曲線（論文圖 4.9、4.10、4.11 的 CA／GOCA／OS-CFAR 三條線）。

取代：正式實驗/Performance.m ＋ CFAR_detection.m ＋ Performance_evaluation.m（MATLAB）。
  產生論文曲線的那一版 MATLAB 程式沒有保留（現存版只算一個 PFA 點），這裡照現存程式的定義重算：
  偵測 = 功率 > 門檻；PD、PFA、PTA 逐幀算再對所有幀平均（與 Python 的三個指標同定義）。
輸入：$OUT_DIR/s4/test_X.npy、test_label.npy；$OUT_DIR/s5/cfar_corridor_<種類>.npz
輸出：$OUT_DIR/s6/classic_cfar_<種類>.csv、fig4_9_classic.png、result.json
"""
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from cfar_lib import power_from_iq
from common import OUT as OUTROOT, out_dir, save_result

OUT = out_dir('s6')
P = power_from_iq(np.load(OUTROOT / 's4' / 'test_X.npy'))
Y = np.load(OUTROOT / 's4' / 'test_label.npy').astype(int) == 1


def frame_metrics(det):
    npos = Y.sum(1); tp = (Y & det).sum(1); fp = (~Y & det).sum(1); fn = (Y & ~det).sum(1)
    pd_ = np.where(npos > 0, tp / np.maximum(npos, 1), (det.sum(1) == 0).astype(float))
    return pd_.mean(), (fp / (56 - npos)).mean(), ((fp + fn) == 0).mean()


res = {}
fig, ax = plt.subplots(figsize=(6, 4))
for kind in ('CA', 'GOCA', 'OS'):
    z = np.load(OUTROOT / 's5' / f'cfar_corridor_{kind}.npz')
    S, a, pfa = z['S'], z['alpha'], z['pfa']
    rows = [(pfa[j], *frame_metrics(P > (a[j] * S).astype(np.float32))) for j in range(len(a))]
    df = pd.DataFrame(rows, columns=['expected_PFA', 'PD', 'PFA', 'PTA'])
    df.to_csv(OUT / f'classic_cfar_{kind}.csv', index=False)
    res[f's6c.{kind}_PFA_max_pct'] = 100 * float(df.PFA.max())
    res[f's6c.{kind}_PD_min_pct'] = 100 * float(df.PD.min())
    res[f's6c.{kind}_PD_max_pct'] = 100 * float(df.PD.max())
    ax.plot(100 * df.PFA, 100 * df.PD, label=f'{kind}-CFAR')
ax.set(xlabel='Actual PFA (%)', ylabel='PD (%)', title='S6c: classic CFAR on power (cf. thesis Fig 4.9)')
ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(OUT / 'fig4_9_classic.png', dpi=120)
for k, v in res.items():
    print(f'{k}: {v}')
save_result('s6', res)
