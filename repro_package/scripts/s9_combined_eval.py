"""S9：走廊＋會議室（SF736）合併資料集的評估（論文 4.4 節 p.83）。不重新訓練（SOP 只重訓 M36）。

取代：sf736_corridor.py:392 以後的評估段（載入 M36_sf736_corridor.h5；訓練段 :383-390 是註解）與 SF736.py。
  - 合併測試集 4,116 幀，門檻 0.5（>=）的 PD／PFA／PTA
  - 固定門檻掃描 vs 學長輸出 M36_SF736_corridor_total.xlsx
  - 正規化 CFAR 門檻套在模型輸出 vs 學長輸出 results(CA|GOCA|OS)_corridor_sf736.xlsx（論文沒有報這組數字）
  - SF736.py：走廊模型 LSTM_norm_model36_epoch150.h5 不重訓、直接測會議室全部 6,101 幀（論文沒有報）
輸入：$ORIG_PY/M36_sf736_corridor.h5、LSTM_norm_model36_epoch150.h5、23 段 X／y；$OUT_DIR/s5/cfar_combined_<種類>.npz
輸出：$OUT_DIR/s9/combined_fixed_threshold_sweep.csv、combined_cfar_<種類>.csv、result.json
"""
import os

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import numpy as np
import pandas as pd
import tensorflow as tf

from common import OUT as OUTROOT, PY, load_split, metrics_fast, metrics_verbatim, out_dir, save_result

OUT = out_dir('s9')
res = {}
d = load_split('combined')
X, y = d['X_test'], d['y_test']
res['s9.test_frames'] = int(X.shape[0])
m = tf.keras.models.load_model(str(PY / 'M36_sf736_corridor.h5'))
res['s9.params'] = int(m.count_params())
res['s9.test_loss_pct'] = 100 * float(m.evaluate(X, y, verbose=0)[0])
yp = m.predict(X, verbose=0)
v = metrics_verbatim(y, (yp >= 0.5).astype(int))
res['s9.thr0.5_PD_pct'], res['s9.thr0.5_PFA_pct'], res['s9.thr0.5_PTA_pct'] = (100 * x for x in v)

thr = np.linspace(0, 1, 1000)
sw = pd.DataFrame([(t, *metrics_fast(y, (yp >= t).astype(int))) for t in thr], columns=['Thresholds', 'TPR', 'FPR', 'PTA'])
sw.to_csv(OUT / 'combined_fixed_threshold_sweep.csv', index=False)
ref = pd.read_excel(PY / 'M36_SF736_corridor_total.xlsx')
for c in ('PTA', 'FPR', 'TPR'):
    res[f's9.sweep_{c}_maxabsdiff_vs_xlsx'] = float(np.abs(ref[c].values - sw[c].values).max())

n = yp.shape[0]
for kind in ('CA', 'GOCA', 'OS'):
    z = np.load(OUTROOT / 's5' / f'cfar_combined_{kind}.npz')
    S, a, pfa, fmax = z['S'], z['alpha'], z['pfa'], z['frame_max']
    assert S.shape[0] == n
    scale = (fmax / 0.8)[:, None]
    rows = [(float(np.float32(pfa[j])), *metrics_fast(y, (yp >= (a[j] * S / scale).astype(np.float32)).astype(int))) for j in range(len(a))]
    df = pd.DataFrame(rows, columns=['PFA', 'TPR', 'FPR', 'PTA'])
    df.to_csv(OUT / f'combined_cfar_{kind}.csv', index=False)
    ref = pd.read_excel(PY / f'results({kind})_corridor_sf736.xlsx')
    for c in ('TPR', 'FPR', 'PTA'):
        res[f's9.cfar_{kind}_{c}_maxabsdiff_vs_xlsx'] = float(np.abs(ref[c].values - df[c].values).max())

s = load_split('sf736_all')
m2 = tf.keras.models.load_model(str(PY / 'LSTM_norm_model36_epoch150.h5'))
v = metrics_verbatim(s['y_test'], (m2.predict(s['X_test'], verbose=0) >= 0.5).astype(int))
res['s9.cross_env_frames'] = int(s['X_test'].shape[0])
res['s9.cross_env_PD_pct'], res['s9.cross_env_PFA_pct'], res['s9.cross_env_PTA_pct'] = (100 * x for x in v)
for k, v in res.items():
    print(f'{k}: {v}')
save_result('s9', res)
