"""S6a：用學長的 36 個模型重算論文表 4.4（門檻 0.5）的 Test loss、PD、PFA、PTA、Param。

取代：LSTM_norm_performance.py:218-347 的兩個評估函式（原檔的呼叫行 :349-350 是註解，直接跑不會算表 4.4）。
模型：$ORIG_PY/LSTM_norm_model{1..36}_epoch150.h5（與 LSTM_norm.py:348 存檔的檔名相同）。
資料：走廊測試集 2,892 幀（common.load_split('corridor')）。門檻比較用 >=（LSTM_norm_performance.py:321-322）。
對照：data/thesis_table4_4.csv（從論文表 4.4 p.78–79 抄下來的 36 列）。論文數字到小數第 2 位，所以「相符」= 四捨五入到 2 位後相同。
輸出：$OUT_DIR/s6/table44.csv、result.json
"""
import os

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import numpy as np
import pandas as pd
import tensorflow as tf

from common import PKG, PY, load_split, metrics_fast, out_dir, save_result

OUT = out_dir('s6')
d = load_split('corridor')
X, y = d['X_test'], d['y_test']
ref = pd.read_csv(PKG / 'data' / 'thesis_table4_4.csv')
rows = []
for i in range(1, 37):
    m = tf.keras.models.load_model(str(PY / f'LSTM_norm_model{i}_epoch150.h5'))
    loss = float(m.evaluate(X, y, verbose=0)[0])
    yp = m.predict(X, verbose=0)
    pd_, pfa, pta = metrics_fast(y, (yp >= 0.5).astype(int))
    r = ref.iloc[i - 1]
    rows.append(dict(M=i, params=m.count_params(), TestLoss_pct=100 * loss, PD_pct=100 * pd_, PFA_pct=100 * pfa,
                     PTA_pct=100 * pta, thesis_Param=int(r.Param), thesis_TestLoss_pct=r.TestLoss_pct,
                     thesis_PD_pct=r.PD_pct, thesis_PFA_pct=r.PFA_pct, thesis_PTA_pct=r.PTA_pct))
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    tf.keras.backend.clear_session()
df = pd.DataFrame(rows)
res = {}
for c in ('TestLoss_pct', 'PD_pct', 'PFA_pct', 'PTA_pct'):
    diff = (df[c].round(2) - df['thesis_' + c]).abs()
    df[c + '_match'] = diff <= 0.005 + 1e-9
    res[f's6a.{c}_n_match'] = int(df[c + '_match'].sum())
    res[f's6a.{c}_maxabsdiff'] = float((df[c] - df['thesis_' + c]).abs().max())
df['params_match'] = df.params == df.thesis_Param
res['s6a.params_n_match'] = int(df.params_match.sum())
m36 = df.iloc[35]
res.update({'s6a.M36_params': int(m36.params), 's6a.M36_TestLoss_pct': m36.TestLoss_pct, 's6a.M36_PD_pct': m36.PD_pct,
            's6a.M36_PFA_pct': m36.PFA_pct, 's6a.M36_PTA_pct': m36.PTA_pct})
df.to_csv(OUT / 'table44.csv', index=False)
for k, v in res.items():
    print(f'{k}: {v}')
save_result('s6', res)
