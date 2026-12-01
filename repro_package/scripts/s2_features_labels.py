"""S2：從背景相減後的 IQ 重新產生特徵 X 與標籤 y，和學長的檔逐元素比對；並算資料集大小。

取代：正式實驗/Feature_Label.m ＋ 正式實驗/FindTarget.m（MATLAB）。Python 版函式在 findtarget_port.py。
輸入：$ORIG_MAT/正式實驗/{,SF736_}Rx1_bg_IQ_<段>.mat（23 段）
比對對象：$ORIG_MAT/正式實驗/{,SF736_}X_<段>_R18G6_norm.mat、{,SF736_}y_<段>_R18G6.mat；
         以及 Python 包裡同名的副本（$ORIG_PY/…，訓練程式實際讀的是這一份）
輸出：$OUT_DIR/s2/result.json、s2/per_recording.csv、s2/X_<段>.npy 與 y_<段>.npy（重算結果，可供檢查）
"""
import csv
import hashlib

import numpy as np

from common import (CORRIDOR, FORMAL, PY, RANGES_CORRIDOR, RANGES_SF736, SF736, load_mat, out_dir,
                    radar_sample_num, save_result)
from findtarget_port import find_target, power

OUT = out_dir('s2')
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()

rows, res = [], {}
tot = {'targets': 0, 'nopeak': 0, 'dup': 0}
sizes = {'corridor': [0, 0, 0], 'combined': [0, 0, 0]}
for env, table, pre in (('corridor', RANGES_CORRIDOR, ''), ('SF736', RANGES_SF736, 'SF736_')):
    for name in (CORRIDOR if env == 'corridor' else SF736):
        rng = table[name]
        pw = power(load_mat(FORMAL / f'{pre}Rx1_bg_IQ_{name}.mat', 'Rx1_bg_IQ'))
        Xs, ys, st = [], [], []
        for f in range(pw.shape[1]):
            X, y, s = find_target(pw[:, f], rng)
            Xs.append(X); ys.append(y); st += s
        Xn, yn = np.vstack(Xs), np.vstack(ys)
        np.save(OUT / f'X_{pre}{name}.npy', Xn); np.save(OUT / f'y_{pre}{name}.npy', yn)
        xf, yf = f'{pre}X_{name}_R18G6_norm.mat', f'{pre}y_{name}_R18G6.mat'
        Xold = load_mat(FORMAL / xf, 'X_feature_matrix')
        yold = load_mat(FORMAL / yf, 'y_label_matrix')
        r = dict(env=env, recording=name, frames=pw.shape[1], persons=len(rng),
                 X_maxabsdiff=float(np.nanmax(np.abs(Xn - Xold))), X_nan=int(np.isnan(Xn).sum()),
                 y_equal=bool(np.array_equal(yn, yold)), y_diff_cells=int((yn != yold).sum()),
                 person_frames=len(st), nopeak=st.count('nopeak'), dup=st.count('dup'),
                 python_copy_X_same=sha(FORMAL / xf) == sha(PY / xf),
                 python_copy_y_same=sha(FORMAL / yf) == sha(PY / yf))
        rows.append(r); print(r)
        for k in tot:
            tot[k] += r['person_frames' if k == 'targets' else k]
        n = pw.shape[1]
        tr = int(n * 0.8)  # 等同 calculate_train_test_size(X, 0.8, 56) 的幀數
        for key in (['corridor', 'combined'] if env == 'corridor' else ['combined']):
            sizes[key][0] += n; sizes[key][1] += tr; sizes[key][2] += n - tr

with open(OUT / 'per_recording.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

res['s2.n_recordings'] = len(rows)
res['s2.X_maxabsdiff_all'] = max(r['X_maxabsdiff'] for r in rows)
res['s2.X_nan_total'] = sum(r['X_nan'] for r in rows)
res['s2.y_equal_count'] = sum(r['y_equal'] for r in rows)
res['s2.python_copies_identical_count'] = sum(r['python_copy_X_same'] and r['python_copy_y_same'] for r in rows)
res['s2.corridor_total'], res['s2.corridor_train'], res['s2.corridor_test'] = sizes['corridor']
res['s2.combined_total'], res['s2.combined_train'], res['s2.combined_test'] = sizes['combined']
res['s2.person_frames'] = tot['targets']
res['s2.person_frames_unlabelled'] = tot['nopeak'] + tot['dup']
for k, v in res.items():
    print(f'{k}: {v}')
save_result('s2', res)
