"""Label jitter in single-person recordings: share of consecutive frame pairs whose labelled cell changes.
Usage: python label_jitter.py <folder with y_*_R18G6.mat>   (workspace/retrain_package/data/python)"""
import sys, glob, numpy as np
from scipy.io import loadmat
names = ['y_0_5m', 'y_1m', 'y_1_5m', 'y_2m', 'y_2_5m', 'y_3m', 'SF736_y_1_86m', 'SF736_y_2_76m']
print('recording,frames,frames_with_one_label,changed_pct,cells_used')
for n in names:
    d = loadmat(f'{sys.argv[1]}/{n}_R18G6.mat'); y = d[[k for k in d if not k.startswith('__')][0]].reshape(-1, 56)
    idx = np.array([np.argmax(r) if r.sum() == 1 else -1 for r in y]); ok = idx >= 0; pair = ok[1:] & ok[:-1]
    ch = 100 * (idx[1:] != idx[:-1])[pair].mean(); cells = sorted(set(idx[ok].tolist()))
    print(f'{n},{len(y)},{ok.sum()},{ch:.1f},{" ".join(map(str, cells))}')
