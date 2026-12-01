"""S4：把每段錄製最後 20% 的背景相減 IQ 與標籤接起來，做成給傳統 CFAR 用的測試集。

取代：正式實驗/test_data.m（走廊 15 段）與 test_data2.m（走廊 15 段＋會議室 8 段）。
每段取的幀數 = 幀數 − int(幀數×0.8)，和 Python 的 80/20 切法相同；test_data.m:40-42 把這 15 個數寫死成
173, 204, 223, 212, 175, 274, 196, 181, 167, 163, 168, 186, 197, 169, 204，本腳本也會核對。
輸入：$ORIG_MAT/正式實驗/{,SF736_}Rx1_bg_IQ_<段>.mat、{,SF736_}y_<段>_R18G6.mat
比對對象：$ORIG_MAT/正式實驗/test_X.mat、test_label.mat、test_X_corridor_sf736.mat、test_label_corridor_sf736.mat
輸出：$OUT_DIR/s4/test_X.npy、test_label.npy、test_X_corridor_sf736.npy、test_label_corridor_sf736.npy、result.json
"""
import numpy as np

from common import CORRIDOR, FORMAL, SF736, load_mat, out_dir, save_result

OUT = out_dir('s4')
HARDCODED = [173, 204, 223, 212, 175, 274, 196, 181, 167, 163, 168, 186, 197, 169, 204]  # test_data.m:40-42


def build(items):
    Xs, ys, sizes = [], [], []
    for pre, n in items:
        iq = load_mat(FORMAL / f'{pre}Rx1_bg_IQ_{n}.mat', 'Rx1_bg_IQ')
        y = load_mat(FORMAL / f'{pre}y_{n}_R18G6.mat', 'y_label_matrix')
        k = iq.shape[1] - int(iq.shape[1] * 0.8)
        Xs.append(iq[:, -k:]); ys.append(y[-k:]); sizes.append(k)
    return np.hstack(Xs), np.vstack(ys), sizes


res = {}
cor = [('', n) for n in CORRIDOR]
X, y, sizes = build(cor)
res['s4.sizes_equal_test_data_m'] = sizes == HARDCODED
ref_X, ref_y = load_mat(FORMAL / 'test_X.mat', 'test_X'), load_mat(FORMAL / 'test_label.mat', 'test_label')
res['s4.test_X_shape'] = list(X.shape)
res['s4.test_X_equal'] = bool(X.shape == ref_X.shape and np.array_equal(X, ref_X))
res['s4.test_label_equal'] = bool(y.shape == ref_y.shape and np.array_equal(y, ref_y))
np.save(OUT / 'test_X.npy', X); np.save(OUT / 'test_label.npy', y)

X2, y2, _ = build(cor + [('SF736_', n) for n in SF736])
ref_X2 = load_mat(FORMAL / 'test_X_corridor_sf736.mat', 'test_X')
ref_y2 = load_mat(FORMAL / 'test_label_corridor_sf736.mat', 'test_label')
res['s4.test_X_corridor_sf736_shape'] = list(X2.shape)
res['s4.test_X_corridor_sf736_equal'] = bool(X2.shape == ref_X2.shape and np.array_equal(X2, ref_X2))
res['s4.test_label_corridor_sf736_equal'] = bool(y2.shape == ref_y2.shape and np.array_equal(y2, ref_y2))
np.save(OUT / 'test_X_corridor_sf736.npy', X2); np.save(OUT / 'test_label_corridor_sf736.npy', y2)

for k, v in res.items():
    print(f'{k}: {v}')
save_result('s4', res)
