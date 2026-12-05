"""第 0 階段檢查（不訓練）：
  1. 23 段錄製：ab_common 從 IQ 重算的 W18G6 每幀正規化特徵，和學長 X_*_R18G6_norm.mat 逐位元相同；roi3 標籤和 y_*_R18G6.mat 相同
     （有 .mat 就直接比；沒有就比對學長檔案內容的 SHA-256 指紋）。
  2. 向量化的視窗索引和 ft_port.find_target 的迴圈版在 W∈{0,8,12,18,24}、G∈{0,6} 都相同（抽 50 幀）。
  3. 每個變體都能建出模型，列出參數量與輸入維度；特徵沒有 NaN／Inf（以第 0 折為例）。
輸出：$OUT_AB/check0.json，並印出摘要。
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ab_common as A
C = A.C
sys.path.insert(0, str(HERE))

# 學長 X_*_R18G6_norm.mat（X_feature_matrix，float64）與 y_*_R18G6.mat（y_label_matrix）內容的 SHA-256 前 16 碼
# （和 colab/M36_模型解說與消融實驗.ipynb 第 7 部分相同）。沒有學長的 .mat（例如在 Colab 上只下載了 IQ）時，改比對這個指紋。
SENIOR = {
 'no_one': ('60a796d7382ca020', 'abde067de2090502'), '0_5m': ('8b050dba4d2903ae', '52da44860ee84a27'),
 '1m': ('d0a477079ded9936', '09b45546357cc8d1'), '1_5m': ('e3a02be49a7b1c88', '71af4e6758b9a01b'),
 '2m': ('55c2f948f94c3ca6', '0b2077efbf055b2c'), '2_5m': ('38d5d253a86bb86a', 'f98df3a0a16e6ae9'),
 '3m': ('2ed7b5a691069b8a', '1bdf2ed36f94f113'), '1_3m_1_7m': ('4b525a536fb07a53', '6ff47884fa3b6635'),
 '1_5m_2_3m': ('5c4a9ddd50dd0178', 'db6680e4b3648986'), '1m_1_9m': ('b50a057c432762d4', '854ea247764a32af'),
 '1m_2_13m': ('4295bed659af17e1', '8b5a085e87917273'), '1m_2_95m': ('207b3c4d3b154613', 'bc1e14186d8d6768'),
 '0_85m_1_45m_2_32m': ('66d319f68c993e69', '3626ec8323d621f4'), '1_32m_2_4m_2_8m': ('37bdea6bf19e2ca7', '3bda37f6f6544ba3'),
 '1_3m_1_7m_2_28m': ('a1848acff7154fd2', 'e520ec91eefc295a'),
 'SF736_no_one': ('ec1ba92ffd61a9c5', '802a0b44b0335e55'), 'SF736_1_86m': ('abe26468bb70e892', 'a0aec626caa9cdb0'),
 'SF736_2_76m': ('aca233870608d7d5', 'baf081cbdbe3e3f0'), 'SF736_1_24m_1_9m': ('31947d68374b16c7', '1b43d2be10b32d13'),
 'SF736_0_75m_2_86m': ('d02cd7eada0fa6be', '6b98fe46ee3c4b89'), 'SF736_0_53m_1_17m_2_07m': ('1bf39018e828c017', 'e6a4f4342d215ceb'),
 'SF736_0_7m_1_16m_2_11m': ('31ec23344b805843', 'b12da9bfa554b4fc'), 'SF736_0_7m_1_16m_1_88m_2_63m': ('bdc512a2d846f13f', '5027a792a1d9af35'),
}


def sha(a):
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


HAVE_MAT = (C.DATA_PY / 'X_1m_R18G6_norm.mat').exists()
print('比對對象：', '學長的 X/y .mat 檔（' + str(C.DATA_PY) + '）' if HAVE_MAT else '學長 .mat 內容的 SHA-256 指紋（找不到 .mat 檔）', flush=True)
res = {'recordings': {}, 'window_vs_loop': {}, 'variants': {}, 'compared_against': 'mat' if HAVE_MAT else 'sha256'}
ok_all = True
for n in C.CORRIDOR + C.SF736:
    r = A.recording(n)
    X64 = A.features(A.frame_minmax(r['P']), A.BASE_FEAT)
    X = X64.astype(np.float32)
    if HAVE_MAT:
        Xm, ym = C.load_xy(n)
        same_x = bool(np.array_equal(X, Xm)); same_y = bool(np.array_equal(r['y_roi3'].astype(np.float32), ym))
        maxabs = float(np.abs(X - Xm).max())
    else:
        same_x = sha(X64.reshape(-1, 19)) == SENIOR[n][0]; same_y = sha(r['y_roi3'].astype(np.float64)) == SENIOR[n][1]
        maxabs = None
    nlab = {m: int(r[f'y_{m}'].sum()) for m in ('roi3', 'roi2', 'nominal')}
    res['recordings'][n] = dict(frames=int(len(X)), X_identical=same_x, y_identical=same_y, X_maxabs=maxabs,
                                label_counts=nlab, roi2_vs_roi3_cells_changed=int((r['y_roi2'] != r['y_roi3']).sum()),
                                nominal_vs_roi3_cells_changed=int((r['y_nominal'] != r['y_roi3']).sum()))
    ok_all &= same_x and same_y
    q = res['recordings'][n]
    print(f"{n:32s} {q['frames']:5d} 幀　特徵{'相同' if same_x else '不同！'}　標籤{'相同' if same_y else '不同！'}　"
          f"訓練標籤數 roi3/roi2/名目格 = {nlab['roi3']}/{nlab['roi2']}/{nlab['nominal']}", flush=True)

# 迴圈版（ft_port.find_target 的特徵部分，原樣）
def loop_X(d, W, G):
    X = np.zeros((56, W + 1))
    for i in range(1, 57):
        lag = [d[k - 1] if k >= 1 else 0 for k in range(i - W // 2 - G // 2, i - G // 2)]
        lead = [d[k - 1] if k <= 56 else 0 for k in range(i + G // 2 + 1, i + G // 2 + W // 2 + 1)]
        X[i - 1] = lag + [d[i - 1]] + lead
    return X

rng = np.random.default_rng(0)
r = A.recording('1m_2_13m'); D = A.frame_minmax(r['P'])
frames = rng.choice(len(D), 50, replace=False)
for W in (0, 8, 12, 18, 24):
    for G in (0, 6):
        Xv = A.features(D[frames], dict(A.BASE_FEAT, W=W, G=G))
        Xl = np.stack([loop_X(D[f], W, G) for f in frames])
        same = bool(np.array_equal(Xv, Xl)); ok_all &= same
        res['window_vs_loop'][f'W{W}_G{G}'] = same
print('視窗索引（向量化 vs 學長的迴圈寫法，W∈{0,8,12,18,24}×G∈{0,6}）：', '全部相同' if all(res['window_vs_loop'].values()) else res['window_vs_loop'], flush=True)

import tensorflow as tf  # noqa: E402
sp = C.fold_split(0)
for v, cfg in A.VARIANTS.items():
    feat = cfg['feat']
    stats = A.norm_stats(feat, sp['train'])
    X, ytr, yev, src = A.assemble(sp['val'], feat, stats)
    m = A.build_model(cfg['arch'], A.n_features(feat))
    res['variants'][v] = dict(params=int(m.count_params()), n_features=A.n_features(feat), X_shape=list(X.shape),
                              finite=bool(np.isfinite(X).all()), X_min=float(X.min()), X_max=float(X.max()),
                              train_label_pos=int(ytr.sum()), eval_label_pos=int(yev.sum()), note=cfg['note'])
    ok_all &= res['variants'][v]['finite']
    q = res['variants'][v]
    print(f"{v:18s} 參數 {q['params']:6d}　每格特徵 {q['n_features']:3d}　數值{'正常' if q['finite'] else '有 NaN/Inf！'}　{q['note']}", flush=True)
    tf.keras.backend.clear_session()

res['ALL_OK'] = bool(ok_all)
A.OUT_AB.mkdir(parents=True, exist_ok=True)
json.dump(res, open(A.OUT_AB / 'check0.json', 'w'), indent=1, ensure_ascii=False)
print('ALL_OK' if ok_all else 'CHECK_FAILED')
