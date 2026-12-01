"""S5：對測試集每一幀、999 個預期 PFA（0.001–0.999），算三種傳統 CFAR 的門檻，再做「縮放到 0–0.8」的正規化；
和學長的門檻檔逐元素比對。

取代：正式實驗/cfar_prob_th.m（MATLAB，要 Phased Array System Toolbox）。CFAR 規則在 cfar_lib.py。
正規化（cfar_prob_th.m:85-139）：每一幀取「999 個 PFA × 57 列」裡的最大值 m，門檻 ÷ (m/0.8)；第 57 列存 PFA 本身。
輸入：$OUT_DIR/s4/test_X.npy、test_X_corridor_sf736.npy（S4 的產物）
比對對象：$ORIG_MAT/正式實驗/{CA,GOCA,OS}CFAR_th_log.mat、…_th_log_norm.mat（走廊，57×2,889,108）
         以及 …_th_log_corridor_sf736.mat、…_th_log_corridor_sf736_norm.mat（合併，57×4,111,884）
輸出：$OUT_DIR/s5/cfar_<資料集>_<種類>.npz（統計量 S、比例因子 α、每幀最大值；S6/S9 用來重建門檻）、result.json
注意：每個門檻檔 0.7–1 GB，一次只載入一個；整步約 5–10 分鐘。
"""
import time

import numpy as np

from cfar_lib import ALPHA, power_from_iq, pfa_grid, stats
from common import FORMAL, OUT as OUTROOT, load_mat, out_dir, save_result

OUT = out_dir('s5')
pfas = pfa_grid()
res = {}
for ds, x_npy, suffix in (('corridor', 'test_X.npy', ''), ('combined', 'test_X_corridor_sf736.npy', '_corridor_sf736')):
    P = power_from_iq(np.load(OUTROOT / 's4' / x_npy))
    N = P.shape[0]
    for kind in ('CA', 'GOCA', 'OS'):
        t0 = time.time()
        S = stats(P, kind)
        a = np.array([ALPHA[kind](p) for p in pfas])
        # 每幀在全部 PFA、全部 57 列中的最大值（第 57 列是 PFA，最大 0.999）
        fmax = np.maximum((a.max() * S).max(1), 0.999)
        np.savez(OUT / f'cfar_{ds}_{kind}.npz', S=S, alpha=a, pfa=pfas, frame_max=fmax)

        th = load_mat(FORMAL / f'{kind}CFAR_th_log{suffix}.mat', f'{kind}CFAR_th_log')
        assert th.shape == (57, N * len(pfas)), th.shape
        res[f's5.{ds}.{kind}.shape'] = list(th.shape)
        rel_raw, row57_ok = 0.0, True
        for j in range(len(pfas)):
            blk = th[:, j * N:(j + 1) * N].astype(float)
            ours = a[j] * S.T
            d = np.abs(blk[:56] - ours)
            rel_raw = max(rel_raw, float((d / np.maximum(np.abs(ours), 1e-6)).max()))
            row57_ok &= bool(np.all(blk[56] == np.float32(pfas[j])))
        del th
        thn = load_mat(FORMAL / f'{kind}CFAR_th_log{suffix}_norm.mat', f'{kind}CFAR_th_log_norm')
        rel_norm = 0.0
        for j in range(len(pfas)):
            blk = thn[:56, j * N:(j + 1) * N].astype(float)
            ours = (a[j] * S / (fmax[:, None] / 0.8)).T
            rel_norm = max(rel_norm, float((np.abs(blk - ours) / np.maximum(np.abs(ours), 1e-6)).max()))
        del thn
        res[f's5.{ds}.{kind}.max_rel_err_raw'] = rel_raw
        res[f's5.{ds}.{kind}.max_rel_err_norm'] = rel_norm
        res[f's5.{ds}.{kind}.row57_pfa_equal'] = row57_ok
        print(ds, kind, f'raw {rel_raw:.3g}  norm {rel_norm:.3g}  row57 {row57_ok}  ({time.time() - t0:.0f} s)', flush=True)

res['s5.max_rel_err_all'] = max(v for k, v in res.items() if 'max_rel_err' in k)
res['s5.row57_all_equal'] = all(v for k, v in res.items() if k.endswith('row57_pfa_equal'))
save_result('s5', res)
