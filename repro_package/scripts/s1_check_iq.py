"""S1：檢查 MATLAB 擷取程式（正式實驗/radar_IQ_data.m）存下來的 IQ 檔，並重算論文圖 3.2、3.5、3.6 的數字。

radar_IQ_data.m 要接雷達板的序列埠才能執行，無法重跑；本步驟改成檢查它的產物：
  - 每段錄製的 IQ 矩陣大小（112 列 = 56 個距離格 × I、Q 兩個分量；欄 = 幀數）、資料型別
  - 走廊 15 段、會議室 8 段的總幀數
  - 圖 3.5：6 段單人錄製「背景相減後功率對所有幀取平均」，取人所在距離 ±3 格內的最大值
    （取代 正式實驗/avg.m 與 正式實驗/IQ資料/SignalPreprocessing.m 的畫圖步驟；論文的峰值是人工讀圖，程式裡沒有）
  - 圖 3.6：3.5 m 錄製的平均功率最大值
  - 圖 3.2：Rx1_IQ_1m.mat（沒有背景相減）的幀數
輸入：$ORIG_MAT/正式實驗/Rx1_bg_IQ_*.mat、SF736_Rx1_bg_IQ_*.mat、IQ資料/Rx1_IQ_1m.mat、IQ資料/Rx1_bg_IQ_3_5m.mat
輸出：$OUT_DIR/s1/result.json、s1/iq_inventory.csv、s1/fig3_5_mean_profiles.png
"""
import csv

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from common import CORRIDOR, FORMAL, IQDIR, SF736, load_mat, out_dir, save_result

OUT = out_dir('s1')
DR = 0.0833  # 距離解析度（論文表 4.1；FindTarget.m:46 寫死）


def power(iq):
    """I 在奇數列、Q 在偶數列（MATLAB 1 起算）；功率 = I²+Q²（Feature_Label.m 先開根號再平方，結果相同）。"""
    iq = iq.astype(float)
    return iq[0::2] ** 2 + iq[1::2] ** 2


rows, res = [], {}
tot = {'corridor': 0, 'SF736': 0}
for env, names, pre in (('corridor', CORRIDOR, ''), ('SF736', SF736, 'SF736_')):
    for n in names:
        a = load_mat(FORMAL / f'{pre}Rx1_bg_IQ_{n}.mat', 'Rx1_bg_IQ')
        rows.append(dict(env=env, recording=n, rows=a.shape[0], frames=a.shape[1], dtype=str(a.dtype)))
        tot[env] += a.shape[1]
with open(OUT / 'iq_inventory.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
res['s1.n_recordings_corridor'] = sum(r['env'] == 'corridor' for r in rows)
res['s1.n_recordings_sf736'] = sum(r['env'] == 'SF736' for r in rows)
res['s1.iq_rows_all_112'] = all(r['rows'] == 112 for r in rows)
res['s1.frames_corridor_total'] = tot['corridor']
res['s1.frames_combined_total'] = tot['corridor'] + tot['SF736']

# 圖 3.5：六段單人錄製
fig, ax = plt.subplots(figsize=(7, 4))
for n, r in (('0_5m', 0.5), ('1m', 1.0), ('1_5m', 1.5), ('2m', 2.0), ('2_5m', 2.5), ('3m', 3.0)):
    m = power(load_mat(FORMAL / f'Rx1_bg_IQ_{n}.mat', 'Rx1_bg_IQ')).mean(1)
    k = int(round(r / DR))
    lo, hi = max(k - 3, 0), min(k + 3, 55)
    j = lo + int(np.argmax(m[lo:hi + 1]))
    res[f's1.fig3_5_peak_{n}'] = float(m[j])
    res[f's1.fig3_5_peak_bin_{n}'] = j
    ax.plot(np.arange(56) * DR, m, label=f'{r} m (peak {m[j]:.1f})')
ax.set(xlabel='Range (m)', ylabel='Mean power', yscale='log', title='S1: mean range profile after background subtraction (cf. thesis Fig 3.5)')
ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(OUT / 'fig3_5_mean_profiles.png', dpi=120)

# 圖 3.6：3.5 m
m35 = power(load_mat(IQDIR / 'Rx1_bg_IQ_3_5m.mat', 'Rx1_bg_IQ')).mean(1)
res['s1.fig3_6_3_5m_max_mean_power'] = float(m35.max())
res['s1.fig3_6_3_5m_argmax_bin'] = int(m35.argmax())
res['s1.fig3_6_3_5m_frames'] = int(load_mat(IQDIR / 'Rx1_bg_IQ_3_5m.mat', 'Rx1_bg_IQ').shape[1])

# 圖 3.2：未經預處理的 1 m 錄製
raw = load_mat(IQDIR / 'Rx1_IQ_1m.mat', 'Rx1_IQ')
res['s1.fig3_2_raw_1m_frames'] = int(raw.shape[1])
res['s1.fig3_2_raw_1m_max_mean_power'] = float(power(raw).mean(1).max())

for k, v in res.items():
    print(f'{k}: {v}')
save_result('s1', res)
