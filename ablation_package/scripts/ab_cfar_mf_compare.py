"""第 2 階段補充：多幀 CFAR vs 多幀 LSTM（依錄製段切法，規則 a，PFA 1%）。

問題：B2_K8（LSTM 看 8 幀）比 M36 高 3.3 個百分點。這是 LSTM 學到「時間上的模式」，還是只是多幀把雜訊平均掉？
做法：CFAR 也先把前 K−1 幀的功率平均（ab_cfar_tune.py --K），參數和門檻一樣在驗證集上挑，再和 LSTM 同表比較。

輸入：
  --cfar  K=1,4,8 的 counts_per_recording.csv（ab_cfar_tune.py 寫的）所在的 OUT_AB，例如 $OUT_AB/cfar_mf
  --nn    第 2 階段 LSTM 的 counts.csv（ab_compare.py 寫的；包含 base、B2_K4、B2_K8）
重抽樣：15 段測試錄製抽出放回 2,000 次（和 ab_compare.py 同樣的亂數種子 0 與做法）。
  CFAR 的 PD = 重抽到的錄製段 tp 加總 ÷ nt 加總；LSTM = 每個種子各算一次再平均。
輸出：--out 資料夾裡的 table_cfar_mf.csv（每個方法一列）、table_cfar_mf_diff.csv（配對差和 95% CI）。
"""
import argparse
import csv
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--cfar', required=True)
ap.add_argument('--nn', required=True)
ap.add_argument('--Ks', default='1,4,8')
ap.add_argument('--rule', default='a_per_cell')
ap.add_argument('--mode', default='all', help='all 或 ref（CFAR 的多幀做法，見 ab_cfar_tune.py --mode）')
ap.add_argument('--n-boot', type=int, default=2000)
ap.add_argument('--out', required=True)
a = ap.parse_args()
Ks = [int(k) for k in a.Ks.split(',')]
OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
NN = {'base': 'M36（LSTM，1 幀）', 'B2_K4': 'LSTM 4 幀（B2_K4）', 'B2_K8': 'LSTM 8 幀（B2_K8）'}

# ---- 讀計數：key → {錄製段: (tp, nt, fp, neg)}（走廊測試）；會議室另外存每折
cf_test, cf_sf = {}, {}
for K in Ks:
    d = Path(a.cfar) / ('cfar_tune' if K == 1 else f'cfar_tune_K{K}' + ('_ref' if a.mode == 'ref' else '')) / 'counts_per_recording.csv'
    for r in csv.DictReader(open(d)):
        if r['setting'] != 'tuned' or r.get('rule', 'a_per_cell') != a.rule:
            continue
        key = (f"{r['kind']}-CFAR", K); v = tuple(int(r[c]) for c in ('tp', 'nt', 'fp', 'neg'))
        if r['part'] == 'test':
            cf_test.setdefault(key, {})[r['recording']] = v
        else:
            cf_sf.setdefault(key, {}).setdefault(int(r['fold']), []).append(v)
nn_test, nn_sf = {}, {}
for r in csv.DictReader(open(a.nn)):
    if r['variant'] not in NN or r['rule'] != a.rule or float(r['pfa']) != 0.01:
        continue
    v = tuple(int(r[c]) for c in ('tp', 'nt', 'fp', 'neg')); s = int(r['seed'])
    if r['part'] == 'test':
        nn_test.setdefault(r['variant'], {}).setdefault(s, {})[r['recording']] = v
    else:
        nn_sf.setdefault(r['variant'], {}).setdefault(s, {}).setdefault(int(r['fold']), []).append(v)
recs = sorted(next(iter(cf_test.values())))
assert all(sorted(d) == recs for d in cf_test.values()), 'CFAR 的測試錄製段不齊'
assert all(sorted(d) == recs for x in nn_test.values() for d in x.values()), 'LSTM 的測試錄製段不齊'
seeds = sorted(next(iter(nn_test.values())))


def pd_pfa(d, names):
    tp = sum(d[n][0] for n in names); nt = sum(d[n][1] for n in names)
    fp = sum(d[n][2] for n in names); ng = sum(d[n][3] for n in names)
    return tp / nt, fp / ng


def method_pd(m, names):
    """m = ('nn', 變體) 或 ('cf', (方法, K))；回傳走廊 PD（LSTM 是種子平均）。"""
    if m[0] == 'nn':
        return float(np.mean([pd_pfa(nn_test[m[1]][s], names)[0] for s in seeds]))
    return pd_pfa(cf_test[m[1]], names)[0]


def sf_pd(folds):
    return float(np.mean([sum(v[0] for v in lst) / sum(v[1] for v in lst) for lst in folds.values()]))


methods = [('nn', v) for v in NN] + [('cf', k) for k in sorted(cf_test, key=lambda k: (k[1], k[0]))]
name = lambda m: NN[m[1]] if m[0] == 'nn' else f'{m[1][0]} {m[1][1]} 幀'
rows = []
for m in methods:
    if m[0] == 'nn':
        pds = [pd_pfa(nn_test[m[1]][s], recs) for s in seeds]
        sf = [sf_pd(nn_sf[m[1]][s]) for s in seeds]
        rows.append(dict(method=name(m), frames=1 if m[1] == 'base' else int(m[1][-1]), corridor_PD_pct=round(100 * np.mean([p[0] for p in pds]), 2),
                         corridor_PD_sd=round(100 * np.std([p[0] for p in pds], ddof=1), 2), corridor_PFA_pct=round(100 * np.mean([p[1] for p in pds]), 3),
                         sf736_PD_pct=round(100 * np.mean(sf), 2)))
    else:
        p, f = pd_pfa(cf_test[m[1]], recs)
        rows.append(dict(method=name(m), frames=m[1][1], corridor_PD_pct=round(100 * p, 2), corridor_PD_sd='', corridor_PFA_pct=round(100 * f, 3),
                         sf736_PD_pct=round(100 * sf_pd(cf_sf[m[1]]), 2)))
    print(rows[-1], flush=True)

# ---- 配對差：(A, B) = A − B
pairs = []
for kind in ('CA-CFAR', 'GOCA-CFAR', 'OS-CFAR'):
    for K in Ks:
        if K != 1 and (kind, K) in cf_test:
            pairs.append((('cf', (kind, K)), ('cf', (kind, 1)), f'{kind}：{K} 幀 − 1 幀（多幀平均對 CFAR 的幫助）'))
for v, K in (('B2_K4', 4), ('B2_K8', 8)):
    pairs.append((('nn', v), ('nn', 'base'), f'LSTM：{K} 幀 − 1 幀（B2 的結果，重抽樣同上）'))
    for kind in ('CA-CFAR', 'GOCA-CFAR', 'OS-CFAR'):
        if (kind, K) in cf_test:
            pairs.append((('nn', v), ('cf', (kind, K)), f'LSTM {K} 幀 − {kind} {K} 幀（同樣看 {K} 幀）'))
for kind in ('CA-CFAR',):
    pairs.append((('nn', 'base'), ('cf', (kind, 1)), f'M36 − {kind} 1 幀（第 1 階段的比較）'))

rng = np.random.default_rng(0)
boots = [list(rng.choice(recs, len(recs), replace=True)) for _ in range(a.n_boot)]
drows = []
for A_, B_, label in pairs:
    d = method_pd(A_, recs) - method_pd(B_, recs)
    bd = [method_pd(A_, k) - method_pd(B_, k) for k in boots]
    lo, hi = np.percentile(bd, [2.5, 97.5])
    drows.append(dict(comparison=label, A=name(A_), B=name(B_), diff_pp=round(100 * d, 2), CI95_lo=round(100 * lo, 2), CI95_hi=round(100 * hi, 2)))
    print(drows[-1], flush=True)

for fn, rr in (('table_cfar_mf.csv', rows), ('table_cfar_mf_diff.csv', drows)):
    with open(OUT / fn, 'w', newline='') as fh:
        w = csv.DictWriter(fh, list(rr[0])); w.writeheader(); w.writerows(rr)
    print('寫入', OUT / fn)
