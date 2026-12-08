"""切分對照（2026-12-08 第四輪，看過結果後加做，論文 VII-C 揭露為事後分析）：看過／沒看過測試錄製段，其他條件相同。

兩個條件都是 M36、5 折 × 5 種子、同一組驗證錄製段、同樣的早停（驗證集 PD @ 實際 PFA 1%）、同樣的門檻規則、同樣的訓練幀數：
  U（沒看過）= base：原本以錄製段切分的 25 個模型（訓練 = 9 段訓練錄製的全部幀）。重用，不重新訓練。
  S（看過）  = S0_seen：訓練 = 9 段訓練錄製隨機拿掉 n 幀 + 3 段測試錄製的前 80% 幀（共 n 幀）。見 ab_train.py。
共同的測試幀：每段測試錄製的後 20% 幀（學長的切點 k = int(幀數 × 0.8)）。兩個條件唯一的差別是「測試錄製段的前段有沒有出現在訓練裡」。
門檻：每一折在驗證集上找實際 PFA = 1% 的門檻（規則 a 完整網格；規則 c 用 ab_compare 的抽樣網格），套到測試幀。
走廊 PD：同一種子 5 折的 15 段測試錄製（後 20% 幀）計數加總。差 = S − U，每個種子配對後平均；
95% 信賴區間：依 15 段錄製重抽樣 2000 次（rng(0)），百分位法。另附會議室（8 段，兩個條件都沒看過）的 PD。
檢查：U 在「完整測試錄製」上的走廊 PD 必須等於主表（規則 a 54.34%）。

用法：python ab_seen_eval.py [--workers 8]
輸出 $OUT_AB/seen_control/：counts.csv、summary.csv、check.txt
"""
import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ab_common as A
C = A.C

ap = argparse.ArgumentParser()
ap.add_argument('--workers', type=int, default=8)
ap.add_argument('--n-boot', type=int, default=2000)
a = ap.parse_args()
OUT = A.OUT_AB / 'seen_control'; OUT.mkdir(parents=True, exist_ok=True)
RULES = ['a_per_cell', 'c_merge_tol2']
VARS = ['base', 'S0_seen']
PFA = 0.01


def subsample_thresholds(thr, curve_a, lo=1e-5, hi=0.2, n=160):   # ab_compare.py / rt_eval.py 原樣
    if len(thr) <= 300:
        return thr
    ok = (curve_a[:, 2] >= lo) & (curve_a[:, 2] <= hi)
    t = thr[ok]
    if len(t) > n:
        t = t[np.unique(np.linspace(0, len(t) - 1, n).round().astype(int))]
    return t


def tail_mask(src):
    m = np.zeros(len(src), bool)
    for n in dict.fromkeys(src):
        k = np.flatnonzero(src == n); m[k[int(len(k) * 0.8):]] = True
    return m


def one(job):
    v, f, s = job
    run = A.OUT_AB / v / 'runs' / 'B' / f'f{f}_s{s}_w1'
    D = {}
    for part in ('val', 'test', 'sf736'):
        y = np.load(run / f'y_{part}.npy'); src = np.load(run / f'src_{part}.npy')
        D[part] = dict(p=np.load(run / f'pred_{part}.npy'), src=src, tg=C.build_targets(y, C.nominal_bins(src)))
    cnt, nt, neg = C.evaluate_counts(D['val']['p'], D['val']['tg'], C.NN_THR, None, '>=', rules=('a_per_cell',))
    curves = {'a_per_cell': C.curve_from_counts(cnt['a_per_cell'], nt, neg)}
    t2 = subsample_thresholds(C.NN_THR, curves['a_per_cell'])
    cnt2, _, _ = C.evaluate_counts(D['val']['p'], D['val']['tg'], t2, None, '>=', rules=('c_merge_tol2',))
    curves['c_merge_tol2'] = C.curve_from_counts(cnt2['c_merge_tol2'], nt, neg)
    tail = tail_mask(D['test']['src'])
    rows = []
    for r in RULES:
        thr = C.threshold_at_pfa(curves[r], PFA)
        for part, sel in (('test_tail', tail), ('test_full', np.ones(len(tail), bool)), ('sf736', None)):
            d = D['sf736' if part == 'sf736' else 'test']
            for n in dict.fromkeys(d['src']):
                k = d['src'] == n
                if sel is not None:
                    k = k & sel
                tg = [t for t, kk in zip(d['tg'], k) if kk]
                c, ntn, negn = C.evaluate_counts(d['p'][k], tg, [thr], None, '>=', rules=(r,))
                rows.append(dict(variant=v, rule=r, fold=f, seed=s, part=part, recording=n, thr=thr,
                                 tp=int(c[r][0, 1]), nt=int(ntn), fp=int(c[r][0, 2]), neg=int(negn)))
    return rows


if __name__ == '__main__':
    jobs = [(v, f, s) for v in VARS for f in range(C.N_FOLDS) for s in range(1, 6)]
    for v, f, s in jobs:
        assert (A.OUT_AB / v / 'runs' / 'B' / f'f{f}_s{s}_w1' / 'DONE').exists(), f'缺模型 {v} f{f} s{s}'
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(one, jobs):
            rows += r
    with open(OUT / 'counts.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)
    idx = {}
    for r in rows:
        idx[(r['variant'], r['rule'], r['part'], r['seed'], r['recording'], r['fold'])] = r
    recs = sorted({r['recording'] for r in rows if r['part'] == 'test_tail'})
    assert len(recs) == 15

    def corridor(v, rule, part, s, keep=None):
        tp = nt = fp = ng = 0
        for n in (recs if keep is None else keep):
            it = [x for (vv, rr, pp, ss, nn, ff), x in idx.items() if (vv, rr, pp, ss, nn) == (v, rule, part, s, n)][0]
            tp += it['tp']; nt += it['nt']; fp += it['fp']; ng += it['neg']
        return tp / nt, fp / ng

    # 為了速度，先把每個 (變體, 規則, 部分, 種子, 錄製段) 的計數做成陣列
    M = {}
    for v in VARS:
        for rule in RULES:
            for part in ('test_tail', 'test_full'):
                for s in range(1, 6):
                    arr = np.array([[idx[k]['tp'], idx[k]['nt'], idx[k]['fp'], idx[k]['neg']]
                                    for n in recs for k in [next(kk for kk in idx if kk[:5] == (v, rule, part, s, n))]], float)
                    M[(v, rule, part, s)] = arr                    # (15, 4)
    rng = np.random.default_rng(0)
    W = np.zeros((a.n_boot, 15))
    for b in range(a.n_boot):
        W[b] = np.bincount(rng.choice(15, 15, replace=True), minlength=15)
    out, chk = [], []
    for rule in RULES:
        for part in ('test_tail', 'test_full'):
            pd_ = {v: np.array([M[(v, rule, part, s)][:, 0].sum() / M[(v, rule, part, s)][:, 1].sum() for s in range(1, 6)]) for v in VARS}
            pf_ = {v: np.array([M[(v, rule, part, s)][:, 2].sum() / M[(v, rule, part, s)][:, 3].sum() for s in range(1, 6)]) for v in VARS}
            bt = {v: np.mean([(W @ M[(v, rule, part, s)][:, 0]) / (W @ M[(v, rule, part, s)][:, 1]) for s in range(1, 6)], 0) for v in VARS}
            d = pd_['S0_seen'] - pd_['base']; db = bt['S0_seen'] - bt['base']
            lo, hi = np.percentile(db, [2.5, 97.5]); pb = 2 * min((db <= 0).mean(), (db >= 0).mean())
            sf = {}
            for v in VARS:
                per_seed = []
                for s in range(1, 6):
                    per_fold = []
                    for f in range(C.N_FOLDS):
                        it = [x for (vv, rr, pp, ss, nn, ff), x in idx.items() if (vv, rr, pp, ss, ff) == (v, rule, 'sf736', s, f)]
                        per_fold.append(sum(i['tp'] for i in it) / sum(i['nt'] for i in it))
                    per_seed.append(np.mean(per_fold))
                sf[v] = np.array(per_seed)
            out.append(dict(rule=rule, test_frames=part,
                            U_PD_pct=round(100 * pd_['base'].mean(), 2), U_PD_sd=round(100 * pd_['base'].std(ddof=1), 2),
                            U_PFA_pct=round(100 * pf_['base'].mean(), 3),
                            S_PD_pct=round(100 * pd_['S0_seen'].mean(), 2), S_PD_sd=round(100 * pd_['S0_seen'].std(ddof=1), 2),
                            S_PFA_pct=round(100 * pf_['S0_seen'].mean(), 3),
                            diff_pp=round(100 * d.mean(), 2), seeds_better=f'{int((d > 0).sum())}/5',
                            diff_CI95_lo=round(100 * lo, 2), diff_CI95_hi=round(100 * hi, 2), p_boot=round(min(1.0, pb), 4),
                            U_SF736_PD_pct=round(100 * sf['base'].mean(), 2), S_SF736_PD_pct=round(100 * sf['S0_seen'].mean(), 2)))
            if part == 'test_full' and rule == 'a_per_cell':
                chk.append(f'U（base）完整測試錄製、規則 a 的走廊 PD = {100 * pd_["base"].mean():.2f}%（主表 54.34%）')
    with open(OUT / 'summary.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, list(out[0])); w.writeheader(); w.writerows(out)
    open(OUT / 'check.txt', 'w').write('\n'.join(chk) + '\n')
    print('\n'.join(chk))
    for r in out:
        print(r, flush=True)
