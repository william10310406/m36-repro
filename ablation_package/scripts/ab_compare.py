"""消融彙整：每個變體 vs 基準（M36），配對比較與以錄製段重抽樣的 95% 信賴區間。

門檻規則和 rt_eval.py 相同：每一折在驗證集上找實際 PFA = x 的門檻（規則 a 用完整門檻網格；規則 c 用 rt_eval 的
subsample_thresholds 抽樣網格），原封不動套到測試集（走廊）與 SF736。這裡另外記下「每段測試錄製」的計數，才能做重抽樣。
檢查：有 11/29 rt_eval 的 summary.json（$RC/out_retrain/results/summary.json，只有 A100 上有）時，印出基準走廊 PD 和它的比對。

輸出（$OUT_AB/compare/）：
  counts.csv        每個 變體×規則×PFA×折×種子×錄製段 的 (配對目標數, 目標數, 誤報數, 非目標格數)
  table_ablation.csv 每個變體：走廊 PD／實際 PFA（5 種子平均 ± 標準差）、與基準的配對差、5 種子中變好的個數、
                     重抽樣 95% 信賴區間、SF736 PD、參數量
  params.json       每個變體的參數量
用法：python ab_compare.py --variants B4_cellhead,B1a_tddense [--rules a_per_cell,c_merge_tol2] [--pfa 0.01] [--seeds 1-5] [--workers 12]
      python ab_compare.py --variants ... --from-counts 某處/counts.csv   只做彙總（不用模型；例如在 Colab 用 A100 的 counts.csv 重建結果表）
基準的模型放在 $OUT_AB/base/runs/B/（A100 上是 11/29 的 25 個模型以連結放入，見 ab_link_base.sh；實驗室包是自己訓練的）
種子只跑 1 個時，標準差、信賴區間照算不了的就寫 nan；信賴區間只反映錄製段的變異，不含種子的變異。
"""
import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ab_common as A
C = A.C

ap = argparse.ArgumentParser()
ap.add_argument('--variants', required=True)
ap.add_argument('--rules', default='a_per_cell,c_merge_tol2')
ap.add_argument('--pfa', default='0.01')
ap.add_argument('--workers', type=int, default=12)
ap.add_argument('--n-boot', type=int, default=2000)
ap.add_argument('--seeds', default='1-5')
ap.add_argument('--from-counts', default=None, help='已有的 counts.csv：跳過計數、只做彙總')
ap.add_argument('--out', default=None, help='輸出資料夾（預設 $OUT_AB/compare）')
a = ap.parse_args()
SEEDS = C.parse_list(a.seeds)
RULES = a.rules.split(',')
PFAS = [float(x) for x in a.pfa.split(',')]
VARS = ['base'] + [v for v in a.variants.split(',') if v != 'base']
OUT = Path(a.out) if a.out else A.OUT_AB / 'compare'; OUT.mkdir(parents=True, exist_ok=True)


def subsample_thresholds(thr, curve_a, lo=1e-5, hi=0.2, n=160):   # rt_eval.py 原樣
    if len(thr) <= 300:
        return thr
    ok = (curve_a[:, 2] >= lo) & (curve_a[:, 2] <= hi)
    t = thr[ok]
    if len(t) > n:
        t = t[np.unique(np.linspace(0, len(t) - 1, n).round().astype(int))]
    return t


def one(job):
    v, f, s = job
    run = A.OUT_AB / v / 'runs' / 'B' / f'f{f}_s{s}_w1'
    D = {}
    for part in ('val', 'test', 'sf736'):
        y = np.load(run / f'y_{part}.npy'); src = np.load(run / f'src_{part}.npy')
        D[part] = dict(p=np.load(run / f'pred_{part}.npy'), src=src, tg=C.build_targets(y, C.nominal_bins(src)))
    cnt, nt, neg = C.evaluate_counts(D['val']['p'], D['val']['tg'], C.NN_THR, None, '>=', rules=('a_per_cell',))
    curves = {'a_per_cell': C.curve_from_counts(cnt['a_per_cell'], nt, neg)}
    rest = [r for r in RULES if r != 'a_per_cell']
    if rest:
        t2 = subsample_thresholds(C.NN_THR, curves['a_per_cell'])
        cnt2, _, _ = C.evaluate_counts(D['val']['p'], D['val']['tg'], t2, None, '>=', rules=tuple(rest))
        for r in rest:
            curves[r] = C.curve_from_counts(cnt2[r], nt, neg)
    rows = []
    for r in RULES:
        for x in PFAS:
            thr = C.threshold_at_pfa(curves[r], x)
            if thr is None:
                continue
            for part in ('test', 'sf736'):
                d = D[part]
                for n in dict.fromkeys(d['src']):
                    k = d['src'] == n
                    tg = [t for t, kk in zip(d['tg'], k) if kk]
                    c, ntn, negn = C.evaluate_counts(d['p'][k], tg, [thr], None, '>=', rules=(r,))
                    rows.append(dict(variant=v, rule=r, pfa=x, fold=f, seed=s, part=part, recording=n, thr=thr,
                                     tp=int(c[r][0, 1]), nt=int(ntn), fp=int(c[r][0, 2]), neg=int(negn)))
    params = json.load(open(run / 'manifest.json')).get('params')
    return rows, (v, params)


keys = ['variant', 'rule', 'pfa', 'fold', 'seed', 'part', 'recording', 'thr', 'tp', 'nt', 'fp', 'neg']
if a.from_counts:
    src = Path(a.from_counts)
    rows = []
    with open(src) as fh:
        for r in csv.DictReader(fh):
            if r['variant'] in VARS and r['rule'] in RULES and float(r['pfa']) in PFAS and int(r['seed']) in SEEDS:
                rows.append(dict(r, pfa=float(r['pfa']), fold=int(r['fold']), seed=int(r['seed']), thr=float(r['thr']),
                                 tp=int(r['tp']), nt=int(r['nt']), fp=int(r['fp']), neg=int(r['neg'])))
    params = json.load(open(src.parent / 'params.json'))
    for v in VARS:
        for f in range(C.N_FOLDS):
            for s in SEEDS:
                assert any(r['variant'] == v and r['fold'] == f and r['seed'] == s for r in rows), f'{src} 裡缺 {v} f{f} s{s}'
    print(f'從 {src} 讀入 {len(rows)} 列計數（不重算）', flush=True)
else:
    jobs = [(v, f, s) for v in VARS for f in range(C.N_FOLDS) for s in SEEDS]
    miss = [f'{v} f{f} s{s}' for v, f, s in jobs if not (A.OUT_AB / v / 'runs' / 'B' / f'f{f}_s{s}_w1' / 'DONE').exists()]
    assert not miss, f'缺 {len(miss)} 個模型（先跑完訓練）：{miss[:10]}'
    rows, params = [], {}
    with ProcessPoolExecutor(a.workers) as ex:
        for r, (v, p) in ex.map(one, jobs):
            rows += r; params[v] = p
    with open(OUT / 'counts.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(rows)
    json.dump(params, open(OUT / 'params.json', 'w'), indent=1)

# ---- 彙總 ----
idx = {}
for r in rows:
    idx.setdefault((r['variant'], r['rule'], r['pfa'], r['part']), []).append(r)
recs_test = sorted({r['recording'] for r in rows if r['part'] == 'test'})


def corridor_per_seed(v, r, x, keep=None):
    """每個種子：5 折的測試錄製計數加總 → (PD, PFA)。keep = 重抽樣後的錄製段清單（可重複）。"""
    out = {}
    lst = idx[(v, r, x, 'test')]
    by = {}
    for it in lst:
        by.setdefault((it['seed'], it['recording']), it)
    for s in SEEDS:
        names = recs_test if keep is None else keep
        tp = sum(by[(s, n)]['tp'] for n in names); nt = sum(by[(s, n)]['nt'] for n in names)
        fp = sum(by[(s, n)]['fp'] for n in names); ng = sum(by[(s, n)]['neg'] for n in names)
        out[s] = (tp / nt if nt else np.nan, fp / ng)
    return out


def sf736_per_seed(v, r, x):
    """每個種子：每一折都測全部 8 段 → 先算每折 PD（8 段加總），再對 5 折平均（和 rt_eval 相同）。"""
    out = {}
    lst = idx[(v, r, x, 'sf736')]
    for s in SEEDS:
        pds, pfs = [], []
        for f in range(C.N_FOLDS):
            it = [i for i in lst if i['seed'] == s and i['fold'] == f]
            pds.append(sum(i['tp'] for i in it) / sum(i['nt'] for i in it)); pfs.append(sum(i['fp'] for i in it) / sum(i['neg'] for i in it))
        out[s] = (float(np.mean(pds)), float(np.mean(pfs)))
    return out


REF = C.RC / 'out_retrain' / 'results' / 'summary.json'
ref = json.load(open(REF)) if REF.exists() and SEEDS == [1, 2, 3, 4, 5] else None


def sd(x):
    return round(100 * float(np.std(x, ddof=1)), 2) if len(x) > 1 else float('nan')


rng = np.random.default_rng(0)
boots = [list(rng.choice(recs_test, len(recs_test), replace=True)) for _ in range(a.n_boot)]
table = []
for r in RULES:
    for x in PFAS:
        base = corridor_per_seed('base', r, x)
        mypd = float(np.mean([base[s][0] for s in base]))
        if ref:
            refpd = ref['corridor'].get(f'LSTM-keras|{r}|{x}', {}).get('PD_mean')
            print(f'[檢查] 基準 {r} PFA {x}：本程式 PD {100 * mypd:.4f}%，11/29 rt_eval {100 * refpd:.4f}%' if refpd else f'[檢查] 11/29 沒有 {r}|{x}')
        base_boot = [corridor_per_seed('base', r, x, keep=k) for k in boots]
        for v in VARS:
            cs = corridor_per_seed(v, r, x); ss = sf736_per_seed(v, r, x)
            pd_ = np.array([cs[s][0] for s in SEEDS]); pf_ = np.array([cs[s][1] for s in SEEDS])
            bpd = np.array([base[s][0] for s in SEEDS])
            diff = pd_ - bpd
            if v != 'base':
                bd = []
                for k, bb in zip(boots, base_boot):
                    vv = corridor_per_seed(v, r, x, keep=k)
                    bd.append(np.mean([vv[s][0] - bb[s][0] for s in SEEDS]))
                lo, hi = np.percentile(bd, [2.5, 97.5])
            else:
                lo = hi = np.nan
            sp = np.array([ss[s][0] for s in SEEDS])
            table.append(dict(variant=v, rule=r, pfa=x, params=params[v],
                              PD_pct=round(100 * pd_.mean(), 2), PD_sd=sd(pd_),
                              PFA_pct=round(100 * pf_.mean(), 3),
                              diff_pp=round(100 * diff.mean(), 2), diff_sd=sd(diff),
                              seeds_better=f'{int((diff > 0).sum())}/{len(SEEDS)}',
                              diff_CI95_lo=round(100 * lo, 2), diff_CI95_hi=round(100 * hi, 2),
                              SF736_PD_pct=round(100 * sp.mean(), 2), SF736_PD_sd=sd(sp)))
keys = list(table[0])
with open(OUT / 'table_ablation.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(table)
for t in table:
    print(','.join(str(t[k]) for k in keys))
