"""Post hoc analyses computed only from existing per-recording count files (no new training or inference).
Usage: python posthoc_from_counts.py <ablation folder> <out folder>
1) Bootstrap p-values for every variant-vs-M36 paired difference (same resamples as ab_compare.py: rng(0), 2000
   resamples of the 15 corridor test recordings) and Benjamini-Hochberg adjustment within each rule (19 variants).
   The script first re-derives the 95% CIs and checks that they equal table_ablation.csv.
2) Meeting room (SF736): test PFA of the tuned/fixed CFAR detectors, and paired differences NN - tuned CA-CFAR with a
   bootstrap over the 8 meeting-room recordings (rng(0), 2000 resamples).
3) Corridor test PD / PFA by number of people in the recording and, for single-person recordings, by distance."""
import csv, re, sys, json
from pathlib import Path
import numpy as np
U, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
NB = 2000
def rd(p): return list(csv.DictReader(open(p, encoding='utf-8-sig')))
nn = rd(U / 'a100_phase1_2026-12-03/compare/counts.csv') + [r for r in rd(U / 'a100_phase2_2026-12-05/compare_phase2/counts.csv') if r['variant'] != 'base']
cf = [r for r in rd(U / 'a100_cfar_mf_2026-12-05/cfar_tune/counts_per_recording.csv') if r['K'] == '1' and r['mode'] == 'all']
tab = {(r['variant'], r['rule']): r for r in rd(U / 'a100_phase1_2026-12-03/compare/table_ablation.csv') + rd(U / 'a100_phase2_2026-12-05/compare_phase2/table_ablation.csv')}
for r in nn + cf:
    for k in ('tp', 'nt', 'fp', 'neg', 'fold'): r[k] = int(r[k])
for r in nn: r['seed'] = int(r['seed'])
RULES = ['a_per_cell', 'c_merge_tol2']
VARS = list(dict.fromkeys(r['variant'] for r in nn))
I = {}
for r in nn: I[(r['variant'], r['rule'], r['part'], r['seed'], r['fold'], r['recording'])] = r
recs_test = sorted({r['recording'] for r in nn if r['part'] == 'test'})
recs_sf = sorted({r['recording'] for r in nn if r['part'] == 'sf736'})
fold_of = {r['recording']: r['fold'] for r in nn if r['part'] == 'test'}
def corr(v, rule, s, names):
    rows = [I[(v, rule, 'test', s, fold_of[n], n)] for n in names]
    return sum(r['tp'] for r in rows) / sum(r['nt'] for r in rows), sum(r['fp'] for r in rows) / sum(r['neg'] for r in rows)
rng = np.random.default_rng(0)
boots = [list(rng.choice(recs_test, len(recs_test), replace=True)) for _ in range(NB)]
# ---- 1) p-values + BH
res = []
for rule in RULES:
    base = {s: corr('base', rule, s, recs_test)[0] for s in range(1, 6)}
    bb = [{s: corr('base', rule, s, k)[0] for s in range(1, 6)} for k in boots]
    for v in VARS:
        if v == 'base': continue
        d = np.mean([corr(v, rule, s, recs_test)[0] - base[s] for s in range(1, 6)])
        bd = np.array([np.mean([corr(v, rule, s, k)[0] - b[s] for s in range(1, 6)]) for k, b in zip(boots, bb)])
        lo, hi = np.percentile(bd, [2.5, 97.5])
        t = tab[(v, rule)]
        assert abs(round(100 * lo, 2) - float(t['diff_CI95_lo'])) < 0.006 and abs(round(100 * hi, 2) - float(t['diff_CI95_hi'])) < 0.006, (v, rule, lo, hi, t)
        p = min(1.0, 2 * min((bd <= 0).mean(), (bd >= 0).mean()))
        res.append(dict(rule=rule, variant=v, diff_pp=round(100 * d, 2), CI_lo=round(100 * lo, 2), CI_hi=round(100 * hi, 2), p_boot=p))
for rule in RULES:
    sub = sorted([r for r in res if r['rule'] == rule], key=lambda r: r['p_boot']); m = len(sub)
    adj = np.minimum.accumulate([min(1, r['p_boot'] * m / (i + 1)) for i, r in enumerate(sub)][::-1])[::-1]
    for r, a in zip(sub, adj): r['p_BH'] = float(a); r['sig_BH_0.05'] = bool(a < 0.05); r['m'] = m
with open(OUT / 'fdr_bh.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, list(res[0])); w.writeheader(); w.writerows(res)
# ---- 2) meeting room
CF = {}
for r in cf: CF[(r['kind'], r['setting'], r['rule'], r['part'], r['fold'], r['recording'])] = r
def sf_nn(v, rule, s, names):
    pd, pf = [], []
    for f in range(5):
        rows = [I[(v, rule, 'sf736', s, f, n)] for n in names]; nt = sum(r['nt'] for r in rows)
        pd.append(sum(r['tp'] for r in rows) / nt if nt else np.nan); pf.append(sum(r['fp'] for r in rows) / sum(r['neg'] for r in rows))
    return np.mean(pd), np.mean(pf)
def sf_cf(kind, setting, rule, names, part='sf736', folds=range(5)):
    pd, pf = [], []
    for f in folds:
        rows = [CF[(kind, setting, rule, part, f, n)] for n in names]; nt = sum(r['nt'] for r in rows)
        pd.append(sum(r['tp'] for r in rows) / nt if nt else np.nan); pf.append(sum(r['fp'] for r in rows) / sum(r['neg'] for r in rows))
    return np.mean(pd), np.mean(pf)
rng2 = np.random.default_rng(0)
bsf = [list(rng2.choice(recs_sf, len(recs_sf), replace=True)) for _ in range(NB)]
mr = []
for rule in RULES:
    for kind in ('CA', 'GOCA', 'OS'):
        for setting in ('tuned', 'default_18_6'):
            pd, pf = sf_cf(kind, setting, rule, recs_sf)
            mr.append(dict(rule=rule, method=f'{kind}-CFAR {setting}', PD_pct=round(100 * pd, 2), PFA_pct=round(100 * pf, 3)))
    ca = sf_cf('CA', 'tuned', rule, recs_sf)[0]
    cab = [sf_cf('CA', 'tuned', rule, k)[0] for k in bsf]
    for v in ('base', 'B4_cellhead', 'B4b_cellhead174'):
        vals = [sf_nn(v, rule, s, recs_sf) for s in range(1, 6)]
        d = np.mean([x[0] for x in vals]) - ca
        bd = np.array([np.mean([sf_nn(v, rule, s, k)[0] for s in range(1, 6)]) - c for k, c in zip(bsf, cab)])
        bd = bd[~np.isnan(bd)]
        lo, hi = np.percentile(bd, [2.5, 97.5])
        mr.append(dict(rule=rule, method=v, PD_pct=round(100 * np.mean([x[0] for x in vals]), 2), PFA_pct=round(100 * np.mean([x[1] for x in vals]), 3),
                       diff_vs_CA_tuned_pp=round(100 * d, 2), CI_lo=round(100 * lo, 2), CI_hi=round(100 * hi, 2), n_boot_valid=len(bd)))
with open(OUT / 'meeting_room_vs_cfar.csv', 'w', newline='') as fh:
    keys = ['rule', 'method', 'PD_pct', 'PFA_pct', 'diff_vs_CA_tuned_pp', 'CI_lo', 'CI_hi', 'n_boot_valid']
    w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(mr)
# ---- 3) breakdown
def npers(n): return 0 if 'no_one' in n else len(re.findall(r'\d+(?:_\d+)?m', n))
def dist(n): return float(re.findall(r'(\d+(?:_\d+)?)m', n)[0].replace('_', '.'))
groups = {}
for n in recs_test:
    k = npers(n); groups.setdefault(f'{k} person(s)', []).append(n)
    if k == 1: groups.setdefault(f'1 person at {dist(n):g} m', []).append(n)
br = []
for rule in RULES:
    for g, names in groups.items():
        row = dict(rule=rule, group=g, recordings=' '.join(names))
        for v in ('base', 'B4b_cellhead174', 'B2_K8'):
            tp = sum(I[(v, rule, 'test', s, fold_of[n], n)]['tp'] for s in range(1, 6) for n in names)
            nt = sum(I[(v, rule, 'test', s, fold_of[n], n)]['nt'] for s in range(1, 6) for n in names)
            fp = sum(I[(v, rule, 'test', s, fold_of[n], n)]['fp'] for s in range(1, 6) for n in names)
            ng = sum(I[(v, rule, 'test', s, fold_of[n], n)]['neg'] for s in range(1, 6) for n in names)
            row[f'{v}_PD'] = round(100 * tp / nt, 2) if nt else ''; row[f'{v}_PFA'] = round(100 * fp / ng, 3)
        for kind, st in (('CA', 'tuned'), ('CA', 'default_18_6'), ('OS', 'tuned')):
            rows = [CF[(kind, st, rule, 'test', fold_of[n], n)] for n in names]
            nt = sum(r['nt'] for r in rows)
            row[f'{kind}_{st}_PD'] = round(100 * sum(r['tp'] for r in rows) / nt, 2) if nt else ''
            row[f'{kind}_{st}_PFA'] = round(100 * sum(r['fp'] for r in rows) / sum(r['neg'] for r in rows), 3)
        br.append(row)
with open(OUT / 'breakdown_by_people.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, list(br[0])); w.writeheader(); w.writerows(br)
# sanity: pooled CA tuned corridor PD equals table (56.89)
rows = [CF[('CA', 'tuned', 'a_per_cell', 'test', fold_of[n], n)] for n in recs_test]
print('check CA tuned corridor PD', round(100 * sum(r['tp'] for r in rows) / sum(r['nt'] for r in rows), 2))
print('done')
# ---- 4) the 0.5-m recording for every network variant (pooled over seeds; the recording is in one test fold)
z = []
for v in VARS:
    for rule in RULES:
        rows = [I[(v, rule, 'test', s, fold_of['0_5m'], '0_5m')] for s in range(1, 6)]
        z.append(dict(variant=v, rule=rule, tp=sum(r['tp'] for r in rows), nt=sum(r['nt'] for r in rows), PD_pct=round(100 * sum(r['tp'] for r in rows) / sum(r['nt'] for r in rows), 2)))
with open(OUT / 'recording_0_5m_by_variant.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, list(z[0])); w.writeheader(); w.writerows(z)
print('0.5 m:', [(r['variant'], r['rule'], r['PD_pct']) for r in z if r['PD_pct'] > 0])
