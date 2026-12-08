"""Post hoc equivalence sensitivity (2026-12-08, fourth round; decided after results were seen).
For B1a, B1b, B1c (recurrent layers replaced) vs M36: corridor PD at the validation threshold for PFA 1%, per seed pooled over the
15 test recordings, paired difference averaged over seeds. Percentile bootstrap over the 15 recordings, 10,000 resamples, rng(0).
The 90% CI [5th, 95th percentile] corresponds to two one-sided tests at alpha = 0.05; no single margin is claimed. Reported:
the smallest symmetric margin the 90% CI fits inside (max |bound|), and whether it fits inside +/-1, +/-2, +/-3 pp.
Usage: python equivalence_from_counts.py <phase1 counts.csv> <out.csv>"""
import csv, sys
import numpy as np
rows = [r for r in csv.DictReader(open(sys.argv[1])) if r['part'] == 'test' and float(r['pfa']) == 0.01]
recs = sorted({r['recording'] for r in rows}); assert len(recs) == 15
T = {(r['variant'], r['rule'], int(r['seed']), r['recording']): (int(r['tp']), int(r['nt'])) for r in rows}
rng = np.random.default_rng(0); B = 10000
W = np.zeros((B, 15))
for b in range(B):
    W[b] = np.bincount(rng.choice(15, 15, replace=True), minlength=15)
out = []
for rule in ('a_per_cell', 'c_merge_tol2'):
    def mats(v):
        return [np.array([T[(v, rule, s, n)] for n in recs], float) for s in range(1, 6)]
    base = mats('base')
    for v in ('B1a_tddense', 'B1b_rnn', 'B1c_gru'):
        m = mats(v)
        d = np.mean([m[i][:, 0].sum() / m[i][:, 1].sum() - base[i][:, 0].sum() / base[i][:, 1].sum() for i in range(5)])
        db = np.mean([(W @ m[i][:, 0]) / (W @ m[i][:, 1]) - (W @ base[i][:, 0]) / (W @ base[i][:, 1]) for i in range(5)], 0)
        lo90, hi90 = np.percentile(db, [5, 95]); lo95, hi95 = np.percentile(db, [2.5, 97.5])
        mm = max(abs(lo90), abs(hi90))
        out.append(dict(rule=rule, variant=v, diff_pp=round(100 * d, 2), CI90_lo=round(100 * lo90, 2), CI90_hi=round(100 * hi90, 2),
                        CI95_lo=round(100 * lo95, 2), CI95_hi=round(100 * hi95, 2), smallest_margin_pp=round(100 * mm, 2),
                        within_1pp=bool(mm < 0.01), within_2pp=bool(mm < 0.02), within_3pp=bool(mm < 0.03), n_boot=B))
with open(sys.argv[2], 'w', newline='') as fh:
    w = csv.DictWriter(fh, list(out[0])); w.writeheader(); w.writerows(out)
for r in out: print(r)
