"""Per-variant mean actual PFA (rule a, target PFA 1%) on corridor test folds and on the meeting room (SF736),
computed from the counts.csv files written by ab_compare.py. Output: sf736_test_pfa.csv (same folder)."""
import csv, collections, pathlib
here = pathlib.Path(__file__).resolve().parent; root = here.parents[1]
out = []
for f in ['a100_phase1_2026-12-03/compare/counts.csv', 'a100_phase2_2026-12-05/compare_phase2/counts.csv']:
    S = collections.defaultdict(lambda: [0, 0, 0, 0])
    for r in csv.DictReader(open(root / f)):
        if r['rule'] != 'a_per_cell' or r['pfa'] != '0.01': continue
        s = S[(r['variant'], r['part'], r['seed'])]
        s[0] += int(r['tp']); s[1] += int(r['nt']); s[2] += int(r['fp']); s[3] += int(r['neg'])
    for v in sorted({k[0] for k in S}):
        for p in ('test', 'sf736'):
            ks = [k for k in S if k[0] == v and k[1] == p]
            out.append(dict(source=f, variant=v, part=p, n_seeds=len(ks),
                            PD_pct=round(sum(S[k][0] / S[k][1] for k in ks) / len(ks) * 100, 6),
                            PFA_pct=round(sum(S[k][2] / S[k][3] for k in ks) / len(ks) * 100, 6)))
w = csv.DictWriter(open(here / 'sf736_test_pfa.csv', 'w', newline=''), fieldnames=list(out[0]))
w.writeheader(); w.writerows(out); print(len(out), 'rows')
