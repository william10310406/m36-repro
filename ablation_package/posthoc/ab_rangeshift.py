"""事後分析（第二次外部審閱後加做，2026-12-08）：距離平移測試。不重新訓練，只用已存的 model.h5 重新預測。

問題：0.5 m 那段錄製，所有「跨距離格混合資訊」的網路 PD 都是 0，而逐格 MLP（B1d）和 CFAR 幾乎全中。
假設：這些網路學到的是「目標通常出現在哪些距離格」，而不是「目標長什麼樣子」。
做法：把每段走廊測試錄製的功率剖面（每幀 56 格）整段沿距離方向平移 s 格（np.roll；1 格 = 0.0833 m），
      重新算特徵、用同一個模型預測，目標格也跟著平移 s 格；門檻沿用主表那個模型在「未平移的驗證集」上
      PFA = 1% 時的門檻（從 counts.csv 讀，不重新挑）。
      平移後從另一端繞回來的 |s| 格不計分（從評估中拿掉那幾欄，也拿掉落在那裡的目標）；
      只在剩下的連續距離格上算規則 a 與規則 c。注意：繞回來的內容仍可能出現在鄰近格的參考窗裡。
s = 0 時必須和 counts.csv 的 (tp, fp) 完全相同（檢查重新預測和已存的 pred_test.npy 一致）。
CFAR（CA，每折在驗證集上調的設定與門檻，規則 a）也做同樣的平移，當作「沒有學習、只看局部」的對照。

用法：python ab_rangeshift.py --counts <phase1 counts.csv>,<phase2 counts.csv> --cfar-folds <table_cfar_tuned_per_fold.csv>
                              [--variants base,B1a_tddense,B1d_mlp,B4_cellhead,B4b_cellhead174,B2_K8,A2_W0]
                              [--shifts -6,-4,-2,0,2,4,6] [--workers 3]
輸出 $OUT_AB/rangeshift/：shift_counts.csv（每個 變體×規則×平移×折×種子×錄製段）、shift_summary.csv、check_s0.txt
"""
import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ab_common as A
C = A.C

ap = argparse.ArgumentParser()
ap.add_argument('--counts', required=True)
ap.add_argument('--cfar-folds', required=True)
ap.add_argument('--variants', default='base,B1a_tddense,B1d_mlp,B4_cellhead,B4b_cellhead174,B2_K8,A2_W0')
ap.add_argument('--shifts', default='-6,-4,-2,0,2,4,6')
ap.add_argument('--rules', default='a_per_cell,c_merge_tol2')
ap.add_argument('--workers', type=int, default=3)
a = ap.parse_args()
OUT = A.OUT_AB / 'rangeshift'; OUT.mkdir(parents=True, exist_ok=True)
VARS = a.variants.split(',')
SHIFTS = [int(x) for x in a.shifts.split(',')]
RULES = a.rules.split(',')
N = C.N_CELLS

# 主表的門檻與 s=0 的參考計數
THR, REF = {}, {}
for path in a.counts.split(','):
    for r in csv.DictReader(open(path)):
        if r['part'] != 'test' or float(r['pfa']) != 0.01 or r['variant'] not in VARS:
            continue
        key = (r['variant'], r['rule'], int(r['fold']), int(r['seed']))
        THR[key] = float(r['thr'])
        REF[key + (r['recording'],)] = (int(r['tp']), int(r['fp']))


def shifted(P, tg, s):
    """功率沿距離平移 s 格（循環），回傳 (平移後功率, 平移後目標, 計分欄位 lo:hi)。"""
    Ps = np.roll(P, s, axis=1)
    lo, hi = (s, N) if s >= 0 else (0, N + s)
    tgs = [[t + s - lo for t in fr if lo <= t + s < hi] for fr in tg]
    return Ps, tgs, lo, hi


def counts_at(score, tg, thr, rule, cmp):
    c, nt, neg = C.evaluate_counts(score, tg, [thr], None, cmp, rules=(rule,))
    return int(c[rule][0, 1]), int(nt), int(c[rule][0, 2]), int(neg)


def nn_job(job):
    v, f, s = job
    os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '3')
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(3); tf.config.threading.set_inter_op_parallelism_threads(1)
    run = A.OUT_AB / v / 'runs' / 'B' / f'f{f}_s{s}_w1'
    man = json.load(open(run / 'manifest.json'))
    feat = A.VARIANTS[v]['feat']; stats = man.get('norm_stats')
    model = tf.keras.models.load_model(run / 'model.h5', compile=False)
    rows = []
    for n in C.fold_split(f)['test']:
        r = A.recording(n)
        P = r['P']; tg = C.build_targets(r['y_roi3'].astype(np.float32), C.nominal_bins([n] * len(P)))
        for sh in SHIFTS:
            Ps, tgs, lo, hi = shifted(P, tg, sh)
            X = A.features(A.transform(Ps, feat, stats), feat).astype(np.float32)
            p = model.predict(X, verbose=0, batch_size=512)[:, lo:hi]
            for rule in RULES:
                tp, nt, fp, neg = counts_at(p, tgs, THR[(v, rule, f, s)], rule, '>=')
                rows.append(dict(variant=v, rule=rule, shift=sh, fold=f, seed=s, recording=n, tp=tp, nt=nt, fp=fp, neg=neg))
    tf.keras.backend.clear_session()
    return rows


def cfar_job(job):
    f, cfg = job
    rows = []
    for n in C.fold_split(f)['test']:
        P = C.load_power(n); y = C.load_xy(n)[1]
        tg = C.build_targets(y, C.nominal_bins([n] * len(y)))
        for sh in SHIFTS:
            Ps, tgs, lo, hi = shifted(P, tg, sh)
            sc = C.cfar_score(Ps, 'CA', guard=cfg['guard'], ref=cfg['ref'])[:, lo:hi]
            tp, nt, fp, neg = counts_at(sc, tgs, cfg['thr'], 'a_per_cell', '>')
            for s in range(1, 6):
                rows.append(dict(variant='CFAR_CA_tuned', rule='a_per_cell', shift=sh, fold=f, seed=s, recording=n,
                                 tp=tp, nt=nt, fp=fp, neg=neg))
    return rows


if __name__ == '__main__':
    jobs = [(v, f, s) for v in VARS for f in range(C.N_FOLDS) for s in range(1, 6)]
    for v, f, s in jobs:
        assert (A.OUT_AB / v / 'runs' / 'B' / f'f{f}_s{s}_w1' / 'model.h5').exists(), f'缺模型 {v} f{f} s{s}'
        for rule in RULES:
            assert (v, rule, f, s) in THR, f'counts.csv 沒有 {v} {rule} f{f} s{s}'
    folds = [r for r in csv.DictReader(open(a.cfar_folds)) if r['kind'] == 'CA' and r['setting'] == 'tuned']
    cjobs = [(int(r['fold']), dict(ref=int(r['ref']), guard=int(r['guard']), thr=float(r['thr']))) for r in folds]
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, rr in enumerate(ex.map(nn_job, jobs), 1):
            rows += rr
            if i % 10 == 0:
                print(f'{i}/{len(jobs)} 個模型完成', flush=True)
        for rr in ex.map(cfar_job, cjobs):
            rows += rr
    keys = list(rows[0])
    with open(OUT / 'shift_counts.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(rows)

    # s = 0 檢查
    bad = []
    for r in rows:
        if r['shift'] != 0 or r['variant'].startswith('CFAR'):
            continue
        ref = REF[(r['variant'], r['rule'], r['fold'], r['seed'], r['recording'])]
        if ref != (r['tp'], r['fp']):
            bad.append((r['variant'], r['rule'], r['fold'], r['seed'], r['recording'], ref, (r['tp'], r['fp'])))
    with open(OUT / 'check_s0.txt', 'w') as fh:
        n0 = sum(1 for r in rows if r['shift'] == 0 and not r['variant'].startswith('CFAR'))
        fh.write(f's=0 與 counts.csv 比對：{n0 - len(bad)}/{n0} 相同\n')
        for b in bad[:50]:
            fh.write(repr(b) + '\n')
    print(open(OUT / 'check_s0.txt').read(), flush=True)

    # 彙總：走廊 PD／PFA（15 段加總，種子平均）；另外單看 0.5 m 和 3 m
    summ = []
    for v in VARS + ['CFAR_CA_tuned']:
        for rule in RULES:
            for sh in SHIFTS:
                sel = [r for r in rows if r['variant'] == v and r['rule'] == rule and r['shift'] == sh]
                if not sel:
                    continue
                out = dict(variant=v, rule=rule, shift=sh, shift_m=round(sh * C.CELL_M, 3))
                for tag, keep in (('all', None), ('0_5m', '0_5m'), ('3m', '3m')):
                    pds, pfs = [], []
                    for s in range(1, 6):
                        it = [r for r in sel if r['seed'] == s and (keep is None or r['recording'] == keep)]
                        nt = sum(r['nt'] for r in it)
                        pds.append(sum(r['tp'] for r in it) / nt if nt else np.nan)
                        pfs.append(sum(r['fp'] for r in it) / sum(r['neg'] for r in it))
                    out[f'PD_{tag}'] = round(100 * float(np.mean(pds)), 2)
                    out[f'PD_{tag}_sd'] = round(100 * float(np.std(pds, ddof=1)), 2)
                    if tag == 'all':
                        out['PFA_all'] = round(100 * float(np.mean(pfs)), 3)
                summ.append(out)
    with open(OUT / 'shift_summary.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, list(summ[0])); w.writeheader(); w.writerows(summ)
    for s_ in summ:
        print(s_, flush=True)
