"""彙整學長切法（ab_train_orig.py）的結果，評分方式照學長：門檻在「測試集」上定。

每個模型：測試集（每段走廊錄製後 20%）ROC 在實際 PFA 1% 的 PD（內插，rt_common.pd_at_pfa；規則 a、c），
同一個門檻（threshold_at_pfa）套到會議室 SF736 的 PD／PFA；另外列門檻 0.5（學長論文用的）的 PD／PFA（規則 a）。
種子平均 ± 標準差；配對差 = 同種子 變體 − 基準。沒有做重抽樣 CI（每次重抽都要重畫測試集 ROC）。

兩種用法：
  1) 從訓練好的模型算：python ab_compare_orig.py [--variants 全部] [--seeds 1-5] [--out 資料夾] [--ref 參考的 per_model_origsplit.csv]
     → 每個模型一列 per_model_origsplit.csv；base 和變體在同樣的種子都齊了，再寫 table_origsplit_nn.csv。
     給了 --ref，就把每個模型的數字和參考（A100）逐一比對。
  2) 從 A100 的每模型結果重建表：python ab_compare_orig.py --from-per-model expected/origsplit/per_model_origsplit.csv --out 資料夾
預設輸出：$OUT_AB/origsplit/
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ab_common as A
C = A.C
VARS = ['base', 'B1a_tddense', 'B1b_rnn', 'B1c_gru', 'B1d_mlp', 'B4_cellhead', 'B4b_cellhead174', 'A1a_globalminmax', 'A1b_logstd']
KEYS = ['PD_a', 'PD_c', 'SF_PD', 'SF_PFA', 'PD05', 'PFA05']
X_ = 0.01


def subsample(thr, ca, lo=1e-5, hi=0.2, n=160):   # rt_eval.py / ab_compare.py 原樣
    ok = (ca[:, 2] >= lo) & (ca[:, 2] <= hi); t = thr[ok]
    return t[np.unique(np.linspace(0, len(t) - 1, n).round().astype(int))] if len(t) > n else t


def one(v, s):
    """一個模型（變體 v、種子 s）的 6 個數字（0～1）。"""
    run = A.OUT_AB / v / 'runs' / 'O' / f'f0_s{s}_w1'
    d = {}
    for p in ('test', 'sf736'):
        y = np.load(run / f'y_{p}.npy'); src = np.load(run / f'src_{p}.npy')
        d[p] = dict(p=np.load(run / f'pred_{p}.npy'), tg=C.build_targets(y, C.nominal_bins(src)))
    cnt, nt, neg = C.evaluate_counts(d['test']['p'], d['test']['tg'], C.NN_THR, None, '>=', rules=('a_per_cell',))
    ca = C.curve_from_counts(cnt['a_per_cell'], nt, neg)
    t2 = subsample(C.NN_THR, ca)
    cnt2, _, _ = C.evaluate_counts(d['test']['p'], d['test']['tg'], t2, None, '>=', rules=('c_merge_tol2',))
    cc = C.curve_from_counts(cnt2['c_merge_tol2'], nt, neg)
    out = dict(PD_a=C.pd_at_pfa(ca, X_), PD_c=C.pd_at_pfa(cc, X_))
    thr = C.threshold_at_pfa(ca, X_)
    c, ntn, negn = C.evaluate_counts(d['sf736']['p'], d['sf736']['tg'], [thr], None, '>=', rules=('a_per_cell',))
    out.update(SF_PD=c['a_per_cell'][0, 1] / ntn, SF_PFA=c['a_per_cell'][0, 2] / negn)
    c, ntn, negn = C.evaluate_counts(d['test']['p'], d['test']['tg'], [0.5], None, '>=', rules=('a_per_cell',))
    out.update(PD05=c['a_per_cell'][0, 1] / ntn, PFA05=c['a_per_cell'][0, 2] / negn)
    return out


def table(R, variants, seeds):
    """R[(變體, 種子)] = one() 的結果 → 結果表（百分比）。"""
    rows = []
    for v in variants:
        g = lambda k: np.array([R[(v, s)][k] for s in seeds]) * 100
        diff = g('PD_a') - np.array([R[('base', s)]['PD_a'] for s in seeds]) * 100
        sd = lambda x: round(x.std(ddof=1), 2) if len(x) > 1 else float('nan')
        rows.append(dict(variant=v, PD_a=round(g('PD_a').mean(), 2), PD_a_sd=sd(g('PD_a')),
                         diff_a=round(diff.mean(), 2), seeds_better=f'{int((diff > 0).sum())}/{len(seeds)}',
                         PD_c=round(g('PD_c').mean(), 2), SF736_PD=round(g('SF_PD').mean(), 2), SF736_PD_sd=sd(g('SF_PD')),
                         SF736_PFA=round(g('SF_PFA').mean(), 2), PD_thr05=round(g('PD05').mean(), 2), PFA_thr05=round(g('PFA05').mean(), 3)))
        print(rows[-1], flush=True)
    return rows


def write(rows, path):
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)
    print('寫入', path, flush=True)


def read_per_model(path):
    return {(r['variant'], int(r['seed'])): {k: float(r[k]) for k in KEYS} for r in csv.DictReader(open(path))}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--variants', default=','.join(VARS))
    ap.add_argument('--seeds', default='1-5')
    ap.add_argument('--out', default=None)
    ap.add_argument('--from-per-model', default=None)
    ap.add_argument('--ref', default=None)
    a = ap.parse_args()
    out = Path(a.out) if a.out else A.OUT_AB / 'origsplit'; out.mkdir(parents=True, exist_ok=True)
    variants = ['base'] + [v for v in a.variants.split(',') if v and v != 'base']   # 預設第 1 階段的 9 個；第 2 階段用 --variants 指定
    seeds = C.parse_list(a.seeds)

    if a.from_per_model:
        R = read_per_model(a.from_per_model)
    else:
        R = {}
        for v in variants:
            for s in seeds:
                if (A.OUT_AB / v / 'runs' / 'O' / f'f0_s{s}_w1' / 'DONE').exists():
                    R[(v, s)] = one(v, s)
        if not R:
            sys.exit('沒有找到訓練完成的模型（$OUT_AB/<變體>/runs/O/f0_s<種子>_w1/DONE）')
        write([dict(variant=v, seed=s, **{k: repr(float(x)) for k, x in r.items()}) for (v, s), r in sorted(R.items())],
              out / 'per_model_origsplit.csv')
        if a.ref:
            ref = read_per_model(a.ref); n_same = 0
            print('\n和參考（A100）逐一比對（單位 %）：', flush=True)
            for (v, s), r in sorted(R.items()):
                if (v, s) not in ref:
                    print(f'  {v} 種子{s}：參考裡沒有'); continue
                same = all(abs(r[k] - ref[(v, s)][k]) < 1e-12 for k in KEYS); n_same += same
                print(f'  {v} 種子{s}：{"相同" if same else "不同"}　走廊 PD 這台 {r["PD_a"] * 100:.2f}／A100 {ref[(v, s)]["PD_a"] * 100:.2f}'
                      f'　會議室 PD 這台 {r["SF_PD"] * 100:.2f}／A100 {ref[(v, s)]["SF_PD"] * 100:.2f}', flush=True)
            print(f'  {n_same}/{len(R)} 個模型的數字和 A100 完全相同（不同也正常：換一台 CPU，訓練會慢慢分岔）', flush=True)

    ok_seeds = [s for s in seeds if all((v, s) in R for v in variants)]
    if not ok_seeds:
        print('base 和變體還沒有在同一個種子都訓練完，先不彙整成表。', flush=True)
        sys.exit(0)
    print('彙整的種子：', ok_seeds, flush=True)
    write(table(R, variants, ok_seeds), out / 'table_origsplit_nn.csv')
