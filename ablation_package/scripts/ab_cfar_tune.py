"""E1：CFAR 參數也在驗證集上調（讓 CFAR 和神經網路一樣有「挑設定」的機會）。

網格：參考格 ref ∈ {8, 12, 18, 24, 32, 40, 48, 54}（擴充過兩次，見下面 REFS 的註解）、保護格 guard ∈ {0, 2, 4, 6}、
      OS 的 rank = round(ref × q)，q ∈ {0.5, 0.625, 0.75}（11/29 的預設 18／6／14 不在這個 q 網格上，另外加入）。
每一折、每一種 CFAR：在「驗證集」上算每個設定在實際 PFA = 1%（規則 a）時的 PD，挑最高的設定，再把那個設定和
那個門檻原封不動套到測試集（走廊）與 SF736。CFAR 的判定和 rt_common 相同：score = 功率 ÷ 參考格統計量，score > 門檻。
門檻網格：用驗證集非目標格 score 的分位數（PFA 0.1%–5% 附近 400 點），和 CFAR 理論 α 無關，所以不同 ref 都適用。
檢查：預設設定（18／6／14）的走廊 PD 印出來，和 11/29 rt_eval 的值比較（門檻網格不同，可能有小差異）。
輸出：$OUT_AB/cfar_tune/table_cfar_tuned.csv（三種 CFAR × 調參／固定 18／6 的走廊與 SF736 結果）、table_cfar_tuned_per_fold.csv（每折挑到的設定）
資料：功率用 rt_common.load_power（IQ），標籤用 ab_common.recording（從 IQ 重算），所以只需要 23 個 IQ 檔，不需要學長的 X/y .mat。
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ab_common as A
C = A.C

OUT = A.OUT_AB / 'cfar_tune'; OUT.mkdir(parents=True, exist_ok=True)
X = 0.01
REFS, GUARDS, QS = (8, 12, 18, 24, 32, 40, 48, 54), (0, 2, 4, 6), (0.5, 0.625, 0.75)   # 32、40 是第一次（8–24）多數折選在邊界 24 後加的；48、54 是第二次（8–40）多數折又選在邊界 40 後加的。54 是 56 格扣掉受測格與 1 格餘裕的上限


def configs(kind):
    out = []
    for ref in REFS:
        for g in GUARDS:
            if kind == 'OS':
                ranks = sorted({max(1, int(round(ref * q))) for q in QS} | ({14} if ref == 18 else set()))
                out += [(ref, g, k) for k in ranks]
            else:
                out.append((ref, g, None))
    return out


def part_data(names):
    P = np.concatenate([C.load_power(n) for n in names])
    ys, srcs = [], []
    for n in names:   # 標籤：ab_common 從 IQ 重算的學長標籤（ROI ±3），和 y_*_R18G6.mat 逐位元相同（ab_check0 檢查 1）
        y = A.recording(n)['y_roi3'].astype(np.float32); ys.append(y); srcs += [n] * len(y)
    y = np.concatenate(ys); src = np.array(srcs)
    assert P.shape == y.shape
    return dict(P=P, src=src, tg=C.build_targets(y, C.nominal_bins(src)))


def score(P, kind, cfg):
    ref, g, k = cfg
    return C.cfar_score(P, kind, guard=g, ref=ref, rank=k if k else 14)


def counts(sc, tg, thr):
    c, nt, neg = C.evaluate_counts(sc, tg, [thr], None, '>', rules=('a_per_cell',))
    return int(c['a_per_cell'][0, 1]), nt, int(c['a_per_cell'][0, 2]), neg


sf = part_data(C.SF736)
rows, choices = [], {}
pooled = {}
for f in range(C.N_FOLDS):
    sp = C.fold_split(f)
    va, te = part_data(sp['val']), part_data(sp['test'])
    for kind in C.CFAR_KINDS:
        best = None; default = None
        for cfg in configs(kind) + ([(18, 6, 14)] if kind == 'OS' else []):
            sv = score(va['P'], kind, cfg)
            neg_mask = np.ones(sv.shape, bool)
            for i, t in enumerate(va['tg']):
                neg_mask[i, t] = False
            fin = sv[neg_mask & np.isfinite(sv)]
            grid = np.unique(np.quantile(fin, np.linspace(0.95, 0.9995, 400)))
            cnt, nt, neg = C.evaluate_counts(sv, va['tg'], grid, None, '>', rules=('a_per_cell',))
            cur = C.curve_from_counts(cnt['a_per_cell'], nt, neg)
            thr = C.threshold_at_pfa(cur, X)
            if thr is None:
                continue
            vpd = C.pd_at_pfa(cur, X)
            item = (vpd, cfg, thr)
            if best is None or vpd > best[0]:
                best = item
            if cfg == (18, 6, 14 if kind == 'OS' else None):
                default = item
        for tag, it in (('tuned', best), ('default_18_6', default)):
            vpd, cfg, thr = it
            tc = counts(score(te['P'], kind, cfg), te['tg'], thr)
            sc_ = counts(score(sf['P'], kind, cfg), sf['tg'], thr)
            pooled.setdefault((kind, tag), []).append((tc, sc_))
            rows.append(dict(fold=f, kind=kind, setting=tag, ref=cfg[0], guard=cfg[1], rank=cfg[2], thr=thr,
                             val_PD_pct=round(100 * vpd, 2), test_PD_pct=round(100 * tc[0] / tc[1], 2),
                             test_PFA_pct=round(100 * tc[2] / tc[3], 3), sf736_PD_pct=round(100 * sc_[0] / sc_[1], 2)))
            print(rows[-1], flush=True)

summary = []
for (kind, tag), lst in pooled.items():
    tp = sum(t[0][0] for t in lst); nt = sum(t[0][1] for t in lst); fp = sum(t[0][2] for t in lst); ng = sum(t[0][3] for t in lst)
    sfp = np.mean([t[1][0] / t[1][1] for t in lst])
    summary.append(dict(kind=kind, setting=tag, corridor_PD_pct=round(100 * tp / nt, 2), corridor_PFA_pct=round(100 * fp / ng, 3),
                        sf736_PD_pct=round(100 * sfp, 2)))
    print(summary[-1])
keys = list(rows[0])
with open(OUT / 'table_cfar_tuned_per_fold.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(rows)
with open(OUT / 'table_cfar_tuned.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, list(summary[0])); w.writeheader(); w.writerows(summary)
