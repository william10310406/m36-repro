"""E1：CFAR 參數也在驗證集上調（讓 CFAR 和神經網路一樣有「挑設定」的機會）。

網格：參考格 ref ∈ {8, 12, 18, 24, 32, 40, 48, 54}（擴充過兩次，見下面 REFS 的註解）、保護格 guard ∈ {0, 2, 4, 6}、
      OS 的 rank = round(ref × q)，q ∈ {0.5, 0.625, 0.75}（11/29 的預設 18／6／14 不在這個 q 網格上，另外加入）。
每一折、每一種 CFAR：在「驗證集」上算每個設定在實際 PFA = 1%（規則 a）時的 PD，挑最高的設定，再把那個設定和
那個門檻原封不動套到測試集（走廊）與 SF736。CFAR 的判定和 rt_common 相同：score = 功率 ÷ 參考格統計量，score > 門檻。
門檻網格：用驗證集非目標格 score 的分位數（PFA 0.1%–5% 附近 400 點），和 CFAR 理論 α 無關，所以不同 ref 都適用。
檢查：預設設定（18／6／14）的走廊 PD 印出來，和 11/29 rt_eval 的值比較（門檻網格不同，可能有小差異）。
輸出：$OUT_AB/cfar_tune/table_cfar_tuned.csv（三種 CFAR × 調參／固定 18／6 的走廊與 SF736 結果）、table_cfar_tuned_per_fold.csv（每折挑到的設定）
資料：功率用 rt_common.load_power（IQ），標籤用 ab_common.recording（從 IQ 重算），所以只需要 23 個 IQ 檔，不需要學長的 X/y .mat。
多幀（第 2 階段補充）：--K 4 會先把每段錄製的功率換成「這一幀和前 3 幀的平均」（ab_common.avg_frames，非同調積分），
其他完全相同；輸出到 $OUT_AB/cfar_tune_K4/。另外寫 counts_per_recording.csv（每折、每段測試錄製和會議室的偵測數／誤報數），
給 ab_cfar_mf_compare.py 算重抽樣信賴區間（規則 a；規則 c 的門檻另外在驗證集的規則 c 曲線上定在 PFA 1%）。--K 1（預設）和原本的結果完全相同。
--mode ref：受測格用「這一幀」的功率，只有參考格（背景估計）用 K 幀平均。這是另一種常見的多幀 CFAR：
     背景估計比較穩，但受測格不會被平均掉。輸出到 $OUT_AB/cfar_tune_K4_ref/。
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ab_common as A
C = A.C

ap = argparse.ArgumentParser()
ap.add_argument('--K', type=int, default=1, help='多幀平均的幀數（1 = 原本只看一幀）')
ap.add_argument('--mode', choices=['all', 'ref'], default='all', help='all：功率全部先平均；ref：只有參考格用平均')
_a = ap.parse_args(); K, MODE = _a.K, _a.mode
OUT = A.OUT_AB / ('cfar_tune' if K == 1 else f'cfar_tune_K{K}' + ('_ref' if MODE == 'ref' else '')); OUT.mkdir(parents=True, exist_ok=True)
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
    P = np.concatenate([A.avg_frames(C.load_power(n), K) for n in names])
    P1 = np.concatenate([C.load_power(n) for n in names]) if MODE == 'ref' else None
    ys, srcs = [], []
    for n in names:   # 標籤：ab_common 從 IQ 重算的學長標籤（ROI ±3），和 y_*_R18G6.mat 逐位元相同（ab_check0 檢查 1）
        y = A.recording(n)['y_roi3'].astype(np.float32); ys.append(y); srcs += [n] * len(y)
    y = np.concatenate(ys); src = np.array(srcs)
    assert P.shape == y.shape
    return dict(P=P, P1=P1, src=src, tg=C.build_targets(y, C.nominal_bins(src)))


def score(part, kind, cfg):
    ref, g, k = cfg
    sc = C.cfar_score(part['P'], kind, guard=g, ref=ref, rank=k if k else 14)
    if MODE == 'ref':   # 平均功率 ÷ 參考格統計量 × (這一幀 ÷ 平均功率) = 這一幀 ÷ 平均後的參考格統計量
        with np.errstate(divide='ignore', invalid='ignore'):
            sc = np.where(part['P'] > 0, sc * part['P1'] / part['P'], -np.inf)
    return sc


def counts(sc, tg, thr):
    c, nt, neg = C.evaluate_counts(sc, tg, [thr], None, '>', rules=('a_per_cell',))
    return int(c['a_per_cell'][0, 1]), nt, int(c['a_per_cell'][0, 2]), neg


sf = part_data(C.SF736)
rows, choices = [], {}
per_rec = []   # 每段錄製的計數（給重抽樣 CI）


def rec_counts(part, sc, thr, fold, kind, tag, pname, rule='a_per_cell'):
    for n in sorted(set(part['src'])):
        m = part['src'] == n
        c, nt, neg = C.evaluate_counts(sc[m], [t for t, k in zip(part['tg'], m) if k], [thr], None, '>', rules=(rule,))
        per_rec.append(dict(K=K, mode=MODE, rule=rule, fold=fold, kind=kind, setting=tag, part=pname, recording=n,
                            tp=int(c[rule][0, 1]), nt=nt, fp=int(c[rule][0, 2]), neg=neg))


def thr_rule_c(sv, tg):
    """規則 c 的門檻：在驗證集的規則 c 曲線上找實際 PFA 1%（和 ab_compare 對神經網路的做法相同）。"""
    neg_mask = np.ones(sv.shape, bool)
    for i, t in enumerate(tg):
        neg_mask[i, t] = False
    grid = np.unique(np.quantile(sv[neg_mask & np.isfinite(sv)], np.linspace(0.95, 0.9995, 160)))
    cnt, nt, neg = C.evaluate_counts(sv, tg, grid, None, '>', rules=('c_merge_tol2',))
    return C.threshold_at_pfa(C.curve_from_counts(cnt['c_merge_tol2'], nt, neg), X)
pooled = {}
for f in range(C.N_FOLDS):
    sp = C.fold_split(f)
    va, te = part_data(sp['val']), part_data(sp['test'])
    for kind in C.CFAR_KINDS:
        best = None; default = None
        for cfg in configs(kind) + ([(18, 6, 14)] if kind == 'OS' else []):
            sv = score(va, kind, cfg)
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
            ste, ssf = score(te, kind, cfg), score(sf, kind, cfg)
            tc = counts(ste, te['tg'], thr)
            sc_ = counts(ssf, sf['tg'], thr)
            rec_counts(te, ste, thr, f, kind, tag, 'test'); rec_counts(sf, ssf, thr, f, kind, tag, 'sf736')
            tc_ = thr_rule_c(score(va, kind, cfg), va['tg'])
            if tc_ is not None:
                rec_counts(te, ste, tc_, f, kind, tag, 'test', 'c_merge_tol2'); rec_counts(sf, ssf, tc_, f, kind, tag, 'sf736', 'c_merge_tol2')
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
with open(OUT / 'counts_per_recording.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, list(per_rec[0])); w.writeheader(); w.writerows(per_rec)
with open(OUT / 'table_cfar_tuned.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, list(summary[0])); w.writeheader(); w.writerows(summary)
