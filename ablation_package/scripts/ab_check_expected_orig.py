"""第 11 步：學長切法的結果，和 A100 上的結果（ablation_package/expected/origsplit/）逐項比對。

比什麼：
  1. M36 vs CFAR（第 9 步，ab_origsplit_cfar.py）：CFAR 沒有隨機性；M36 用的是學長存下的同一個模型檔。
     所以每個數字都應該和 A100 相同（容許 0.01 個百分點）。
  2. 重訓的 9 個設定（第 10 步）：走廊後 20% 的 PD（規則 a、c）和會議室 PD。
     A100 的對照值只取這次跑的那幾個種子（--ref，由 per_model_origsplit.csv 重新彙整），所以快速版也有對照。
     換一台電腦訓練會慢慢分岔，容許誤差 = max(1 個百分點, 2 × A100 五個種子之間的標準差 ÷ √種子數)。
  3. 結論：學長切法的 3 個主要結論，在這次的結果上是否仍然成立。
用法：python ab_check_expected_orig.py --mine 我的/table_origsplit_nn.csv --ref A100子集/table_origsplit_nn.csv
        --full ../expected/origsplit/table_origsplit_nn.csv --cfar-mine 我的/table_origsplit.csv
        --cfar-ref ../expected/origsplit/table_origsplit.csv --seeds 1 --out 我的/summary_origsplit.md
"""
import argparse
import csv
import math

ap = argparse.ArgumentParser()
for k in ('--mine', '--ref', '--full', '--cfar-mine', '--cfar-ref', '--seeds', '--out'):
    ap.add_argument(k, required=True)
a = ap.parse_args()
seeds = []
for part in a.seeds.split(','):
    if '-' in part:
        lo, hi = part.split('-'); seeds += list(range(int(lo), int(hi) + 1))
    elif part:
        seeds.append(int(part))
n_seeds = len(seeds)

load = lambda p, key: {tuple(r[k] for k in key): r for r in csv.DictReader(open(p))}
mine, ref, full = (load(p, ('variant',)) for p in (a.mine, a.ref, a.full))
cm, cr = (load(p, ('method', 'setting')) for p in (a.cfar_mine, a.cfar_ref))
NAMES = {'base': 'M36（重訓）', 'B1a_tddense': 'B1a LSTM→逐格Dense', 'B1b_rnn': 'B1b LSTM→SimpleRNN', 'B1c_gru': 'B1c LSTM→GRU',
         'B1d_mlp': 'B1d Akhtar逐格MLP', 'B4_cellhead': 'B4 逐格輸出', 'B4b_cellhead174': 'B4b 逐格輸出(加寬)',
         'A1a_globalminmax': 'A1a 共用min-max', 'A1b_logstd': 'A1b log標準化'}
items = []   # (項目, 這台, A100, 容許, 判定)


def judge(m, r, tol):
    d = abs(m - r)
    return '完全相同' if d < 0.005 else ('在誤差內' if d <= tol + 1e-9 else '超出誤差')


for (k, st), r in cr.items():
    m = cm.get((k, st))
    for col, label in (('T_test_PD', '後20% PD（測試集定門檻）'), ('V_test_PD', '後20% PD（前80%定門檻）'), ('sf736_PD_V', '會議室 PD')):
        if not r.get(col):
            continue
        rv = float(r[col]) * 100
        if m is None or not m.get(col):
            items.append((f'{k} {st} {label} (%)', '缺', round(rv, 2), 0.01, '缺')); continue
        mv = float(m[col]) * 100
        items.append((f'{k} {st} {label} (%)', round(mv, 2), round(rv, 2), 0.01, '完全相同' if abs(mv - rv) <= 0.01 else '超出誤差'))

for (v,), r in ref.items():
    if (v,) not in mine:
        items.append((f'{NAMES.get(v, v)} 走廊後20% PD', '缺', r['PD_a'], '', '缺')); continue
    m = mine[(v,)]
    for col, sdcol, label in (('PD_a', 'PD_a_sd', '規則a 走廊後20% PD'), ('PD_c', 'PD_a_sd', '規則c 走廊後20% PD'),
                              ('SF736_PD', 'SF736_PD_sd', '會議室 PD')):
        tol = max(1.0, 2 * float(full[(v,)][sdcol]) / math.sqrt(n_seeds))
        mv, rv = float(m[col]), float(r[col])
        items.append((f'{NAMES.get(v, v)} {label} (%)', mv, rv, round(tol, 2), judge(mv, rv, tol)))

# ---- 結論（門檻寫死在這裡，是看過 A100 結果之後定的，只是用來確認「趨勢一樣」）
g = lambda v, c='PD_a': float(mine[(v,)][c]) if (v,) in mine else float('nan')
d = lambda v: g(v) - g('base')
concl = [
    ('1. 重訓的 M36 在學長切法下接近學長的 98.81%（≥ 97%）', g('base') >= 97, f'{g("base"):.2f}%'),
    ('2. LSTM 換掉（B1a、B1b、B1c）差不到 2 個百分點', all(abs(d(v)) < 2 for v in ('B1a_tddense', 'B1b_rnn', 'B1c_gru')),
     '、'.join(f'{d(v):+.2f}' for v in ('B1a_tddense', 'B1b_rnn', 'B1c_gru'))),
    ('3. 學長切法下 Flatten 顯得重要：B4、B4b 比 M36 差，B1d 差 10 個百分點以上',
     d('B4_cellhead') < 0 and d('B4b_cellhead174') < 0 and d('B1d_mlp') < -10,
     f'B4 {d("B4_cellhead"):+.2f}、B4b {d("B4b_cellhead174"):+.2f}、B1d {d("B1d_mlp"):+.2f}'),
]

bad = [i for i in items if i[4] in ('超出誤差', '缺')]
ok_c = all(c[1] for c in concl)
L = [f'# 消融實驗第 1 階段（學長切法）：這台電腦 vs A100（種子 {a.seeds}，共 {n_seeds} 個）', '',
     '| 項目 | 這台電腦 | A100 | 容許誤差 (±pp) | 判定 |', '|---|---|---|---|---|']
L += [f'| {i[0]} | {i[1]} | {i[2]} | {i[3]} | {i[4]} |' for i in items]
L += ['', '## 結論是否成立', '', '| 結論 | 這台電腦 | 成立 |', '|---|---|---|']
L += [f'| {c[0]} | {c[2]} | {"是" if c[1] else "否"} |' for c in concl]
verdict = ('重現完成：數字都在誤差內，3 個結論都成立' if not bad and ok_c else
           f'有 {len(bad)} 項超出誤差或缺少、{sum(not c[1] for c in concl)} 個結論不成立：把這個檔給負責人')
L += ['', f'**{verdict}**', '']
open(a.out, 'w').write('\n'.join(L))
print('\n'.join(L))
print('寫入', a.out)
