"""第 8 步：把這台電腦跑出來的消融結果，和 A100 上的結果（ablation_package/expected/）逐項比對。

比什麼：
  1. CFAR 調參（E1）：沒有隨機性，數字應該和 A100 完全相同（容許 0.01 個百分點的四捨五入差）。
  2. 神經網路：每個變體的走廊 PD（規則 a、c）和會議室 SF736 PD。
     A100 的對照值是用 A100 的 counts.csv、只取這次跑的那幾個種子重新彙總的（--ref 那個表），所以快速版（1 個種子）也有對得上的對照。
     同一種 CPU、同樣的執行緒數，結果會逐位元相同；換一台電腦，浮點運算的順序可能不同，訓練過程會慢慢分岔，
     所以容許誤差 = max(1 個百分點, 2 × A100 五個種子之間的標準差 ÷ √種子數)。
  3. 結論：第 1 階段報告的 4 個主要結論，在這次的結果上是否仍然成立。
用法：python ab_check_expected.py --mine 我的/table_ablation.csv --ref A100子集/table_ablation.csv
        --full ../expected/table_ablation.csv --cfar-mine 我的/table_cfar_tuned.csv --cfar-ref ../expected/table_cfar_tuned.csv
        --seeds 1 --out 我的/summary.md
"""
import argparse
import csv
import math

ap = argparse.ArgumentParser()
ap.add_argument('--mine', required=True)
ap.add_argument('--ref', required=True)
ap.add_argument('--full', required=True)
ap.add_argument('--cfar-mine', required=True)
ap.add_argument('--cfar-ref', required=True)
ap.add_argument('--seeds', required=True)
ap.add_argument('--out', required=True)
a = ap.parse_args()
seeds = []
for part in a.seeds.split(','):
    if '-' in part:
        lo, hi = part.split('-'); seeds += list(range(int(lo), int(hi) + 1))
    elif part:
        seeds.append(int(part))
n_seeds = len(seeds)


def load(path, key):
    return {tuple(r[k] for k in key): r for r in csv.DictReader(open(path))}


mine = load(a.mine, ('variant', 'rule'))
ref = load(a.ref, ('variant', 'rule'))
full = load(a.full, ('variant', 'rule'))
cm = load(a.cfar_mine, ('kind', 'setting'))
cr = load(a.cfar_ref, ('kind', 'setting'))

NAMES = {'base': 'M36（基準）', 'B1a_tddense': 'B1a LSTM→逐格Dense', 'B1b_rnn': 'B1b LSTM→SimpleRNN', 'B1c_gru': 'B1c LSTM→GRU',
         'B1d_mlp': 'B1d Akhtar逐格MLP', 'B4_cellhead': 'B4 逐格輸出', 'B4b_cellhead174': 'B4b 逐格輸出(加寬)',
         'A1a_globalminmax': 'A1a 共用min-max', 'A1b_logstd': 'A1b log標準化'}
RULE = {'a_per_cell': '規則a', 'c_merge_tol2': '規則c'}
items = []   # (項目, 這台, A100, 容許, 判定)


def judge(m, r, tol):
    d = abs(m - r)
    if d < 0.005:
        return '完全相同'
    return '在誤差內' if d <= tol + 1e-9 else '超出誤差'


for (v, rule), r in ref.items():
    if (v, rule) not in mine:
        items.append((f'{NAMES.get(v, v)} {RULE[rule]}', '缺', r['PD_pct'], '', '缺')); continue
    m = mine[(v, rule)]
    for col, sdcol, label in (('PD_pct', 'PD_sd', '走廊 PD'), ('SF736_PD_pct', 'SF736_PD_sd', '會議室 PD')):
        if rule != 'a_per_cell' and col == 'SF736_PD_pct':
            continue
        sd = float(full[(v, rule)][sdcol])
        tol = max(1.0, 2 * sd / math.sqrt(n_seeds))
        mv, rv = float(m[col]), float(r[col])
        items.append((f'{NAMES.get(v, v)} {RULE[rule]} {label} (%)', mv, rv, round(tol, 2), judge(mv, rv, tol)))

for (k, st), r in cr.items():
    m = cm.get((k, st))
    for col, label in (('corridor_PD_pct', '走廊 PD'), ('corridor_PFA_pct', '走廊 PFA'), ('sf736_PD_pct', '會議室 PD')):
        if m is None:
            items.append((f'{k}-CFAR {"調參" if st == "tuned" else "固定18/6"} {label} (%)', '缺', r[col], 0.01, '缺')); continue
        mv, rv = float(m[col]), float(r[col])
        items.append((f'{k}-CFAR {"調參" if st == "tuned" else "固定18/6"} {label} (%)', mv, rv, 0.01,
                      '完全相同' if abs(mv - rv) <= 0.01 + 1e-9 else '超出誤差'))

# ---- 結論（用這台電腦的結果，規則 a）----
g = lambda v, c: float(mine[(v, 'a_per_cell')][c]) if (v, 'a_per_cell') in mine else float('nan')
ca = float(cm[('CA', 'tuned')]['corridor_PD_pct']) if ('CA', 'tuned') in cm else float('nan')
tol1 = max(2.0, 2 * float(full[('base', 'a_per_cell')]['PD_sd']) / math.sqrt(n_seeds))   # 5 種子 2.32、1 種子 5.18（A100 M36 種子間標準差 2.59）
concl = [
    (f'LSTM 換成沒有記憶的逐格 Dense（B1a），走廊 PD 和 M36 的差在 M36 種子之間的變異內（±{tol1:.2f} pp）', abs(g('B1a_tddense', 'PD_pct') - g('base', 'PD_pct')) <= tol1,
     f"B1a {g('B1a_tddense', 'PD_pct'):.2f}% vs M36 {g('base', 'PD_pct'):.2f}%"),
    ('Flatten 換成逐格輸出（B4、B4b），會議室 SF736 的 PD 都比 M36 高', g('B4_cellhead', 'SF736_PD_pct') > g('base', 'SF736_PD_pct') and g('B4b_cellhead174', 'SF736_PD_pct') > g('base', 'SF736_PD_pct'),
     f"B4 {g('B4_cellhead', 'SF736_PD_pct'):.2f}%、B4b {g('B4b_cellhead174', 'SF736_PD_pct'):.2f}% vs M36 {g('base', 'SF736_PD_pct'):.2f}%"),
    ('CA-CFAR 參數也在驗證集上挑之後，走廊 PD 不低於 M36 減 3 個百分點（兩者差不多）', ca >= g('base', 'PD_pct') - 3,
     f"CA-CFAR 調參 {ca:.2f}% vs M36 {g('base', 'PD_pct'):.2f}%"),
    ('Akhtar 逐格 MLP（B1d）的走廊 PD 比 M36 低', g('B1d_mlp', 'PD_pct') < g('base', 'PD_pct'),
     f"B1d {g('B1d_mlp', 'PD_pct'):.2f}% vs M36 {g('base', 'PD_pct'):.2f}%"),
]

cnt = {}
for it in items:
    cnt[it[4]] = cnt.get(it[4], 0) + 1
lines = [f'# 消融實驗第 1 階段：這台電腦 vs A100（種子 {a.seeds}，共 {n_seeds} 個）', '',
         '| 項目 | 這台電腦 | A100 | 容許誤差 (±pp) | 判定 |', '|---|---|---|---|---|']
lines += [f'| {i[0]} | {i[1]} | {i[2]} | {i[3]} | {i[4]} |' for i in items]
lines += ['', '## 結論是否仍然成立（用這台電腦的結果）', '', '| 結論 | 數字 | 成立 |', '|---|---|---|']
lines += [f'| {c[0]} | {c[2]} | {"是" if c[1] else "否"} |' for c in concl]
open(a.out, 'w').write('\n'.join(lines) + '\n')

for i in items:
    print(f'{i[0]:42s} 這台 {i[1]!s:>8}  A100 {i[2]!s:>8}  容許 ±{i[3]!s:<5} {i[4]}')
print()
for c in concl:
    print(('成立  ' if c[1] else '不成立') + f' {c[0]}（{c[2]}）')
print()
summary = '、'.join(f'{k} {v}' for k, v in cnt.items())
print(f'{len(items)} 項：{summary}')
bad = cnt.get('超出誤差', 0) + cnt.get('缺', 0)
if bad == 0 and all(c[1] for c in concl):
    print('重現完成：數字都在誤差內，4 個結論都成立')
elif bad == 0:
    print('數字都在誤差內，但有結論不成立：把 summary.md 給負責人看')
else:
    print(f'有 {bad} 項超出誤差或缺少：把 summary.md 給負責人看')
print('完整表格：', a.out)
