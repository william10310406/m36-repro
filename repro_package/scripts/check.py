"""把 $OUT_DIR/s*/result.json 的實際值和 expected_values.csv 的預期值逐項比對。

輸出：$OUT_DIR/summary.csv、$OUT_DIR/summary.md（每一項：實際、預期、允許誤差、出處、是否在誤差內）
判斷規則（expected_values.csv 的 rule 欄）：
  eq     實際 == 預期（數字、True/False、[列, 欄]）
  abs    |實際 − 預期| ≤ tol
  le     實際 ≤ 預期（誤差類的上限）
  lt     實際 < 預期
  trunc  0 ≤ 實際 − 預期 < tol（論文把小數去掉的整數）
  range  預期寫成 lo..hi，lo ≤ 實際 ≤ hi
  info   論文沒有數字（無法確認），只記錄實際值
結果欄：是／否／缺（該步沒有跑或沒有這個鍵）／—（info）。note 欄有「已知不符」的，代表論文與學長自己的檔本來就對不上。
用法：python check.py [S1 S2 ...]（不給參數＝全部）
"""
import csv
import json
import sys

from common import OUT, PKG

steps = set(sys.argv[1:])
actual = {}
for f in sorted(OUT.glob('s*/result.json')):
    actual.update(json.load(open(f)))


def parse(s):
    s = s.strip()
    if s in ('True', 'False'):
        return s == 'True'
    if s.startswith('['):
        return json.loads(s)
    try:
        return float(s)
    except ValueError:
        return s


def judge(rule, exp, tol, act):
    if rule == 'info':
        return '—'
    if act is None:
        return '缺'
    if rule == 'eq':
        if isinstance(exp, float) and isinstance(act, (int, float)) and not isinstance(act, bool):
            return '是' if act == exp else '否'
        return '是' if act == exp else '否'
    if rule == 'range':
        lo, hi = (float(x) for x in exp.split('..'))
        return '是' if lo <= act <= hi else '否'
    if rule == 'abs':
        return '是' if abs(act - exp) <= tol + 1e-12 else '否'
    if rule == 'le':
        return '是' if act <= exp else '否'
    if rule == 'lt':
        return '是' if act < exp else '否'
    if rule == 'trunc':
        return '是' if 0 <= act - exp < tol else '否'
    raise ValueError(rule)


def fmt(v):
    if isinstance(v, bool) or v is None:
        return str(v)
    if isinstance(v, float):
        return f'{v:.6g}' if (abs(v) < 1e-3 and v != 0) or abs(v) >= 1e6 else f'{v:.4f}'.rstrip('0').rstrip('.')
    return str(v)


rows = []
for r in csv.DictReader(open(PKG / 'expected_values.csv', encoding='utf-8')):
    if steps and r['step'] not in steps:
        continue
    exp = parse(r['expected']) if r['expected'] else None
    tol = float(r['tol']) if r['tol'] else 0.0
    act = actual.get(r['key'])
    ok = judge(r['rule'], exp if r['rule'] != 'range' else r['expected'], tol, act)
    tol_txt = {'eq': '完全相同', 'abs': f'±{r["tol"]}', 'le': f'≤ {r["expected"]}', 'lt': f'< {r["expected"]}',
               'trunc': f'0 ≤ 差 < {r["tol"]}', 'range': r['expected'], 'info': '—'}[r['rule']]
    rows.append(dict(id=r['id'], step=r['step'], item=r['item'], actual=fmt(act), expected=r['expected'] or '無法確認',
                     tolerance=tol_txt, source=r['source'], within=ok, note=r['note']))

with open(OUT / 'summary.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
with open(OUT / 'summary.md', 'w', encoding='utf-8') as f:
    f.write('| ID | 項目 | 實際值 | 預期值 | 允許誤差 | 出處 | 在誤差內 | 備註 |\n|---|---|---|---|---|---|---|---|\n')
    for r in rows:
        f.write('| ' + ' | '.join(r[k].replace('|', '/') for k in ('id', 'item', 'actual', 'expected', 'tolerance', 'source', 'within', 'note')) + ' |\n')
cnt = {k: sum(r['within'] == k for r in rows) for k in ('是', '否', '缺', '—')}
print(f'{len(rows)} 項：在誤差內 {cnt["是"]}、不在誤差內 {cnt["否"]}、缺 {cnt["缺"]}、只記錄 {cnt["—"]}')
for r in rows:
    if r['within'] in ('否', '缺'):
        print(f'  {r["within"]} {r["id"]} {r["item"]}: 實際 {r["actual"]}／預期 {r["expected"]}' + (f'（{r["note"]}）' if r['note'] else ''))
print('->', OUT / 'summary.md')
