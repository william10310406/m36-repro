"""第 5、6 步的小工具。
  python ab_runs.py estimate --variants base --seeds 1 --workers 5   訓練前：用 A100 的實測時間粗估要多久
  python ab_runs.py compare  --variants base --seeds 1               訓練後：每個模型跑了幾輪、最好在第幾輪、驗證集 PD，和 A100 比對
A100 的值在 ../expected/runs_A100.csv（第 1 階段）和 ../expected/phase2/runs_A100.csv（第 2 階段）（A100：AMD EPYC 7352，每個模型 3 執行緒，同時 12 個；M36 基準是同時 3 個）。
同一種 CPU、同樣的執行緒數，三個數字都會完全相同；換一台電腦可能從某一輪開始分岔，這是正常的（第 8 步才看最後的結果在不在誤差內）。
"""
import argparse
import csv
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPS = [HERE.parent / 'expected' / 'runs_A100.csv', HERE.parent / 'expected' / 'phase2' / 'runs_A100.csv']
OUT_AB = Path(os.environ['OUT_AB'])

ap = argparse.ArgumentParser()
ap.add_argument('what', choices=['estimate', 'compare'])
ap.add_argument('--variants', required=True)
ap.add_argument('--seeds', required=True)
ap.add_argument('--folds', default='0-4')
ap.add_argument('--workers', type=int, default=1)
a = ap.parse_args()


def parse(s):
    out = []
    for p in s.split(','):
        if '-' in p:
            lo, hi = p.split('-'); out += list(range(int(lo), int(hi) + 1))
        elif p:
            out.append(int(p))
    return out


V = a.variants.split(','); S = parse(a.seeds); F = parse(a.folds)
ref = {(r['variant'], int(r['fold']), int(r['seed'])): r for e in EXPS if e.exists() for r in csv.DictReader(open(e))}

if a.what == 'estimate':
    tot = 0.0; longest = 0.0
    for v in V:
        mins = [float(ref[(v, f, s)]['train_seconds']) / 60 for f in F for s in S]
        tot += sum(mins); longest = max(longest, max(mins))
        print(f'  {v:18s} {len(mins):3d} 個模型，A100 上每個平均 {sum(mins) / len(mins):5.1f} 分鐘（最久 {max(mins):.1f}）')
    mins = max(tot / a.workers, longest)
    t = f'{mins / 60:.1f} 小時' if mins >= 60 else f'{mins:.0f} 分鐘'
    print(f'粗估：A100 上合計 {tot:.0f} 個「模型分鐘」÷ 同時 {a.workers} 個 ≈ {t}。')
    print('  這只是用 A100 的速度換算：你的 CPU 每個核心比 A100（2.3 GHz 的伺服器 CPU）快，就會比這個短；同時跑的個數少，就會比這個長。')
    print('  中途關掉視窗沒關係，重跑同一步會從沒做完的模型接著跑。')
else:
    same = diff = miss = 0
    print(f'{"模型":28s} {"這台：輪數/最好輪/驗證PD":28s} {"A100：輪數/最好輪/驗證PD":28s} 判定')
    for v in V:
        for f in F:
            for s in S:
                m = OUT_AB / v / 'runs' / 'B' / f'f{f}_s{s}_w1' / 'manifest.json'
                r = ref[(v, f, s)]
                rv = f"{r['epochs_run']}/{r['best_epoch']}/{float(r['best_val_pd1']):.4f}"
                if not m.exists():
                    miss += 1; print(f'{v + f" f{f} s{s}":28s} {"（沒有）":28s} {rv:28s} 缺'); continue
                j = json.load(open(m))
                mv = f"{j['epochs_run']}/{j['best_epoch']}/{j['best_val_pd1']:.4f}"
                ok = (j['epochs_run'] == int(r['epochs_run']) and j['best_epoch'] == int(r['best_epoch'])
                      and abs(j['best_val_pd1'] - float(r['best_val_pd1'])) < 5e-6)
                same += ok; diff += not ok
                print(f'{v + f" f{f} s{s}":28s} {mv:28s} {rv:28s} {"相同" if ok else "不同"}')
    print(f'{same + diff + miss} 個模型：和 A100 完全相同 {same}、不同 {diff}、缺 {miss}')
    if diff:
        print('「不同」不代表錯：不同的 CPU 浮點運算順序不同，訓練會分岔。最後的結果在第 8 步和 A100 比對（有容許誤差）。')
    if miss:
        print('有模型沒有訓練完：看上面「失敗」那幾行的 log；重跑這一步會接著跑沒做完的。')
        raise SystemExit(1)
