"""排很多個消融訓練、同時跑 --workers 個（每個 --threads 執行緒）。有 DONE 檔的自動略過，中斷後重下同一行即可接著跑。
用法：python ab_launch.py --variants base,B4_cellhead --folds 0-4 --seeds 1-5 --workers 12 --threads 3 [--tag 名稱]
log：$OUT_AB/logs/<tag>/<變體>_f<折>_s<種子>.log；總進度：$OUT_AB/logs/<tag>/launch.log
"""
import argparse
import itertools
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ab_common as A
C = A.C

ap = argparse.ArgumentParser()
ap.add_argument('--variants', required=True, help="逗號分隔，或 'all'")
ap.add_argument('--folds', default='0-4')
ap.add_argument('--seeds', default='1-5')
ap.add_argument('--workers', type=int, default=12)
ap.add_argument('--threads', type=int, default=3)
ap.add_argument('--epochs', type=int, default=150)
ap.add_argument('--patience', type=int, default=20)
ap.add_argument('--tag', default='launch')
a = ap.parse_args()

variants = list(A.VARIANTS) if a.variants == 'all' else a.variants.split(',')
for v in variants:
    assert v in A.VARIANTS, f'沒有這個變體：{v}'
jobs = list(itertools.product(variants, C.parse_list(a.folds), C.parse_list(a.seeds)))
logdir = A.OUT_AB / 'logs' / a.tag; logdir.mkdir(parents=True, exist_ok=True)
main_log = open(logdir / 'launch.log', 'a')


def say(msg):
    line = f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] {msg}'
    print(line, flush=True); main_log.write(line + '\n'); main_log.flush()


def done_path(v, f, s):
    return A.OUT_AB / v / 'runs' / 'B' / f'f{f}_s{s}_w1' / 'DONE'


# 先把所有錄製段的 cache 建好（避免多個工作同時寫同一個檔）
for n in C.CORRIDOR + C.SF736:
    A.recording(n)

todo = [j for j in jobs if not done_path(*j).exists()]
say(f'共 {len(jobs)} 個工作，已完成 {len(jobs) - len(todo)} 個，這次要跑 {len(todo)} 個；同時 {a.workers} 個 × {a.threads} 執行緒；變體 {variants}')
done = [0]; fails = []


def run(job):
    v, f, s = job
    tag = f'{v}_f{f}_s{s}'
    cmd = [sys.executable, str(HERE / 'ab_train.py'), '--variant', v, '--fold', str(f), '--seed', str(s),
           '--threads', str(a.threads), '--epochs', str(a.epochs), '--patience', str(a.patience)]
    t0 = time.time()
    with open(logdir / f'{tag}.log', 'w') as lf:
        rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env={**os.environ, 'OUT_AB': str(A.OUT_AB)}).returncode
    done[0] += 1
    if rc != 0:
        fails.append(tag)
    say(f'{"完成" if rc == 0 else "失敗"} {tag}（{(time.time() - t0) / 60:.1f} 分）  進度 {done[0]}/{len(todo)}')


t0 = time.time()
with ThreadPoolExecutor(a.workers) as ex:
    list(ex.map(run, todo))
say(f'結束：{(time.time() - t0) / 60:.1f} 分鐘；失敗 {len(fails)} 個 {fails}')
print('ALL_DONE' if not fails else 'HAS_FAILURES', flush=True)
sys.exit(1 if fails else 0)
