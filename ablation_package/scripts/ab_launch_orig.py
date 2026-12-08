"""排學長切法的訓練（ab_train_orig.py）：--variants 逗號分隔 --seeds 1-5 --workers 15 --threads 3。有 DONE 的自動略過。
log：$OUT_AB/logs/origsplit/<變體>_s<種子>.log、launch.log"""
import argparse, itertools, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ab_common as A
ap = argparse.ArgumentParser()
ap.add_argument('--variants', required=True); ap.add_argument('--seeds', default='1-5')
ap.add_argument('--workers', type=int, default=15); ap.add_argument('--threads', type=int, default=3)
a = ap.parse_args()
for n in A.C.CORRIDOR + A.C.SF736:
    A.recording(n)
jobs = [j for j in itertools.product(a.variants.split(','), A.C.parse_list(a.seeds))
        if not (A.OUT_AB / j[0] / 'runs' / 'O' / f'f0_s{j[1]}_w1' / 'DONE').exists()]
logdir = A.OUT_AB / 'logs' / 'origsplit'; logdir.mkdir(parents=True, exist_ok=True)
L = open(logdir / 'launch.log', 'a'); done = [0]; fails = []
def say(m):
    m = f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] {m}'; print(m, flush=True); L.write(m + '\n'); L.flush()
def run(j):
    v, s = j; t0 = time.time()
    with open(logdir / f'{v}_s{s}.log', 'w') as lf:
        rc = subprocess.run([sys.executable, str(HERE / 'ab_train_orig.py'), '--variant', v, '--seed', str(s), '--threads', str(a.threads)],
                            stdout=lf, stderr=subprocess.STDOUT).returncode
    done[0] += 1
    if rc: fails.append(f'{v}_s{s}')
    say(f'{"完成" if rc == 0 else "失敗"} {v}_s{s}（{(time.time() - t0) / 60:.1f} 分）進度 {done[0]}/{len(jobs)}')
say(f'這次要跑 {len(jobs)} 個；同時 {a.workers} 個 × {a.threads} 執行緒')
t0 = time.time()
with ThreadPoolExecutor(a.workers) as ex:
    list(ex.map(run, jobs))
say(f'結束：{(time.time() - t0) / 60:.1f} 分鐘；失敗 {fails}')
print('ALL_DONE' if not fails else 'HAS_FAILURES')
