"""用學長的切法訓練一個消融變體：每段走廊錄製前 80% 幀訓練、後 20% 測試（LSTM_norm.py:87-91，k = int(幀數 × 0.8)）。
訓練設定照學長：Adam 0.001、批次 32、固定 150 輪、沒有驗證集、沒有早停（學長沒有驗證集，M36 是看測試集挑的）。
其他（特徵、網路、種子、執行緒、確定性）和 ab_train.py 相同。A1 的縮放參數只用前 80% 算。
輸出：$OUT_AB/<變體>/runs/O/f0_s<種子>_w1/：model.h5、pred_test.npy、pred_sf736.npy、y_*、src_*、history.json、manifest.json、DONE
用法：python ab_train_orig.py --variant base --seed 1 [--threads 3] [--epochs 150]
"""
import argparse
import os
import sys
import time

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
ap = argparse.ArgumentParser()
ap.add_argument('--variant', required=True)
ap.add_argument('--seed', type=int, required=True)
ap.add_argument('--epochs', type=int, default=150)
ap.add_argument('--threads', type=int, default=3)
args = ap.parse_args()

HERE = os.path.dirname(os.path.abspath(__file__))
import numpy as np
import tensorflow as tf

tf.config.threading.set_intra_op_parallelism_threads(args.threads)
tf.config.threading.set_inter_op_parallelism_threads(1)
sys.path.insert(0, HERE)
import ab_common as A
C = A.C

cfg = A.VARIANTS[args.variant]
feat, arch = cfg['feat'], cfg['arch']
run = A.OUT_AB / args.variant / 'runs' / 'O' / f'f0_s{args.seed}_w1'
if (run / 'DONE').exists():
    print('已完成，略過：', run); sys.exit(0)
run.mkdir(parents=True, exist_ok=True)
tf.keras.utils.set_random_seed(args.seed)
tf.config.experimental.enable_op_determinism()


def norm_stats_80(feat):
    if feat['norm'] == 'frame':
        return None
    P = np.concatenate([A.recording(n)['P'][:int(len(A.recording(n)['P']) * 0.8)] for n in C.CORRIDOR])
    if feat['norm'] == 'global_minmax':
        return dict(mn=float(P.min()), mx=float(P.max()))
    L = np.log10(P + 1)
    return dict(mu=float(L.mean()), sd=float(L.std()))


def part(names, which, stats):
    Xs, ytr, yev, src = [], [], [], []
    for n in names:
        r = A.recording(n); k = int(len(r['P']) * 0.8)
        s = {'train': slice(0, k), 'test': slice(k, None), 'all': slice(None)}[which]
        X = A.features(A.transform(r['P'], feat, stats), feat)[s]          # 先對整段算特徵（K 幀串接要看前幾幀），再切
        Xs.append(X.astype(np.float32)); ytr.append(r[f'y_{feat["label"]}'][s]); yev.append(r['y_roi3'][s]); src += [n] * len(X)
    return (np.concatenate(Xs), np.concatenate(ytr).astype(np.float32), np.concatenate(yev).astype(np.float32), np.array(src))


stats = norm_stats_80(feat)
D = {'train': part(C.CORRIDOR, 'train', stats), 'test': part(C.CORRIDOR, 'test', stats), 'sf736': part(C.SF736, 'all', stats)}
Xtr, ytr = D['train'][0], D['train'][1]
assert np.isfinite(Xtr).all()
print({k: len(v[0]) for k, v in D.items()}, flush=True)      # 學長：訓練 11527、測試 2892
model = A.build_model(arch, A.n_features(feat), loss=C.weighted_bce(1.0))


class EpochLog(tf.keras.callbacks.Callback):
    def on_epoch_begin(self, epoch, logs=None):
        self.t0 = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        print(f'epoch {epoch + 1}: {time.perf_counter() - self.t0:.1f}s loss={logs["loss"]:.5f}', flush=True)


t0 = time.time()
h = model.fit(Xtr, ytr, epochs=args.epochs, batch_size=32, verbose=0, callbacks=[EpochLog()])
train_s = time.time() - t0
plain = A.build_model(arch, A.n_features(feat)); plain.set_weights(model.get_weights())
plain.save(run / 'model.h5', include_optimizer=False)
for k in ('test', 'sf736'):
    X, _, yev, s = D[k]
    np.save(run / f'pred_{k}.npy', model.predict(X, verbose=0, batch_size=256).astype(np.float32))
    np.save(run / f'y_{k}.npy', yev.astype(np.uint8)); np.save(run / f'src_{k}.npy', s)
C.dump_json({k: [float(x) for x in v] for k, v in h.history.items()}, run / 'history.json')
C.dump_json({'split': 'senior 80/20 within each corridor recording', 'variant': args.variant, 'variant_cfg': cfg, 'norm_stats': stats,
             'seed': args.seed, 'epochs': args.epochs, 'early_stopping': None, 'train_seconds': round(train_s, 1), 'threads': args.threads,
             'params': int(model.count_params()), 'frames': {k: int(len(v[0])) for k, v in D.items()}, 'env': C.env_info()}, run / 'manifest.json')
(run / 'DONE').write_text('ok\n')
print(f'完成 {args.variant} s{args.seed}：{train_s / 60:.1f} 分鐘', flush=True)
