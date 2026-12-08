"""訓練一個消融變體的模型（某一折、某個種子）。流程和 retrain_package/scripts/rt_train.py 相同，只差在：
  1. 特徵／訓練標籤由 ab_common 依變體設定產生（'base' 和學長的 .mat 逐位元相同）；
  2. 網路由 ab_common.build_model 依變體建立（'base' 直接用學長的 create_model）；
  3. 早停的目標格、存檔的 y_*.npy 一律用學長原本的標籤（評估標準不隨變體改變）。
輸出：$OUT_AB/<變體>/runs/B/f<折>_s<種子>_w1/（和 rt_train 同格式，所以 rt_eval.py 可以直接拿 OUT_RT=$OUT_AB/<變體> 來評估）
用法：python ab_train.py --variant base --fold 0 --seed 1 [--threads 3] [--epochs 150] [--patience 20]
"""
import argparse
import os
import sys
import time

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

ap = argparse.ArgumentParser()
ap.add_argument('--variant', required=True)
ap.add_argument('--fold', type=int, required=True)
ap.add_argument('--seed', type=int, required=True)
ap.add_argument('--epochs', type=int, default=150)
ap.add_argument('--patience', type=int, default=20)
ap.add_argument('--threads', type=int, default=3)
args = ap.parse_args()

HERE = os.path.dirname(os.path.abspath(__file__))
_rc = os.environ.get('RC')
_out_ab = os.environ.get('OUT_AB') or os.path.join(_rc or os.path.dirname(os.path.dirname(HERE)), 'out_ablation')
os.environ['OUT_AB'] = _out_ab
os.environ['OUT_RT'] = os.path.join(_out_ab, args.variant)     # 每個變體自己的 OUT_RT → rt_eval 可直接用

import numpy as np
import tensorflow as tf

tf.config.threading.set_intra_op_parallelism_threads(args.threads)
tf.config.threading.set_inter_op_parallelism_threads(1)
sys.path.insert(0, HERE)
import ab_common as A
C = A.C

cfg = A.VARIANTS[args.variant]
feat, arch = cfg['feat'], cfg['arch']
POS_W = 1.0
run = C.run_dir('B', args.fold, args.seed, POS_W)
if (run / 'DONE').exists():
    print('已完成，略過：', run); sys.exit(0)
run.mkdir(parents=True, exist_ok=True)

tf.keras.utils.set_random_seed(args.seed)
tf.config.experimental.enable_op_determinism()

sp = C.fold_split(args.fold)
stats = A.norm_stats(feat, sp['train'])
D = {k: A.assemble(v, feat, stats) for k, v in sp.items()}
D['sf736'] = A.assemble(C.SF736, feat, stats)
Xtr, ytr, _, _ = D['train']; Xva, _, yva_eval, src_va = D['val']
assert np.isfinite(Xtr).all() and np.isfinite(Xva).all()

n_feat = A.n_features(feat)
model = A.build_model(arch, n_feat, loss=C.weighted_bce(POS_W))


class EpochLog(tf.keras.callbacks.Callback):
    def on_epoch_begin(self, epoch, logs=None):
        self.t0 = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        print(f'epoch {epoch + 1}: {time.perf_counter() - self.t0:.1f}s loss={logs["loss"]:.5f} val_loss={logs["val_loss"]:.5f} val_PD@PFA1%={logs["val_pd1"]:.4f}', flush=True)


# 早停：驗證集 PD @ 實際 PFA 1%（規則 a），目標格用學長原本的標籤（rt_train.py 相同邏輯）
yva_tg = C.build_targets(yva_eval, C.nominal_bins(src_va))
tmask = np.zeros(yva_eval.shape, bool)
for i, t in enumerate(yva_tg):
    tmask[i, t] = True


class ValPD(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        p = self.model.predict(Xva, verbose=0, batch_size=512)
        thr = np.quantile(p[~tmask], 0.99)
        logs['val_pd1'] = float((p[tmask] >= thr).mean())


es = tf.keras.callbacks.EarlyStopping(monitor='val_pd1', mode='max', patience=args.patience, restore_best_weights=True)
t0 = time.time()
# validation_data 的 y 用「訓練標籤」：val_loss 只是顯示用（早停看 val_pd1），和 rt_train 一樣
h = model.fit(Xtr, ytr, epochs=args.epochs, batch_size=32, verbose=0, validation_data=(Xva, D['val'][1]),
              callbacks=[ValPD(), es, EpochLog()])
train_s = time.time() - t0
hist = {k: [float(x) for x in v] for k, v in h.history.items()}
best_epoch = int(np.argmax(hist['val_pd1'])) + 1

plain = A.build_model(arch, n_feat)
plain.set_weights(model.get_weights())
plain.save(run / 'model.h5', include_optimizer=False)

for k in ('val', 'test', 'sf736'):
    X, _, yev, s = D[k]
    np.save(run / f'pred_{k}.npy', model.predict(X, verbose=0, batch_size=256).astype(np.float32))
    np.save(run / f'y_{k}.npy', yev.astype(np.uint8))
    np.save(run / f'src_{k}.npy', s)
C.dump_json(hist, run / 'history.json')
C.dump_json({
    'stage': 'B', 'variant': args.variant, 'variant_cfg': cfg, 'norm_stats': stats,
    'fold': args.fold, 'seed': args.seed, 'pos_weight': POS_W,
    'epochs_max': args.epochs, 'patience': args.patience, 'epochs_run': len(hist['loss']), 'best_epoch': best_epoch,
    'best_val_pd1': float(max(hist['val_pd1'])), 'early_stop_monitor': 'val_pd1 (PD @ actual PFA 1%, rule a, validation set, original labels)',
    'train_seconds': round(train_s, 1), 'threads': args.threads,
    'params': int(model.count_params()), 'n_features': n_feat, 'train_positive_cell_fraction': float(ytr.mean()),
    'recordings': sp, 'frames': {k: int(len(v[0])) for k, v in D.items()}, 'env': C.env_info(),
}, run / 'manifest.json')
(run / 'DONE').write_text('ok\n')
print(f'完成 {args.variant} {run.name}：{len(hist["loss"])} epochs，最好的是第 {best_epoch} 個，{train_s / 60:.1f} 分鐘，參數 {model.count_params()}', flush=True)
