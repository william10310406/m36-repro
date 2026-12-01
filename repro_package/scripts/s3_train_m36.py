"""S3：重新訓練論文最終模型 M36（只訓練這一個），並在走廊測試集上以門檻 0.5 評估。

取代：LSTM_norm.py 的 LSTM_model_training()（原檔會一次訓練 36 個模型、並覆寫學長的 .h5，所以不直接執行）。
模型：create_model(2, 10, 2, 50)，逐字複製自 LSTM_norm.py:259-286（網格第 36 組，LSTM_norm.py:338-349）。
超參數：Adam、學習率 0.001、BCE、150 epochs、batch 32（論文表 4.3，p.73；與 LSTM_norm.py:281-284、:346 相同）。
資料：$ORIG_PY 的 15 個 X_*_R18G6_norm.mat ＋ y_*_R18G6.mat，每段依時間順序前 80% 訓練（11,527 幀）。
在 CPU 上跑（約 25 分鐘）；種子固定（--seed，預設 0）。
輸入：$ORIG_PY/X_*_R18G6_norm.mat、y_*_R18G6.mat、training_loss.xlsx（只拿來畫對照圖）
輸出：$OUT_DIR/s3/M36_retrained_seed<N>.h5、loss_history.csv、loss_curve.png、result.json
用法：python s3_train_m36.py [--seed 0] [--epochs 150]
"""
import argparse
import os
import random
import sys
import time

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

ap = argparse.ArgumentParser()
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--epochs', type=int, default=150)
ap.add_argument('--threads', default='10,2', help='intra,inter；A100 容器的 CPU 上限是 10 顆')
args = ap.parse_args()

import numpy as np
import pandas as pd
import tensorflow as tf

intra, inter = (int(x) for x in args.threads.split(','))
tf.config.threading.set_intra_op_parallelism_threads(intra)
tf.config.threading.set_inter_op_parallelism_threads(inter)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from common import PY, env_info, load_split, metrics_verbatim, out_dir, save_result

radar_sample_num, feature_size, output_size = 56, 19, 56
OUT = out_dir('s3')
model_path = OUT / f'M36_retrained_seed{args.seed}.h5'
if model_path.exists():
    sys.exit(f'{model_path} 已存在；要重跑請先把舊的 out/s3 改名或刪除')


# ---- LSTM_norm.py:259-286，逐字複製 ----
def create_model(LSTM_layer, LSTM_unit, hidden_layer, hidden_size):
    model = tf.keras.Sequential()
    for layer in range(LSTM_layer):
        if layer == 0:
            model.add(tf.keras.layers.LSTM(units=LSTM_unit, return_sequences=True, input_shape=(radar_sample_num, feature_size)))
            model.add(tf.keras.layers.BatchNormalization())
            model.add(tf.keras.layers.Activation('tanh'))
            model.add(tf.keras.layers.Dropout(0.2))
        else:
            model.add(tf.keras.layers.LSTM(units=LSTM_unit, return_sequences=True))
            model.add(tf.keras.layers.BatchNormalization())
            model.add(tf.keras.layers.Activation('tanh'))
            model.add(tf.keras.layers.Dropout(0.2))
    model.add(tf.keras.layers.Flatten())
    # model.add(tf.keras.layers.BatchNormalization())
    for layer in range(hidden_layer):
        model.add(tf.keras.layers.Dense(hidden_size))
        model.add(tf.keras.layers.BatchNormalization())
        model.add(tf.keras.layers.Activation('tanh'))
        model.add(tf.keras.layers.Dropout(0.2))

    model.add(tf.keras.layers.Dense(output_size, activation=tf.nn.sigmoid))

    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                  loss=tf.losses.binary_crossentropy,
                  metrics=['Accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall(), tf.keras.metrics.AUC(multi_label=True)]
                  )
    return model


class EpochLog(tf.keras.callbacks.Callback):
    def on_epoch_begin(self, epoch, logs=None):
        self.t0 = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        print(f'epoch {epoch + 1}/{self.params["epochs"]}: {time.perf_counter() - self.t0:.1f} s  loss={logs["loss"]:.6f}', flush=True)


random.seed(args.seed); np.random.seed(args.seed); tf.random.set_seed(args.seed)
print('env:', env_info(), '| threads', intra, inter, flush=True)
d = load_split('corridor')
print('train', d['X_train'].shape, 'test', d['X_test'].shape, flush=True)

model = create_model(2, 10, 2, 50)
t0 = time.perf_counter()
hist = model.fit(d['X_train'], d['y_train'], epochs=args.epochs, batch_size=32, verbose=0, callbacks=[EpochLog()])
train_s = time.perf_counter() - t0
model.save(str(model_path))
print('saved', model_path, flush=True)

test_loss = float(model.evaluate(d['X_test'], d['y_test'], verbose=0)[0])
yp = model.predict(d['X_test'], verbose=0)
np.save(OUT / f'y_pred_seed{args.seed}.npy', yp)
pd_, pfa, pta = metrics_verbatim(d['y_test'], (yp >= 0.5).astype(int))
loss = [float(x) for x in hist.history['loss']]
pd.DataFrame({'epoch': np.arange(1, len(loss) + 1), 'loss': loss}).to_csv(OUT / 'loss_history.csv', index=False)

ref = pd.read_excel(PY / 'training_loss.xlsx')['loss'].values
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(np.arange(1, len(loss) + 1), loss, label=f'this run (seed {args.seed}, M36 2-layer)')
ax.plot(np.arange(1, len(ref) + 1), ref, '--', label='training_loss.xlsx (senior; 3-layer run in LSTM_norm.py)')
ax.set(xlabel='Epoch', ylabel='Training loss (BCE)', title='S3: training loss (cf. thesis Fig 4.8)')
ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(OUT / 'loss_curve.png', dpi=120)

res = {
    's3.seed': args.seed, 's3.epochs': args.epochs, 's3.train_minutes': train_s / 60,
    's3.n_train': int(d['X_train'].shape[0]), 's3.n_test': int(d['X_test'].shape[0]),
    's3.params': int(model.count_params()),
    's3.test_loss_pct': 100 * test_loss,
    's3.PD_pct': 100 * pd_, 's3.PFA_pct': 100 * pfa, 's3.PTA_pct': 100 * pta,
    's3.loss_epoch1': loss[0], 's3.loss_last': loss[-1],
    's3.env': env_info(),
}
print(res, flush=True)
save_result('s3', res)
