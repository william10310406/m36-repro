"""S7：把 M36 的 .h5 轉成 SavedModel → TFLite（Float32、完整 Int8、選擇性量化 Int8）。

取代：ConvertModel_norm.py:213-322（原檔會覆寫學長的 SavedModel 資料夾、兩個 .csv 和選擇性量化 .tflite，所以不直接執行；
      Float32 與完整 Int8 的存檔行在原檔是註解，這裡照註解內容做）。設定與原檔逐行相同：
  - SavedModel：tf.function + 固定輸入 [1, 56, 19]（:215-220）
  - Float32：TFLiteConverter.from_saved_model，不加任何選項（:222-226）
  - 完整 Int8：Optimize.DEFAULT、TFLITE_BUILTINS_INT8、輸入輸出 int8、代表資料集 = 全部 11,527 筆訓練幀、batch 1（:228-247）
  - 選擇性量化：QuantizationDebugger 先跑一次，把 rmse/scale > 0.7 的層排除，再跑一次，取 get_nondebug_quantized_model()（:253-322）
輸入：$ORIG_PY/LSTM_norm_model36_epoch150.h5；訓練集（common.load_split('corridor')）
對照：$ORIG_PY/LSTM_norm_model36_epoch150.tflite、…_quant.tflite、…_selective_quantized_model.tflite、
      LSTM_norm_model36_epoch150.csv、LSTM_norm_model36_epoch150_select_quan.csv
輸出：$OUT_DIR/s7/ 底下的 SavedModel 資料夾、三個 .tflite、兩個 .csv、result.json
時間：選擇性量化要逐筆跑 11,527 幀兩次，約 10–20 分鐘，請用 nohup 在背景跑（見 SOP）。
"""
import os

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import time

import numpy as np
import pandas as pd
import tensorflow as tf

from common import PY, env_info, load_split, out_dir, save_result

OUT = out_dir('s7')
radar_sample_num, feature_size = 56, 19
X_rnn_training_set = load_split('corridor')['X_train']
X_rnn_training_sample_size = X_rnn_training_set.shape[0]
res = {'s7.env': env_info(), 's7.n_representative': int(X_rnn_training_sample_size)}

model = tf.keras.models.load_model(str(PY / 'LSTM_norm_model36_epoch150.h5'))
run_model = tf.function(lambda x: model(x))
concrete_func = run_model.get_concrete_function(tf.TensorSpec([1, radar_sample_num, feature_size], tf.float32))
MODEL_DIR = str(OUT / 'LSTM_norm_model36_epoch150_TFL')
model.save(MODEL_DIR, save_format='tf', signatures=concrete_func)

# Float32
converter = tf.lite.TFLiteConverter.from_saved_model(MODEL_DIR)
open(OUT / 'M36_float32.tflite', 'wb').write(converter.convert())

# 完整 Int8
converter = tf.lite.TFLiteConverter.from_saved_model(MODEL_DIR)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8


def representative_data_gen():
    for input_value in tf.data.Dataset.from_tensor_slices(X_rnn_training_set).batch(1).take(X_rnn_training_sample_size):
        yield [input_value]


converter.representative_dataset = representative_data_gen
open(OUT / 'M36_int8_full.tflite', 'wb').write(converter.convert())


# 選擇性量化（ConvertModel_norm.py:253-322 的 debugger_tflite()，去掉畫圖）
def layer_stats_of(csv_path):
    s = pd.read_csv(csv_path)
    s['range'] = 255.0 * s['scale']
    s['rmse/scale'] = s.apply(lambda row: np.sqrt(row['mean_squared_error']) / row['scale'], axis=1)
    return s


t0 = time.time()
debugger = tf.lite.experimental.QuantizationDebugger(converter=converter, debug_dataset=representative_data_gen)
debugger.run()
f1 = OUT / 'LSTM_norm_model36_epoch150.csv'
with open(f1, 'w') as f:
    debugger.layer_statistics_dump(f)
ls = layer_stats_of(f1)
suspected_layers = list(ls[ls['rmse/scale'] > 0.7]['tensor_name'])
debug_options = tf.lite.experimental.QuantizationDebugOptions(denylisted_nodes=suspected_layers)
debugger = tf.lite.experimental.QuantizationDebugger(converter=converter, debug_dataset=representative_data_gen,
                                                     debug_options=debug_options)
debugger.run()
f2 = OUT / 'LSTM_norm_model36_epoch150_select_quan.csv'
with open(f2, 'w') as f:
    debugger.layer_statistics_dump(f)
open(OUT / 'M36_selective_int8.tflite', 'wb').write(debugger.get_nondebug_quantized_model())
res['s7.selective_minutes'] = (time.time() - t0) / 60

# 和學長的檔比較
ref1 = layer_stats_of(PY / 'LSTM_norm_model36_epoch150.csv')
res['s7.debug_csv_rows'] = len(ls)
res['s7.debug_csv_rows_senior'] = len(ref1)
res['s7.suspected_layers'] = suspected_layers
res['s7.suspected_layers_senior'] = list(ref1[ref1['rmse/scale'] > 0.7]['tensor_name'])
res['s7.select_csv_rows'] = len(pd.read_csv(f2))
res['s7.select_csv_rows_senior'] = len(pd.read_csv(PY / 'LSTM_norm_model36_epoch150_select_quan.csv'))
for tag, ours, senior in (('float32', 'M36_float32.tflite', 'LSTM_norm_model36_epoch150.tflite'),
                          ('int8_full', 'M36_int8_full.tflite', 'LSTM_norm_model36_epoch150_quant.tflite'),
                          ('selective', 'M36_selective_int8.tflite', 'LSTM_norm_model36_epoch150_selective_quantized_model.tflite')):
    res[f's7.{tag}_bytes'] = (OUT / ours).stat().st_size
    res[f's7.{tag}_bytes_senior'] = (PY / senior).stat().st_size
for k, v in res.items():
    print(f'{k}: {v}')
save_result('s7', res)
