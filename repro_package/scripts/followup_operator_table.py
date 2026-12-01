"""追查（2026-11-18）：比較符號（> 與 >=）× 平台，對表 5.1 三欄的影響。

不屬於 S1–S9 主流程；結果寫進 report_followup_2026-11-18.md。
評估對象（全部用走廊測試集，門檻 0.5）：
  h5            $ORIG_PY/LSTM_norm_model36_epoch150.h5（Keras，表 5.1「M36」欄）
  senior_*      $ORIG_PY 的三個 .tflite（Float32、選擇性量化、完整 Int8）
  ours_*        $OURS_DIR（預設 $OUT_DIR/s7）裡 S7 自己轉的三個 .tflite
每個模型記錄：> 與 >= 的 PD/PFA/PTA、輸出剛好等於 0.5 的個數與比例、改變判定的幀數。
TFLite 的推論方式與 s8_tflite_eval.py 相同（一次一幀）。
用法：python followup_operator_table.py <平台標籤>   → $OUT_DIR/followup/<平台標籤>.json
"""
import json
import os
import platform
import sys

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import numpy as np
import tensorflow as tf

from common import OUT as OUTROOT, PY, load_split, metrics_fast, out_dir

tag = sys.argv[1]
OUT = out_dir('followup')
OURS = os.environ.get('OURS_DIR', str(OUTROOT / 's7'))
d = load_split('corridor')
Xte, yte = d['X_test'], d['y_test']


def run_tflite(path):
    it = tf.lite.Interpreter(model_path=str(path))
    it.allocate_tensors()
    i_d, o_d = it.get_input_details()[0], it.get_output_details()[0]
    X = Xte
    if i_d['dtype'] == np.int8:
        s, z = i_d['quantization']
        X = np.clip(np.round(Xte / s + z), -128, 127).astype(np.int8)
    out = np.empty((len(X), 56), np.float32)
    for k in range(len(X)):
        it.set_tensor(i_d['index'], X[k:k + 1].astype(i_d['dtype']))
        it.invoke()
        out[k] = it.get_tensor(o_d['index'])[0]
    info = {'input_dtype': np.dtype(i_d['dtype']).name, 'output_dtype': np.dtype(o_d['dtype']).name,
            'output_quantization': [float(x) for x in o_d['quantization']]}
    if o_d['dtype'] == np.int8:
        s, z = o_d['quantization']
        out = (out.astype(np.float32) - z) * s
    return out, info


res = {'platform': platform.platform(), 'machine': platform.machine(), 'python': sys.version.split()[0],
       'tensorflow': tf.__version__, 'numpy': np.__version__, 'test_frames': int(len(Xte)),
       'outputs_total': int(Xte.shape[0] * 56), 'models': {}}

model = tf.keras.models.load_model(str(PY / 'LSTM_norm_model36_epoch150.h5'))
preds = {'h5': (model.predict(Xte, verbose=0).astype(np.float32), {'input_dtype': 'float32', 'output_dtype': 'float32'})}
files = {'senior_float32': PY / 'LSTM_norm_model36_epoch150.tflite',
         'senior_selective': PY / 'LSTM_norm_model36_epoch150_selective_quantized_model.tflite',
         'senior_int8_full': PY / 'LSTM_norm_model36_epoch150_quant.tflite',
         'ours_float32': f'{OURS}/M36_float32.tflite',
         'ours_selective': f'{OURS}/M36_selective_int8.tflite',
         'ours_int8_full': f'{OURS}/M36_int8_full.tflite'}
for k, f in files.items():
    preds[k] = run_tflite(f)

for k, (yp, info) in preds.items():
    r = dict(info)
    for name, op in (('gt', np.greater), ('ge', np.greater_equal)):
        v = metrics_fast(yte, op(yp, 0.5).astype(int))
        r[f'{name}_PD'], r[f'{name}_PFA'], r[f'{name}_PTA'] = (100 * float(x) for x in v)
    eq = yp == np.float32(0.5)
    r['eq0.5_count'] = int(eq.sum())
    r['eq0.5_frac'] = float(eq.mean())
    r['eq0.5_label1'] = int((eq & (yte == 1)).sum())
    r['eq0.5_label0'] = int((eq & (yte == 0)).sum())
    r['frames_with_eq0.5'] = int(eq.any(1).sum())
    r['distinct_output_values'] = int(np.unique(yp).size)
    res['models'][k] = r
    print(k, {a: b for a, b in r.items() if a.startswith(('gt', 'ge', 'eq', 'frames', 'distinct'))}, flush=True)

with open(OUT / f'{tag}.json', 'w') as fh:
    json.dump(res, fh, indent=1, ensure_ascii=False)
print('->', OUT / f'{tag}.json')
