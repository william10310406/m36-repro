"""S8：在電腦上用 TFLite 直譯器評估 .tflite 模型（論文表 5.1），並重新產生給 MCU 的測試輸入 test_sample500_norm.c。

取代：LSTM_model_tflite_norm.py:267-365（Inference_tflite／Inference_tflite_quan，一次推論一幀，門檻比較用 >，:335-336）
      與 LSTM_norm_performance.py:477-488 的註解區塊（寫出 test_sample500_norm.c）。原檔只印在螢幕上，這裡寫成 json。
評估對象：學長的三個 .tflite（$ORIG_PY）＋ S7 自己轉出的三個（$OUT_DIR/s7）。
  - 論文表 5.1 的「TFL M36 (Int8)」= 選擇性量化檔（大小 51.52 kB 只對得上這個檔，見 SOP S8 說明）
  - int8 輸入的量化：用正確的「先四捨五入、裁到 −128..127、再轉 int8」；另附原檔寫法（先轉 int8 再四捨五入）的結果
輸出：$OUT_DIR/s8/test_sample500_norm.c、result.json
"""
import os

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import numpy as np
import tensorflow as tf

from common import OUT as OUTROOT, PY, load_split, metrics_fast, out_dir, save_result

OUT = out_dir('s8')
d = load_split('corridor')
Xte, yte = d['X_test'], d['y_test']
y_keras = np.load(OUTROOT / 's6' / 'y_pred_m36.npy')


def run_tflite(path, verbatim_quant=False):
    it = tf.lite.Interpreter(model_path=str(path))
    it.allocate_tensors()
    i_d, o_d = it.get_input_details()[0], it.get_output_details()[0]
    X = Xte
    if i_d['dtype'] == np.int8:
        s, z = i_d['quantization']
        if verbatim_quant:   # LSTM_model_tflite_norm.py:301-302 的寫法
            X = np.round(np.int8(Xte / s + z)).astype(np.int8)
        else:
            X = np.clip(np.round(Xte / s + z), -128, 127).astype(np.int8)
    out = np.empty((len(X), 56), np.float32)
    for k in range(len(X)):
        it.set_tensor(i_d['index'], X[k:k + 1].astype(i_d['dtype']))
        it.invoke()
        out[k] = it.get_tensor(o_d['index'])[0]
    if o_d['dtype'] == np.int8:
        s, z = o_d['quantization']
        out = (out.astype(np.float32) - z) * s
    return out, np.dtype(i_d['dtype']).name


res = {'s8.tf_version': tf.__version__}
files = {'senior_float32': PY / 'LSTM_norm_model36_epoch150.tflite',
         'senior_selective': PY / 'LSTM_norm_model36_epoch150_selective_quantized_model.tflite',
         'senior_int8_full': PY / 'LSTM_norm_model36_epoch150_quant.tflite',
         'ours_float32': OUTROOT / 's7' / 'M36_float32.tflite',
         'ours_selective': OUTROOT / 's7' / 'M36_selective_int8.tflite',
         'ours_int8_full': OUTROOT / 's7' / 'M36_int8_full.tflite'}
preds = {}
for tag, f in files.items():
    if not f.exists():
        print('缺檔（S7 沒跑完？）：', f); continue
    yp, idt = run_tflite(f)
    preds[tag] = yp
    res[f's8.{tag}.bytes'] = f.stat().st_size
    res[f's8.{tag}.input_dtype'] = idt
    res[f's8.{tag}.MAE_vs_keras'] = float(np.abs(yp - y_keras).mean())
    for name, op in (('gt', np.greater), ('ge', np.greater_equal)):
        v = metrics_fast(yte, op(yp, 0.5).astype(int))
        res[f's8.{tag}.{name}0.5_PD_pct'], res[f's8.{tag}.{name}0.5_PFA_pct'], res[f's8.{tag}.{name}0.5_PTA_pct'] = (100 * x for x in v)
    if idt == 'int8':
        yv, _ = run_tflite(f, verbatim_quant=True)
        v = metrics_fast(yte, (yv > 0.5).astype(int))
        res[f's8.{tag}.verbatim_quant_gt0.5_PD_pct'] = 100 * v[0]
    print(tag, {k.split('.', 2)[2]: v for k, v in res.items() if k.startswith(f's8.{tag}.')}, flush=True)
for kind in ('float32', 'selective', 'int8_full'):
    a, b = preds.get(f'ours_{kind}'), preds.get(f'senior_{kind}')
    if a is not None and b is not None:
        res[f's8.{kind}.ours_vs_senior_maxabsdiff'] = float(np.abs(a - b).max())
        res[f's8.{kind}.ours_vs_senior_binary_gt0.5_equal_frac'] = float(((a > 0.5) == (b > 0.5)).mean())

# test_sample500_norm.c（LSTM_norm_performance.py:477-488 的註解區塊，照原樣寫出）
sample = Xte[500]
with open(OUT / 'test_sample500_norm.c', 'w') as f:
    f.write('float test_sample500[56][19] = {\n')
    for i in range(sample.shape[0]):
        f.write('    {')
        f.write(', '.join(f'{x:.6f}' for x in sample[i]))
        f.write('},\n' if i < sample.shape[0] - 1 else '}\n')
    f.write('};\n')
ours = open(OUT / 'test_sample500_norm.c').read()
senior = open(PY / 'test_sample500_norm.c').read()
res['s8.c_file_identical_text'] = ours == senior
res['s8.c_file_identical_ignoring_whitespace'] = ''.join(ours.split()) == ''.join(senior.split())
num = lambda s: np.array([float(t) for t in s.split('{', 1)[1].replace('{', ' ').replace('}', ' ').replace(',', ' ').replace(';', ' ').split()])
res['s8.c_file_maxabsdiff'] = float(np.abs(num(ours) - num(senior)).max())
for k, v in res.items():
    print(f'{k}: {v}')
save_result('s8', res)
