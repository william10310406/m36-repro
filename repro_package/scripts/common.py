"""共用設定：路徑、資料載入、PD/PFA/PTA 指標、結果存檔。

路徑（預設值依 SOP 的目錄配置；可用環境變數覆寫）：
  RC        重現工作根目錄（預設：repro_package 的上一層）
  ORIG_PY   學長 Python 包（預設 $RC/original/python）
  ORIG_MAT  學長 MATLAB 包（預設 $RC/original/matlab）
  OUT_DIR   本 SOP 的所有輸出（預設 $RC/out）

所有腳本只「讀」ORIG_PY / ORIG_MAT，輸出一律寫到 OUT_DIR；save_result() 會拒絕寫進原始包。

資料載入與切分照抄 LSTM_norm_performance.py:26-201（15 段走廊錄製、每段依時間順序前 80% 訓練、後 20% 測試），
合併資料集照 sf736_corridor.py（再加 8 段會議室 SF736）。
三個指標函式逐字複製自 LSTM_norm_performance.py:257-311；metrics_fast 是同定義的向量化版本（長掃描用）。
來源：workspace/work/repro/common.py（2026-10-22 版），只改了路徑設定與存檔函式。
"""
import json
import os
from pathlib import Path

import numpy as np
from scipy.io import loadmat

PKG = Path(__file__).resolve().parents[1]
RC = Path(os.environ.get('RC', PKG.parent))
PY = Path(os.environ.get('ORIG_PY', RC / 'original' / 'python'))
MAT = Path(os.environ.get('ORIG_MAT', RC / 'original' / 'matlab'))
OUT = Path(os.environ.get('OUT_DIR', RC / 'out'))
FORMAL = MAT / '正式實驗'
IQDIR = FORMAL / 'IQ資料'

radar_sample_num = 56
feature_size = 19

CORRIDOR = ['no_one', '0_5m', '1m', '1_5m', '2m', '2_5m', '3m',
            '1_3m_1_7m', '1_5m_2_3m', '1m_1_9m', '1m_2_13m', '1m_2_95m',
            '0_85m_1_45m_2_32m', '1_32m_2_4m_2_8m', '1_3m_1_7m_2_28m']
SF736 = ['no_one', '1_86m', '2_76m', '1_24m_1_9m', '0_75m_2_86m',
         '0_53m_1_17m_2_07m', '0_7m_1_16m_2_11m', '0_7m_1_16m_1_88m_2_63m']
# 每段錄製裡人站的距離（公尺）：由檔名而來，與 正式實驗/Feature_Label.m 的 range 設定相同
RANGES_CORRIDOR = {'no_one': [], '0_5m': [0.5], '1m': [1], '1_5m': [1.5], '2m': [2], '2_5m': [2.5], '3m': [3],
                   '1_3m_1_7m': [1.3, 1.7], '1_5m_2_3m': [1.5, 2.3], '1m_1_9m': [1, 1.9], '1m_2_13m': [1, 2.13],
                   '1m_2_95m': [1, 2.95], '0_85m_1_45m_2_32m': [0.85, 1.45, 2.32],
                   '1_32m_2_4m_2_8m': [1.32, 2.4, 2.8], '1_3m_1_7m_2_28m': [1.3, 1.7, 2.28]}
RANGES_SF736 = {'no_one': [], '1_86m': [1.86], '2_76m': [2.76], '1_24m_1_9m': [1.24, 1.9],
                '0_75m_2_86m': [0.75, 2.86], '0_53m_1_17m_2_07m': [0.53, 1.17, 2.07],
                '0_7m_1_16m_2_11m': [0.7, 1.16, 2.11], '0_7m_1_16m_1_88m_2_63m': [0.7, 1.16, 1.88, 2.63]}


def load_mat(path, key=None):
    d = loadmat(str(path))
    return d[key] if key else d


def calculate_train_test_size(data, split_ratio, sample_num):
    """LSTM_norm_performance.py:88-92，逐字複製。"""
    data_size = data.shape[0]
    train_size = int((data_size / sample_num) * split_ratio) * sample_num
    test_size = data_size - train_size
    return train_size, test_size


def _recordings(dataset, data_dir=None):
    d = Path(data_dir) if data_dir else PY
    if dataset in ('corridor', 'combined'):
        for n in CORRIDOR:
            yield n, load_mat(d / f'X_{n}_R18G6_norm.mat', 'X_feature_matrix'), load_mat(d / f'y_{n}_R18G6.mat', 'y_label_matrix')
    if dataset in ('combined', 'sf736_all'):
        for n in SF736:
            yield 'SF736_' + n, load_mat(d / f'SF736_X_{n}_R18G6_norm.mat', 'X_feature_matrix'), load_mat(d / f'SF736_y_{n}_R18G6.mat', 'y_label_matrix')


def load_split(dataset, data_dir=None):
    """dataset: 'corridor'（論文第 4 章）、'combined'（第 4.4 節走廊＋會議室）、'sf736_all'（SF736.py：會議室全部當測試）。"""
    Xtr, ytr, Xte, yte, src = [], [], [], [], []
    for name, X, y in _recordings(dataset, data_dir):
        if dataset == 'sf736_all':
            tr, te = 0, X.shape[0]
        else:
            tr, te = calculate_train_test_size(X, 0.8, radar_sample_num)
        Xtr.append(X[:tr]); ytr.append(y[:tr // radar_sample_num])
        Xte.append(X[-te:]); yte.append(y[-te // radar_sample_num:])
        src += [name] * (te // radar_sample_num)
    cat = lambda a: np.concatenate(a, 0)
    return {
        'X_train': cat(Xtr).reshape(-1, radar_sample_num, feature_size).astype(np.float32),
        'y_train': cat(ytr).astype(np.float32),
        'X_test': cat(Xte).reshape(-1, radar_sample_num, feature_size).astype(np.float32),
        'y_test': cat(yte).astype(np.float32),
        'src_test': np.array(src),
    }


# ---- 指標：逐字複製自 LSTM_norm_performance.py:257-311 ----
def custom_detection_rate(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    sample_detection_rates = []
    for true_labels, pred_labels in zip(y_true, y_pred):
        true_positives = np.sum((true_labels == 1) & (pred_labels == 1))
        false_negatives = np.sum((true_labels == 1) & (pred_labels == 0))
        total_true_positives = np.sum(true_labels == 1)
        total_pred_positives = np.sum(pred_labels == 1)
        if total_true_positives == 0:
            if total_pred_positives == 0:
                sample_detection_rates.append(1.0)
            else:
                sample_detection_rates.append(0.0)
        else:
            detection_rate = true_positives / (true_positives + false_negatives)
            sample_detection_rates.append(detection_rate)
    if len(sample_detection_rates) == 0:
        return 0.0
    return np.mean(sample_detection_rates)


def custom_false_detection_rate(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    sample_false_detection_rates = []
    for true_labels, pred_labels in zip(y_true, y_pred):
        false_positives = np.sum((true_labels == 0) & (pred_labels == 1))
        true_positives = np.sum(true_labels == 1)
        if radar_sample_num - true_positives == 0:
            sample_false_detection_rates.append(0.0)
        else:
            false_detection_rate = false_positives / (radar_sample_num - true_positives)
            sample_false_detection_rates.append(false_detection_rate)
    if len(sample_false_detection_rates) == 0:
        return 0.0
    return np.mean(sample_false_detection_rates)


def custom_true_pred_rate(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    sample_true_pred_rates = []
    for true_labels, pred_labels in zip(y_true, y_pred):
        if np.array_equal(true_labels, pred_labels):
            sample_true_pred_rates.append(1)
        else:
            sample_true_pred_rates.append(0)
    if len(sample_true_pred_rates) == 0:
        return 0.0
    return np.mean(sample_true_pred_rates)


def metrics_verbatim(y_true, y_bin):
    """回傳 (PD, PFA, PTA)，0–1 之間（論文表格是乘 100 的百分比）。"""
    return (float(custom_detection_rate(y_true, y_bin)),
            float(custom_false_detection_rate(y_true, y_bin)),
            float(custom_true_pred_rate(y_true, y_bin)))


def metrics_fast(y_true, y_bin):
    """與 metrics_verbatim 同定義的向量化版本。"""
    t = np.asarray(y_true) == 1
    p = np.asarray(y_bin) == 1
    npos = t.sum(1)
    tp = (t & p).sum(1)
    fp = (~t & p).sum(1)
    ds = np.where(npos == 0, (p.sum(1) == 0).astype(float), tp / np.maximum(npos, 1))
    neg = radar_sample_num - npos
    fas = np.where(neg == 0, 0.0, fp / np.maximum(neg, 1))
    tas = (t == p).all(1)
    return float(ds.mean()), float(fas.mean()), float(tas.mean())


# ---- 輸出 ----
def _guard(path):
    p = Path(path).resolve()
    for orig in (PY.resolve(), MAT.resolve()):
        if p == orig or orig in p.parents:
            raise SystemExit(f'拒絕寫入原始包：{p}')
    return p


def out_dir(step):
    d = _guard(OUT / step)
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_result(step, res):
    """把 res 合併寫進 $OUT_DIR/<step>/result.json（同一步的多支腳本共用一個檔）。"""
    f = out_dir(step) / 'result.json'
    old = json.load(open(f)) if f.exists() else {}
    old.update(res)
    json.dump(old, open(f, 'w'), indent=1, ensure_ascii=False, default=float)
    print(f'-> {f}')


def env_info():
    import platform, sys
    info = {'python': sys.version.split()[0], 'platform': platform.platform()}
    try:
        import tensorflow as tf
        info['tensorflow'] = tf.__version__
        info['tf_gpus'] = [d.name for d in tf.config.list_physical_devices('GPU')]
    except Exception:
        pass
    return info
