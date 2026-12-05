"""FindTarget.m / Feature_Label.m Python port, copied verbatim from workspace/work/verify_matlab/v1_labels.py:10-38
(report_5: bit-identical to the existing X_*_R18G6_norm.mat / y_*_R18G6.mat). Functions only, no side effects."""
import numpy as np
def matlab_round(x): return np.floor(x + 0.5)  # MATLAB round: half away from zero (x>0)
def findpeaks(v):
    """MATLAB findpeaks default: strict local maxima, endpoints excluded, flat peak -> lowest index."""
    pk = []; n = len(v); i = 1
    while i < n - 1:
        if v[i] > v[i-1]:
            j = i
            while j + 1 < n and v[j+1] == v[i]: j += 1
            if j + 1 < n and v[j+1] < v[i]: pk.append(i)
            i = j + 1
        else: i += 1
    return pk
def find_target(data, rng, W=18, G=6):
    d = (data - data.min()) / (data.max() - data.min())
    X = np.zeros((56, W+1)); 
    for i in range(1, 57):
        lag = [d[k-1] if k >= 1 else 0 for k in range(i - W//2 - G//2, i - G//2)]
        lead = [d[k-1] if k <= 56 else 0 for k in range(i + G//2 + 1, i + G//2 + W//2 + 1)]
        X[i-1] = lag + [d[i-1]] + lead
    y = np.zeros(56); status = []
    for r in rng:
        t = int(matlab_round(r / 0.0833)) + 1
        roi = np.arange(t-3, t+4)               # 1-based
        pk = findpeaks(d[roi-1])
        if not pk: status.append('nopeak'); continue
        best = max(pk, key=lambda p: (d[roi[p]-1], -p))  # max(peak_value): first max
        idx = roi[best]; status.append('dup' if y[idx-1] == 1 else 'ok'); y[idx-1] = 1
    return X, y, status
def power(iq): iq = iq.astype(float); return np.sqrt(iq[0::2]**2 + iq[1::2]**2)**2
