"""傳統 CFAR（CA／GOCA／OS）的 Python 版，對應 MATLAB phased.CFARDetector 的用法（正式實驗/cfar_prob_th.m:31-48）。

設定（照 cfar_prob_th.m）：參考格 18（左右各 9）；CA、GOCA 保護格 6（左右各 3）；
OS 保護格 0（cfar_prob_th.m:46 寫的是 'NumGuardCells', 0，不是論文寫的 6）、rank = round(3*18/4) = 14。
邊界格：一側參考格不夠時，從另一側補足到 18 格（與 MATLAB 輸出比對過，見 S5）。
門檻 = 比例因子 α(PFA) × 參考格統計量：
  CA  ：α = N (PFA^(-1/N) − 1)，統計量 = 參考格平均
  GOCA：α 由 Gandhi–Kassam 公式反解，統計量 = max(左側平均, 右側平均)
  OS  ：α 由 Rohling 公式 Π_{i<k} (N−i)/(N−i+α) = PFA 反解，統計量 = 參考格第 k 小的值
來源：workspace/work/verify_matlab/cfar_py.py（window、OS/CA 因子）與 workspace/work/t2_cfar/cfar_curves.py（GOCA 因子、向量化統計量）。
"""
from math import comb

import numpy as np
from scipy.optimize import brentq

NTR, OS_RANK = 18, 14
GUARD = {'CA': 6, 'GOCA': 6, 'OS': 0}


def window(i, n=56, Ntr=18, G=0):
    g = G // 2
    L = [k for k in range(i - Ntr // 2 - g, i - g) if k >= 0]
    R = [k for k in range(i + g + 1, i + g + Ntr // 2 + 1) if k < n]
    need = Ntr - len(L) - len(R)
    if len(L) < Ntr // 2:
        R += [k for k in range(i + g + Ntr // 2 + 1, i + g + Ntr // 2 + 1 + need) if k < n]
    elif len(R) < Ntr // 2:
        L = [k for k in range(i - Ntr // 2 - g - need, i - Ntr // 2 - g) if k >= 0] + L
    return L, R


def ca_alpha(p, n=NTR):
    return n * (p ** (-1 / n) - 1)


def goca_alpha(p, n=NTR // 2):
    f = lambda T: 2 * ((1 + T / n) ** -n - (2 + T / n) ** -n * sum(comb(n - 1 + k, k) * (2 + T / n) ** -k for k in range(n))) - p
    return brentq(f, 1e-12, 1e9)


def os_alpha(p, n=NTR, k=OS_RANK):
    return brentq(lambda T: np.prod([(n - i) / (n - i + T) for i in range(k)]) - p, 1e-12, 1e12)


ALPHA = {'CA': ca_alpha, 'GOCA': goca_alpha, 'OS': os_alpha}


def stats(P, kind, G=None):
    """P: (幀數, 56) 功率。回傳同形狀的參考格統計量（門檻 = α × 統計量）。"""
    G = GUARD[kind] if G is None else G
    S = np.empty_like(P, dtype=float)
    for i in range(P.shape[1]):
        L, R = window(i, P.shape[1], NTR, G)
        if kind == 'CA':
            S[:, i] = P[:, L + R].mean(1)
        elif kind == 'GOCA':
            m = [P[:, s].mean(1) for s in (L, R) if len(s)]
            S[:, i] = np.max(np.vstack(m), 0)
        else:
            S[:, i] = np.sort(P[:, L + R], 1)[:, OS_RANK - 1]
    return S


def power_from_iq(test_X):
    """test_X：(112, 幀數) IQ → (幀數, 56) 功率，與 cfar_prob_th.m:7-8 相同（先開根號再平方）。"""
    a = np.sqrt(test_X[0::2].astype(float) ** 2 + test_X[1::2].astype(float) ** 2)
    return (a ** 2).T


def pfa_grid():
    """cfar_prob_th.m:21 的 0.001:0.001:0.999，共 999 個。"""
    return np.arange(1, 1000) / 1000
