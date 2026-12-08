"""把「cell 清單」寫成 .ipynb（Colab 格式）。各本筆記本的內容在 build_*.py。"""
import json
import re

SETUP = r'''#@title 第 0 步：準備環境（自動下載程式和資料；第一次約 30–60 秒）
# 這一格會：1) 從 GitHub 下載本筆記本用到的程式與小資料包（約 3 MB）；2) 安裝中文字型讓圖能顯示中文。
import os, sys, subprocess
REPO, BRANCH = 'https://github.com/william10310406/m36-repro', 'colab'
WORK = os.environ.get('M36_COLAB_DIR')          # 在自己電腦上測試時才會用到；Colab 上不用管
if WORK is None:
    WORK = '/content/m36-repro/colab'
    if not os.path.isdir(WORK):
        r = subprocess.run(['git', 'clone', '-q', '--depth', '1', '-b', BRANCH, REPO, '/content/m36-repro'])
        if r.returncode != 0:    # colab 分支併入主線之後，改抓主線
            subprocess.run(['git', 'clone', '-q', '--depth', '1', REPO, '/content/m36-repro'], check=True)
sys.path.insert(0, WORK); os.chdir(WORK)
import numpy as np, matplotlib.pyplot as plt, pandas as pd
import m36lab as M
C = M.C
print('中文字型：', '有' if M.setup_plots() else '沒有（圖裡的中文會變方塊，不影響計算）')
print('工作資料夾：', WORK)'''


def _src(text):
    text = text.strip('\n')
    lines = text.split('\n')
    return [l + '\n' for l in lines[:-1]] + [lines[-1]]


def build(cells, path, title, gpu=False):
    nb_cells = []
    for kind, text in cells:
        if kind == 'md':
            nb_cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': _src(text)})
        else:
            md = {}
            if text.lstrip().startswith('#@title'):
                md['cellView'] = 'form'
            nb_cells.append({'cell_type': 'code', 'metadata': md, 'execution_count': None, 'outputs': [], 'source': _src(text)})
    meta = {'colab': {'name': title, 'provenance': [], 'toc_visible': True},
            'kernelspec': {'name': 'python3', 'display_name': 'Python 3'},
            'language_info': {'name': 'python'}}
    if gpu:
        meta['accelerator'] = 'GPU'
        meta['colab']['gpuType'] = 'T4'
    nb = {'nbformat': 4, 'nbformat_minor': 0, 'metadata': meta, 'cells': nb_cells}
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    n_code = sum(1 for k, _ in cells if k != 'md')
    print(f'{path}: {len(cells)} 格（程式 {n_code}）')
