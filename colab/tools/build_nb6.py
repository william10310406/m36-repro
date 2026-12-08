"""產生 meeting 報告用的兩本 Colab 筆記本。兩本的程式格完全相同，只有說明不同：
  M36_消融實驗報告.ipynb          一般版：上台用，每一段當成一張「投影片」
  M36_消融實驗報告_執行步驟.ipynb  步驟版：每一格之前寫明要按哪裡、要等多久、正常會看到什麼，以及口頭要講的重點
內容順序：神經網路與 LSTM 入門（M36 和消融變體用到的層）→ 實驗怎麼做 → 第 1 階段 → 第 2 階段 → 兩種切法 → 多幀 CFAR 對照 → 結論與揭露 → 參考文獻。
出處：每張圖和表下面印「出處」，連到 GitHub 上的結果檔，以及產生它的程式（含行號）。文字裡的說法標上程式行號、學長論文頁碼或文獻編號 [n]。
不訓練模型。所有數字都從 ablation_package/expected/（A100 的結果）讀出來；參數量用公式算，再和 A100 的 params 對答案。
執行：python tools/build_nb6.py
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nbbuild import SETUP, build          # noqa: E402

HERE = Path(__file__).resolve().parents[1]
OUTS = {'W': (HERE / 'M36_消融實驗報告.ipynb', 'M36_消融實驗報告'),
        'S': (HERE / 'M36_消融實驗報告_執行步驟.ipynb', 'M36_消融實驗報告_執行步驟')}
GH = 'https://github.com/william10310406/m36-repro/blob/colab/'
DRIVE_P2 = 'https://drive.google.com/file/d/1cgAk9LQ0siXw0On0PnsBAt7hiCCdmqDA/view'      # 消融實驗第2階段_結果說明.pdf
DRIVE_MF = 'https://drive.google.com/file/d/127VKume0fIy4lfMCn3mMMyk8tutQtBva/view'      # 消融實驗第2階段補充_多幀CFAR_結果說明.pdf
cells = []


def _link(m):
    """⟦路徑#L10-L20⟧ → GitHub 連結，顯示成「scripts/xx.py 第 10–20 行」。"""
    s, _, lab = m.group(1).partition('|')
    path, _, ln = s.partition('#')
    if not lab:
        lab = path.replace('ablation_package/', '') + (f' 第 {ln[1:].replace("-L", "–")} 行' if ln else '')
    return f'[{lab}]({GH}{path}' + (f'#{ln}' if ln else '') + ')'


def md(t, who='WS'):
    cells.append((who, 'md', re.sub('⟦([^⟧]+)⟧', _link, t)))


def mdW(t):
    md(t, 'W')


def mdS(t):
    md(t, 'S')


def code(t):
    cells.append(('WS', 'code', t))


def step(title, wait='幾秒鐘。', see=None, say=None, bad=None):
    L = [f'> **▶ 操作：{title}**', '>', '> - **按**：格子左邊的 ▶（或 Shift＋Enter）。', f'> - **要等多久**：{wait}']
    if see:
        L.append(f'> - **正常會看到**：{see}')
    if bad:
        L.append(f'> - **如果不一樣**：{bad}')
    if say:
        L.append(f'> - **口頭重點**：{say}')
    mdS('\n'.join(L))


S_ = 'ablation_package/scripts/'
E_ = 'ablation_package/expected/'

# ================================================================ 封面
mdW(r'''# M36 消融實驗：怎麼做、結果是什麼

FMCW 雷達室內人員偵測：M36 用 LSTM 取代 CFAR。消融實驗逐一換掉 M36 的零件，看每個零件到底有沒有用。

| 段落 | 內容 |
|---|---|
| 0 | 準備（約 1–2 分鐘） |
| 1 | 神經網路與 LSTM 入門：M36 和消融變體用到的每一種層 |
| 2 | 實驗怎麼做：兩種資料切法、公平比較的規則、跑了多少模型，以及**程式怎麼實作**（一個變體＝一組設定、模型怎麼建、訓練→挑門檻→計數→重抽樣） |
| 3 | 第 1 階段結果：換網路結構、輸出層、縮放方式；會議室；距離平移測試 |
| 4 | 第 2 階段結果：換 CFAR 視窗、多幀輸入、BN／tanh、標籤 |
| 5 | 兩種切法的結論為什麼不一樣（含「看過／沒看過」對照） |
| 6 | 對照實驗：CFAR 也看多幀 |
| 7 | 結論、要揭露的事、下一步 |
| 8 | 參考文獻 |

**標成「事後分析」的部分**：看過主結果、經過外部審閱之後才加做的分析（3.4、3.5、5.2，以及 3.1／4.1 表中的 BH 欄）。它們不重新訓練主實驗的模型，程式和結果放在 ⟦ablation_package/posthoc/README.md|posthoc/README.md⟧。

**出處怎麼看**：每張圖和表下面都有一行「出處」。點連結，會打開 GitHub 上的結果檔，或產生它的程式（直接跳到那幾行）。文字裡的 [n] 是第 8 段的文獻編號；「學長論文 p.N」是學長碩士論文的頁碼。

所有數字都從 `ablation_package/expected/` 讀出來，那是 A100 上跑出的結果。這本筆記本不訓練模型。''')
mdS(r'''# M36 消融實驗報告（執行步驟版）

這本和「M36 消融實驗報告」內容完全相同，只是每一格之前多寫了四件事：要按哪裡、要等多久、正常會看到什麼，還有**口頭要講的重點**。上台前照順序從上往下按一次，確定每一格都有圖和表。

**出處**：每張圖和表下面都有一行「出處」。被問到「這個數字哪裡來」，就點那個連結，它會打開 GitHub 上的結果檔，或產生它的程式（直接跳到那幾行）。[n] 是第 8 段的文獻編號。

### 開始前

1. 打開這本筆記本後，如果上方出現「警告：這個筆記本並非由 Google 建立」，按「仍要執行」。
2. 從上往下一格一格按 ▶。一格跑完（▶ 不再轉圈）再按下一格。
3. 程式都已經收起來，只會看到標題、圖和表。想看程式，點格子上的「顯示程式碼」。
4. 全部跑完約 5–8 分鐘。上台前先跑一次，上台時只要往下捲。

| 段落 | 內容 | 時間 |
|---|---|---|
| 0 | 準備 | 1–2 分鐘 |
| 1 | 神經網路與 LSTM 入門 | 約 1 分鐘（要從雷達原始資料算一張圖） |
| 2 | 實驗方法與程式實作 | 約 30 秒（2.6 會重算一次 bootstrap，和結果表對答案） |
| 3–5 | 第 1、2 階段、兩種切法 | 每格幾秒；3.3 約 30 秒（會議室重抽樣） |
| 6 | 多幀 CFAR 對照 | 約 1–2 分鐘 |
| 7 | 結論 | 幾秒 |
| 8 | 參考文獻 | 不用執行 |
| 9 | 可能被問的問題與回答 | 不用執行 |''')

# ================================================================ 0
md(r'''---
# 0. 準備''')
step('第 0 步：準備', wait='第一次約 1–2 分鐘（下載程式和資料、安裝中文字型）。',
     see='最後一行 `讀到的結果檔：22 個，全部找到`。', bad='出現紅色錯誤：選單「執行階段 → 中斷連線並刪除執行階段」，再從這一格重新執行。')
code(SETUP + r'''
# ---- 報告用的設定 ----
from pathlib import Path
import json
from IPython.display import Markdown
from matplotlib.patches import FancyBboxPatch, Rectangle
ROOT = Path(WORK).parent
AB = ROOT / 'ablation_package' / 'scripts'
EXP = ROOT / 'ablation_package' / 'expected'
os.environ.update(RC=str(ROOT), DATA_IQ=str(Path(WORK) / 'data' / 'iq'), DATA_PY=str(Path(WORK) / 'data' / 'no_mat'), RT_SCRIPTS=str(AB))
os.environ.setdefault('OUT_AB', '/content/out_ablation' if os.path.exists('/content') else str(ROOT.parent / 'out_ablation_report'))
sys.path.insert(0, str(AB))
import ab_common as A
R = A.C
GH = 'https://github.com/william10310406/m36-repro/blob/colab/'
S_, E_ = 'ablation_package/scripts/', 'ablation_package/expected/'


def src(*items):
    """在圖表下面印「出處」。'路徑#L10-L20' 變成 GitHub 連結；其他文字（論文頁碼、文獻編號）照印。"""
    out = []
    for s in items:
        note = s[s.index('（'):] if s.endswith('）') and '（' in s else ''     # 結尾的（說明）不放進連結
        p, _, ln = s[:len(s) - len(note)].partition('#')
        if p.startswith('ablation_package/') or p.startswith('colab/'):
            lab = p.replace('ablation_package/', '') + (f' 第 {ln[1:].replace("-L", "–")} 行' if ln else '')
            out.append(f'[{lab}]({GH}{p}' + (f'#{ln}' if ln else '') + ')' + note)
        else:
            out.append(s)
    display(Markdown('**出處：** ' + '；'.join(out)))


FILES = {'p1': EXP / 'table_ablation.csv', 'p1_cfar': EXP / 'table_cfar_tuned.csv', 'p1_cfar_fold': EXP / 'table_cfar_tuned_per_fold.csv',
         'p1_params': EXP / 'params.json', 'p1_runs': EXP / 'runs_A100.csv',
         'o1': EXP / 'origsplit' / 'table_origsplit_nn.csv', 'o1_cfar': EXP / 'origsplit' / 'table_origsplit.csv', 'o1_runs': EXP / 'origsplit' / 'runs_origsplit_A100.csv',
         'p2': EXP / 'phase2' / 'table_ablation.csv', 'p2_runs': EXP / 'phase2' / 'runs_A100.csv',
         'o2': EXP / 'origsplit_phase2' / 'table_origsplit_nn.csv', 'o2_runs': EXP / 'origsplit_phase2' / 'runs_origsplit_A100.csv',
         'c1': EXP / 'counts.csv', 'c2': EXP / 'phase2' / 'counts.csv'}
PH = EXP / 'posthoc'      # 事後分析（看過主結果之後才加做；見 ablation_package/posthoc/README.md）
FILES.update({'ph_' + n: PH / f'{n}.csv' for n in ('fdr_bh', 'equivalence_b1', 'meeting_room_vs_cfar', 'sf736_test_pfa', 'label_jitter',
                                                    'recording_0_5m_by_variant', 'shift_summary', 'seen_control_summary')})
miss = [k for k, p in FILES.items() if not p.exists()]
T = {k: (json.load(open(p)) if p.suffix == '.json' else pd.read_csv(p)) for k, p in FILES.items() if p.exists()}
PARAMS = {**T['p1_params'], **json.load(open(EXP / 'phase2' / 'params.json'))}
NAMES = {'base': 'M36（基準）',
         'B1a_tddense': 'B1a LSTM→逐格 Dense（共用權重）', 'B1b_rnn': 'B1b LSTM→SimpleRNN', 'B1c_gru': 'B1c LSTM→GRU', 'B1d_mlp': 'B1d 逐格 MLP（共用權重，Akhtar）',
         'B4_cellhead': 'B4 逐格共用輸出', 'B4b_cellhead174': 'B4b 逐格共用輸出（加寬）',
         'A1a_globalminmax': 'A1a 共用 min-max', 'A1b_logstd': 'A1b log 標準化',
         'A2_W0': 'A2 參考格 0', 'A2_W8': 'A2 參考格 8', 'A2_W12': 'A2 參考格 12', 'A2_W24': 'A2 參考格 24', 'A2_W18G0': 'A2 保護格 0',
         'B2_K4': 'B2 多幀 K=4', 'B2_K8': 'B2 多幀 K=8', 'B3a_notanh': 'B3a 拿掉 tanh', 'B3b_nobn': 'B3b 拿掉 BN＋tanh',
         'C1_nominal': 'C1 名目格標籤', 'C2_roi2': 'C2 ROI ±2 標籤'}
V1 = [v for v in T['p1'].variant.unique() if v != 'base']
V2 = [v for v in T['p2'].variant.unique() if v != 'base']
plt.rcParams.update({'figure.dpi': 110, 'axes.grid': True, 'grid.alpha': 0.3})
print(f'讀到的結果檔：{len(T)} 個，' + ('全部找到' if not miss else f'缺 {miss}'))''')

# ================================================================ 1 神經網路入門
md(r'''---
# 1. 神經網路與 LSTM 入門

這一段介紹 M36 和消融實驗用到的每一種層。先看雷達給模型的是什麼，再一層一層往上。神經網路的一般說明參考教科書 [1]（第 6 章前饋網路、第 10 章遞迴網路）。''')

md(r'''## 1.1 雷達給模型的是什麼

FMCW 雷達每一幀量出 56 個**距離格**的反射功率。每秒 15 幀。一格是距離解析度 $c/(2B)$ ＝ 0.0833 m（約 8.33 cm；學長論文表 4.1，p.71；程式 ⟦ablation_package/scripts/rt_common.py#L32-L33⟧），56 格涵蓋約 4.7 m。功率是扣掉第一幀背景之後的 $|IQ|^2$（學長論文 p.61；⟦ablation_package/scripts/ab_common.py#L81-L86⟧）。人站在哪裡，那附近的格子功率就比較高。

下圖是「一個人站在 3 m」的錄製：橫軸是距離格，縱軸是時間（幀），顏色是功率。白點是訓練標籤，做法是（⟦ablation_package/scripts/ab_common.py#L121-L137⟧）：
1. 紅外線測距儀量到的距離（學長論文 p.69）換成一個**名目格**；
2. 在名目格 ±3 格（±25 cm）內，找這一幀功率的局部峰值，取最高的那一個。

所以標籤**只在人站的位置附近找**。右圖裡第 46 格附近也有很亮的反射，它在 ±3 格之外，不會被選成標籤；它是什麼（牆、物體或多路徑反射）這份資料沒有辦法分辨。學長論文 p.69 寫的是 ±2 格，程式用 ±3 格，兩者不一致；第 2 階段的 C2 就是在測這個差別。''')
step('1.1 雷達資料圖', wait='約 30 秒（第一次要從原始 IQ 算功率）。', see='左圖是彩色的「距離 × 時間」圖，3 m（約第 36 格）附近有一條亮帶和白點；右圖是一幀的功率曲線。',
     say='模型的任務：每一幀、每一格，判斷有沒有人。標籤是「人附近 ±3 格內最亮的一格」，所以人站著不動，標籤也會在相鄰幾格之間跳（第 6 段會用到）。')
code(r'''#@title 1.1 一段錄製長什麼樣子（一個人站在 3 m）
rec = A.recording('3m'); P, Y = rec['P'], rec['y_roi3']
n = 300; dB = 10 * np.log10(P[:n] + 1)
fig, ax = plt.subplots(1, 2, figsize=(14, 4.2), gridspec_kw={'width_ratios': [2.2, 1]})
im = ax[0].imshow(dB, aspect='auto', origin='lower', cmap='viridis', extent=[0.5, 56.5, 0, n])
f_, c_ = np.nonzero(Y[:n]); ax[0].scatter(c_ + 1, f_, s=3, c='w', label='訓練標籤（每幀一格）')
ax[0].set_xlabel('距離格（1 格 ≈ 8.33 cm）'); ax[0].set_ylabel('幀（每秒 15 幀）'); ax[0].set_title('功率（dB），前 300 幀'); ax[0].legend(loc='upper left', fontsize=8)
plt.colorbar(im, ax=ax[0], fraction=0.03)
f0 = int(f_[0]); ax[1].plot(np.arange(1, 57), dB[f0], 'o-', ms=3); ax[1].axvline(c_[0] + 1, c='r', ls='--', label=f'標籤：第 {c_[0] + 1} 格')
ax[1].set_xlabel('距離格'); ax[1].set_ylabel('功率（dB）'); ax[1].set_title(f'第 {f0} 幀的功率'); ax[1].legend()
plt.tight_layout(); plt.show()
print(f'這段錄製 {len(P)} 幀 × {P.shape[1]} 格；有標籤的幀 {int(Y.any(1).sum())} 幀')
src(S_ + 'ab_common.py#L81-L86', S_ + 'ab_common.py#L121-L155', '原始 IQ 資料：第 0 步從 Drive 下載', '學長論文表 4.1（p.71，每秒 15 幀）')''')

md(r'''## 1.2 每一格的輸入：借自 CFAR 的 19 個數字

傳統的 **CFAR**（恆定誤報率偵測）判斷一格有沒有人的方法：拿這一格（**受測格**）的功率，和兩旁**參考格**的平均比；參考格的平均是在估計雜訊有多大，超過某個倍數就判有人。緊鄰受測格的**保護格**不算，因為人的回波會漏到隔壁格（學長論文 p.15–16；教科書見 [10] 第 7 章）。

M36 把這個做法變成神經網路的輸入。每一格取「受測格 ＋ 18 個參考格」共 19 個數字，跳過 6 個保護格（⟦ablation_package/scripts/ab_common.py#L176-L184⟧）。每一幀先各自縮放到 0～1，叫 min-max 縮放（⟦ablation_package/scripts/ab_common.py#L99-L102⟧）。所以一幀的輸入是一個 56 × 19 的表（⟦ablation_package/scripts/ab_common.py#L187-L198⟧）。

- **換成距離**：受測格兩側各 3 個保護格 ≈ 25 cm，各 9 個參考格 ≈ 75 cm（每格 8.33 cm）。
- **頭尾怎麼辦**：超出 1～56 格範圍的參考格**補 0**，視窗不往內移（⟦ablation_package/scripts/ab_common.py#L176-L184⟧）。學長的 `X_*_R18G6_norm.mat` 也是這樣：第 1 格左邊 9 個參考格全部是 0（在 A100 上檢查過）。學長論文 p.64（式 3.3 之後）也寫超出範圍的設成 0，三者一致。''')
step('1.2 CFAR 視窗圖', see='一排 56 格的示意圖：紅色是受測格、灰色是保護格、藍色是參考格。',
     say='第 2 階段的 A2 就是在改這個視窗：參考格 0、8、12、24，保護格 0。')
code(r'''#@title 1.2 一格的 19 個輸入從哪裡來（第 30 格為例）
i = 29; idx = A.window_index(18, 6)[i]; refs = [k for k in idx if k >= 0 and k != i]
fig, ax = plt.subplots(figsize=(14, 1.6))
for k in range(56):
    col = 'tab:red' if k == i else ('tab:blue' if k in refs else ('0.6' if abs(k - i) <= 3 else 'white'))
    ax.add_patch(Rectangle((k, 0), 0.95, 1, fc=col, ec='0.4'))
ax.set_xlim(0, 56); ax.set_ylim(0, 1); ax.set_yticks([]); ax.set_xticks(np.arange(0.5, 56, 5)); ax.set_xticklabels(range(1, 57, 5)); ax.grid(False)
ax.set_title(f'受測格（紅）1 個 ＋ 參考格（藍）{len(refs)} 個 = {len(idx)} 個輸入；保護格（灰）6 個不用', fontsize=10)
plt.show()
src(S_ + 'ab_common.py#L176-L184', S_ + 'ab_common.py#L33', '學長論文 p.15–16（CFAR 的參考格、保護格）', '學長論文 p.64（超出範圍補 0）')''')

md(r'''## 1.3 最基本的單位：神經元與全連接層（Dense）

一個**神經元**做三件事：把輸入乘上各自的**權重**、加起來再加一個**偏差**，然後通過一個**啟動函數**。啟動函數是一個非直線的函數，讓網路能學非直線的關係；M36 用的 tanh、sigmoid 會把數字壓到某個範圍，但不是所有啟動函數都有上下界（例如常見的 ReLU 沒有上界）[1, 第 6 章]：

$$y = f(w_1x_1 + w_2x_2 + \dots + w_nx_n + b)$$

| 符號 | 意思 |
|---|---|
| $x_1, \dots, x_n$ | 輸入的 $n$ 個數字（例如一格的 19 個數字，$n = 19$） |
| $w_1, \dots, w_n$ | **權重**：每個輸入乘上的係數，訓練時學出來 |
| $b$ | **偏差**：最後加上的一個常數，訓練時學出來 |
| $f$ | 啟動函數（下面的 tanh 或 sigmoid） |
| $y$ | 這個神經元的輸出（一個數字） |

**全連接層（Dense）** 就是一排神經元，每個都看全部的輸入。有 $h$ 個神經元的 Dense，權重排起來是一個 $h \times n$ 的表（矩陣），每一列是一個神經元的 $w_1 \dots w_n$；偏差是 $h$ 個數字。所以參數量是 $h(n+1)$ [1, 第 6 章]。「訓練」就是用很多有標籤的例子，一點一點調整這些權重和偏差，讓輸出越來越接近標籤 [1, 第 6 章]。

M36 用到的啟動函數（⟦ablation_package/scripts/rt_common.py#L116-L140⟧）：
- **tanh**：壓到 −1～1。
- **sigmoid**：壓到 0～1。最後一層用它，每一格輸出一個 0～1 的**分數**，越接近 1 越像有人。超過多少才算「有人」不是固定 0.5，而是看能容忍多少誤報來定門檻（2.2）。''')
step('1.3 啟動函數圖', see='左圖一個神經元的示意，右圖 tanh 和 sigmoid 兩條 S 形曲線。',
     say='sigmoid 輸出的是分數，不是直接的「有／沒有」；門檻在 2.2 用驗證集定在誤報率 1%。')
code(r'''#@title 1.3 一個神經元，和兩種啟動函數
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
a = ax[0]; a.axis('off'); a.set_xlim(0, 10); a.set_ylim(0, 6)
for k, yy in enumerate([5, 3.5, 2, 0.5]):
    a.add_patch(plt.Circle((1, yy), 0.35, fc='tab:blue', alpha=0.6)); a.text(1, yy, f'x{k + 1}' if k < 3 else 'xn', ha='center', va='center', color='w')
    a.annotate('', (5.6, 3), (1.4, yy), arrowprops=dict(arrowstyle='->', color='0.4')); a.text(3.2, (yy + 3) / 2 + 0.15, f'w{k + 1}' if k < 3 else 'wn', fontsize=9)
a.add_patch(plt.Circle((6, 3), 0.6, fc='tab:orange')); a.text(6, 3, 'Σ＋b', ha='center', va='center')
a.annotate('', (8.2, 3), (6.6, 3), arrowprops=dict(arrowstyle='->')); a.text(7.4, 3.3, 'f', ha='center'); a.text(8.5, 3, 'y', va='center', fontsize=13)
a.set_title('一個神經元')
x = np.linspace(-5, 5, 200)
ax[1].plot(x, np.tanh(x), label='tanh：−1～1'); ax[1].plot(x, 1 / (1 + np.exp(-x)), label='sigmoid：0～1（輸出機率）')
ax[1].axhline(0, c='k', lw=0.6); ax[1].legend(); ax[1].set_title('啟動函數')
plt.tight_layout(); plt.show()
src('示意圖，公式見 [1] 第 6 章', S_ + 'rt_common.py#L116-L140（M36 用到的 tanh、sigmoid）')''')

md(r'''## 1.4 會記憶的層：RNN、LSTM、GRU

Dense 每次只看一組輸入。**遞迴神經網路（RNN）** 處理一串東西時，會一個一個讀，並且帶著一個「**記憶**」往下傳，叫隱藏狀態 $h$。讀第 $t$ 個時，同時看「現在的輸入 $x_t$」和「之前的記憶 $h_{t-1}$」[1, 第 10 章]。在 M36 裡，「第 $t$ 個」就是**第 $t$ 個距離格**（下面會說明）。

**公式裡的符號**（以 M36 第一層 LSTM 為例：每格輸入 19 個數字、10 個單元）[1, 第 10 章][2][3][8]：

| 符號 | 意思 | M36 第一層的大小 |
|---|---|---|
| $t$ | 讀到第幾個。M36 是第幾個距離格（1～56） | — |
| $x_t$ | 第 $t$ 格的輸入（1.2 的 19 個數字） | 19 個數字 |
| $h_t$ | 讀完第 $t$ 格後的**短期記憶**（也是這一層在第 $t$ 格的輸出） | 10 個數字（10 個單元） |
| $c_t$ | 讀完第 $t$ 格後的**長期記憶**（只有 LSTM 有） | 10 個數字 |
| $W$ | **輸入權重**：怎麼把現在的輸入 $x_t$ 混合成 10 個數字。和 1.3 的 $w$ 一樣，只是排成表 | 10 × 19 = 190 個 |
| $U$ | **遞迴權重**：怎麼把上一格的記憶 $h_{t-1}$ 混合進來。這是 RNN 比 Dense 多出來的部分 | 10 × 10 = 100 個 |
| $b$ | **偏差** | 10 個 |
| 下標 $_f, _i, _o, _c$ | 哪一組的 $W, U, b$：遺忘閘、輸入閘、輸出閘、候選記憶。**每組都是各自獨立的一份** | — |
| $\sigma$ | sigmoid，把數字壓到 0～1（1.3），用來當「開關」 | — |
| $\tanh$ | 把數字壓到 −1～1（1.3） | — |
| $\odot$ | 逐個相乘：兩串 10 個數字，第 1 個乘第 1 個、第 2 個乘第 2 個…… | — |

$W$、$U$、$b$ 都是**訓練時學出來的參數**；同一層在 56 格都用**同一份** $W, U, b$，只有記憶 $h, c$ 一格一格往下傳 [1, 第 10 章]。

- **SimpleRNN**：只有一組 $W, U, b$。
  $$h_t = \tanh(W x_t + U h_{t-1} + b)$$
  串太長時，前面的資訊很難傳到後面，這是「長距離相依」的問題 [1, 第 10 章]。
- **LSTM**（長短期記憶）[2]：多了長期記憶 $c_t$，用三個**閘門**決定記憶怎麼更新。每個閘門是 10 個 0～1 之間的數字（sigmoid），像 10 個可以半開的開關：
  $$f_t = \sigma(W_f x_t + U_f h_{t-1} + b_f)$$
  $$i_t = \sigma(W_i x_t + U_i h_{t-1} + b_i)$$
  $$o_t = \sigma(W_o x_t + U_o h_{t-1} + b_o)$$
  其中 $f_t$（遺忘閘）決定舊的記憶 $c_{t-1}$ 留多少，$i_t$（輸入閘）決定新的資訊寫進去多少，$o_t$（輸出閘）決定記憶拿出來給這一格用多少。
  $$c_t = f_t \odot c_{t-1} + i_t \odot \tanh(W_c x_t + U_c h_{t-1} + b_c), \qquad h_t = o_t \odot \tanh(c_t)$$
  原始的 LSTM [2] 沒有遺忘閘，是 [3] 加上的；Keras 的 LSTM 有 [8]。
- **GRU** [4]：LSTM 的簡化版，只有兩個閘門（重設閘 $r_t$、更新閘 $z_t$），沒有另外的長期記憶 $c_t$，所以只有 3 組 $W, U$。Keras 預設 `reset_after=True` 的寫法 [8]（每組有輸入、遞迴兩份偏差，所以參數比「3 組 × 1 份偏差」多）：
  $$z_t = \sigma(W_z x_t + b_z + U_z h_{t-1} + b'_z), \qquad r_t = \sigma(W_r x_t + b_r + U_r h_{t-1} + b'_r)$$
  $$n_t = \tanh\big(W_n x_t + b_n + r_t \odot (U_n h_{t-1} + b'_n)\big), \qquad h_t = z_t \odot h_{t-1} + (1 - z_t) \odot n_t$$

**參數量從哪裡來（和 M36 實際的數字對起來）**：LSTM 有 4 組（$f, i, o, c$），每組 $W$ 190 個 ＋ $U$ 100 個 ＋ $b$ 10 個 ＝ 300 個，所以第一層是 4 × 300 ＝ **1,200**。第二層的輸入是第一層的 10 個輸出，每組 $W$ 10 × 10 ＝ 100 ＋ $U$ 100 ＋ $b$ 10 ＝ 210，4 組 ＝ **840**。這兩個數字就是 1.5 那張表裡 LSTM 1、LSTM 2 的參數量（和 A100 實測相同）。SimpleRNN 只有 1 組、GRU 3 組；Keras 的 GRU 在 `reset_after=True`（預設）時每組多一份偏差 [8]，所以是 3 ×（190 ＋ 100 ＋ 20）＝ 930。下面的表用這些公式算，再和 A100 建出的模型對答案。

**M36 的 LSTM 是沿著「距離格」讀，不是沿著時間。** 一筆輸入就是一幀，形狀是 56 格 × 19 個數字（⟦ablation_package/scripts/rt_common.py#L122⟧、⟦ablation_package/scripts/ab_common.py#L187-L198⟧）。LSTM 從第 1 格讀到第 56 格，所以它的「記憶」是「前面幾格長什麼樣子」，不是「前幾幀發生什麼」。每一幀都從頭開始讀：第 1 格之前的記憶 $h_0, c_0$ 是 0（Keras 預設，沒有指定 `initial_state` [8]），幀和幀之間不傳記憶。程式裡兩層 LSTM 都設 `return_sequences=True`（⟦ablation_package/scripts/rt_common.py#L121-L128⟧），意思是**每一格都輸出**自己的 $h_t$，所以 LSTM 的輸出是 56 × 10，而不是只輸出讀完第 56 格的最後一個 $h$。學長論文 p.1（1.1 節）說 LSTM 能抓「時序關係」，和模型實際做的不一致。

**B1 的四個變體 ＝ 沿距離整合資訊的四種方式**（程式 ⟦ablation_package/scripts/ab_common.py#L230-L242⟧）：

| | 第 1、2 層怎麼處理 56 格 | 第 $t$ 格在這兩層能用到的資訊 | 後面接什麼 |
|---|---|---|---|
| M36（LSTM） | 從第 1 格（近）讀到第 56 格（遠），記憶 $h, c$ 往後傳 | 自己的 19 個數字 ＋ 所有比它近的格子的記憶 | Flatten＋Dense |
| B1b SimpleRNN、B1c GRU | 同上，只是記憶的更新方式較簡單 | 同上 | Flatten＋Dense |
| B1a 逐格 Dense（共用權重） | 56 格各自計算，**用同一份權重**，不傳記憶 | 只有自己的 19 個數字（視窗前後各 12 格 ≈ ±1 m） | Flatten＋Dense |
| B1d 逐格 MLP（共用權重） | 整個網路都逐格、共用權重，沒有 Flatten | 只有自己的 19 個數字 | 每格一個 sigmoid |

「逐格（共用權重）」的意思：不是 56 套不同的權重，而是同一個小網路套在每一格上。所以 B1a 第 1 層只有 19 × 10 ＋ 10 ＝ 200 個參數（下表）。

要注意：B1a 後面**仍然有 Flatten＋Dense**（⟦ablation_package/scripts/ab_common.py#L243-L247⟧），輸出層還是看得到整幀。所以 B1a 測的是「多一層沿距離的遞迴整合有沒有用」，不是「有沒有跨格的資訊」。B1d 連 Flatten 都沒有，是唯一只看局部視窗的網路（和 CFAR 一樣）。''')
step('1.4 LSTM 示意圖', see='上面一排方塊（距離格），箭頭從左往右傳記憶；下面一張表比較三種層的參數量，最右兩欄完全相同。',
     say='公式不用逐行念，一句話：W 處理現在這一格的 19 個數字，U 處理上一格傳過來的記憶；LSTM 多了一條長期記憶 c 和三個 0～1 的開關，決定忘掉多少、寫進多少、拿出多少。關鍵點：M36 的 LSTM 沿距離格讀，不看前後幀；真的要看時間，要用第 2 階段的 B2 多幀輸入。表的最後兩欄證明參數量的公式和 A100 上建出的模型一樣。')
code(r'''#@title 1.4 M36 的 LSTM 怎麼讀一幀：沿著 56 個距離格
fig, ax = plt.subplots(figsize=(14, 2.4)); ax.axis('off'); ax.set_xlim(-0.5, 12); ax.set_ylim(-0.3, 2.6)
show_cells = [1, 2, 3, None, 36, 37, None, 56]
for j, c in enumerate(show_cells):
    x0 = j * 1.45
    if c is None:
        ax.text(x0 + 0.4, 1.3, '⋯', fontsize=20, ha='center', va='center'); continue
    ax.add_patch(FancyBboxPatch((x0, 1.0), 0.8, 0.7, boxstyle='round,pad=0.05', fc='tab:green', alpha=0.7))
    ax.text(x0 + 0.4, 1.35, 'LSTM', ha='center', va='center', fontsize=8, color='w')
    ax.text(x0 + 0.4, 0.15, f'第 {c} 格\n19 個數字', ha='center', fontsize=8); ax.annotate('', (x0 + 0.4, 1.0), (x0 + 0.4, 0.55), arrowprops=dict(arrowstyle='->'))
    ax.annotate('', (x0 + 0.4, 2.35), (x0 + 0.4, 1.75), arrowprops=dict(arrowstyle='->')); ax.text(x0 + 0.4, 2.42, f'h{c}', ha='center', fontsize=8)
    if j < len(show_cells) - 1 and show_cells[j + 1] is not None:
        ax.annotate('', (x0 + 1.45, 1.35), (x0 + 0.85, 1.35), arrowprops=dict(arrowstyle='->', color='tab:red'))
ax.text(11.6, 1.35, '記憶 h、c\n從左往右傳', color='tab:red', fontsize=9, va='center')
plt.show()


def p_rnn(kind, d, h):
    """一層的參數量（d = 輸入維度，h = 單元數）。SimpleRNN = h(d+h+1)；LSTM 4 組；GRU（Keras 預設 reset_after=True）3 組、每組兩個偏差；Dense = h(d+1)。"""
    return {'rnn': h * (d + h + 1), 'lstm': 4 * h * (d + h + 1), 'gru': 3 * (h * (d + h) + 2 * h), 'dense': h * (d + 1)}[kind]


HEAD = 4 * 10 * 2 + (560 * 50 + 50) + 4 * 50 + (50 * 50 + 50) + 4 * 50 + (50 * 56 + 56)   # 兩個 BN(10) ＋ Flatten 後面的全部（和 M36 相同）
rows = []
for k, g, v in (('lstm', 3, 'base'), ('gru', 2, 'B1c_gru'), ('rnn', 0, 'B1b_rnn'), ('dense', '—（沒有記憶）', 'B1a_tddense')):
    l1, l2 = p_rnn(k, 19, 10), p_rnn(k, 10, 10)
    rows.append({'層': k, '閘門數': g, '第 1 層（19 → 10 個單元）': l1, '第 2 層（10 → 10）': l2, '整個模型（公式）': l1 + l2 + HEAD, '對照的變體': v, 'A100 實測': PARAMS[v]})
tb = pd.DataFrame(rows).set_index('層')
display(tb)
print('公式和 A100 實測：' + ('全部相同' if (tb['整個模型（公式）'] == tb['A100 實測']).all() else '有不同！'))
src(E_ + 'params.json', S_ + 'ab_common.py#L214-L256（B1 變體怎麼建）', 'Keras LSTM／GRU 文件 [8]（GRU 的 reset_after 預設 True）')''')

md(r'''## 1.5 M36 的完整架構

程式：學長的 `create_model(2, 10, 2, 50)`（⟦ablation_package/scripts/rt_common.py#L116-L140⟧）。消融實驗的 base 直接呼叫它（⟦ablation_package/scripts/ab_common.py#L214-L218⟧）。

```
輸入 56 格 × 19 個數字（一幀）
 → LSTM（10 個單元，沿距離格）→ BN → tanh → Dropout
 → LSTM（10 個單元）→ BN → tanh → Dropout
 → Flatten（攤平成 560 個數字）
 → Dense 50 → BN → tanh → Dropout
 → Dense 50 → BN → tanh → Dropout
 → Dense 56（sigmoid）＝ 每一格一個 0～1 的分數（越大越像有人；不是校正過的機率）
```

- **BN（批次正規化）** [5]：把一層的輸出拉回平均 0、標準差 1 附近，訓練比較穩。
- **兩種 tanh 要分清楚**：LSTM 公式裡的 tanh 是 LSTM 內部的，任何變體都不動；上面架構圖「BN → tanh」的 tanh 是 LSTM 外面另外加的一層 `Activation('tanh')`（⟦ablation_package/scripts/rt_common.py#L122-L124⟧）。B3a 拿掉的是外面這一層，B3b 拿掉外面的 BN 和 tanh（⟦ablation_package/scripts/ab_common.py#L237-L240⟧）。
- **Dropout** [6]：訓練時隨機關掉一部分神經元，避免背答案。程式是 0.2（關掉 20%，⟦ablation_package/scripts/rt_common.py#L125⟧）；學長論文 p.68 寫「隨機省略一半」，兩者不一致。
- **Flatten＋Dense**：把 56 格的結果攤平後全部接在一起，所以**每一個輸出格都看得到整幀**，也記得住「第幾格」。這是 B4 要測的地方。
- **訓練設定**（所有變體都一樣）：

| 項目 | 設定 | 出處 |
|---|---|---|
| 損失函數 | 二元交叉熵（每一格「有人／沒人」的分類誤差），正樣本權重 1.0（等於沒加權） | ⟦ablation_package/scripts/ab_train.py#L42⟧、⟦ablation_package/scripts/ab_train.py#L59⟧ |
| 優化器 | Adam [7]，學習率 0.001 | ⟦ablation_package/scripts/ab_common.py#L254⟧ |
| 批次大小 | 32 幀 | ⟦ablation_package/scripts/ab_train.py#L87⟧ |
| 最多幾輪 | 150 | ⟦ablation_package/scripts/ab_train.py#L20⟧ |
| 早停 | 驗證錄製段上「PFA 1% 時的 PD」連續 20 輪沒進步就停，**回到最好的那一輪**（`restore_best_weights=True`） | ⟦ablation_package/scripts/ab_train.py#L70-L84⟧ |
| 隨機種子 | 1～5；固定權重初始值、Dropout、資料打亂順序，並開啟決定性運算。種子不改變資料怎麼切 | ⟦ablation_package/scripts/ab_train.py#L48-L51⟧ |
| 執行環境 | A100 主機的 CPU，每個模型 3 個執行緒；Python 3.10.22、TensorFlow 2.11.0 | ⟦ablation_package/expected/manifests/base_f0_s1_manifest.json|manifest.json（env 欄）⟧ |

下面這格用公式算每一層的參數量，再和 A100 上建出來的模型（`params.json`）對答案。''')
step('1.5 M36 每一層的參數量', see='一張 9 列的表，最後一行 `合計 35976，和 A100 的 M36 相同`。',
     say='3.6 萬個參數裡，Flatten 後面那一層 Dense 就佔了約 78%。B4 把它換成「每格共用」之後，參數只剩 5,671（1.6 的表）。')
code(r'''#@title 1.5 M36 每一層的參數量（公式計算，和 A100 對答案）
layers = [('LSTM 1（19→10）', p_rnn('lstm', 19, 10)), ('BN', 4 * 10), ('LSTM 2（10→10）', p_rnn('lstm', 10, 10)), ('BN', 4 * 10),
          ('Dense 50（560→50）', 560 * 50 + 50), ('BN', 4 * 50), ('Dense 50（50→50）', 50 * 50 + 50), ('BN', 4 * 50), ('Dense 56 輸出（50→56）', 50 * 56 + 56)]
tb = pd.DataFrame(layers, columns=['層', '參數量']); tot = tb['參數量'].sum(); tb['佔全部'] = (100 * tb['參數量'] / tot).round(1).astype(str) + '%'
display(tb)
print(f'合計 {tot}，' + ('和 A100 的 M36 相同' if tot == PARAMS['base'] else f'和 A100 的 {PARAMS["base"]} 不同！'))
print('（BN 每個單元 4 個數字：要訓練的縮放 γ、平移 β 各 1 個，加上訓練時記下的平均、變異數各 1 個 [5]）')
src(S_ + 'rt_common.py#L116-L140', E_ + 'params.json（A100 上 model.count_params() 的結果）', 'Keras 文件 [8]')''')

md(r'''## 1.6 消融變體：每個變體只改一處

**消融實驗**：把模型的一個零件拿掉或換掉，其他都不變，看效能掉多少。掉很多，那個零件就重要；沒差，那個零件就可以省。

大部分變體只改一個設定；有幾個不是單純「拿掉一個零件」，要說清楚：B2 是**加**東西（多幀輸入）；B4b 同時換輸出層和加寬；B3b 一次拿掉 BN 和 tanh 兩層；C1、C2 只換**訓練**標籤，評分標籤不變。

下面這張表是兩個階段全部 19 個變體（定義在 ⟦ablation_package/scripts/ab_common.py#L41-L66⟧），參數量來自 A100 實際建出的模型。B1d 是學長論文 p.45–46 討論的 Akhtar [11] 逐格 MLP。''')
step('1.6 變體一覽表', see='一張 20 列的表（M36 加 19 個變體），有「階段」「換掉什麼」「想回答的物理／訊號處理問題」「參數量」四欄。',
     say='第 1 階段換「網路本身」（B1、B4、A1），第 2 階段換「輸入和標籤」（A2、B2、B3、C）。B2 嚴格說是「加東西」，論文要寫成延伸實驗。')
code(r'''#@title 1.6 全部變體
WHAT = {'base': '—', 'B1a_tddense': 'LSTM → 逐格 Dense（56 格共用同一份權重，不傳記憶；後面仍有 Flatten＋Dense）', 'B1b_rnn': 'LSTM → SimpleRNN', 'B1c_gru': 'LSTM → GRU',
        'B1d_mlp': '整個網路 → 逐格 MLP 19→50→50→1（共用權重，Akhtar [11]）', 'B4_cellhead': 'Flatten＋Dense → 每格共用的 Dense 50→50→1',
        'B4b_cellhead174': '同 B4，加寬到 174 讓參數量和 M36 相近', 'A1a_globalminmax': '每幀 min-max → 整個訓練集共用 min-max',
        'A1b_logstd': 'log 後用訓練集平均／標準差標準化', 'A2_W0': '參考格 18 → 0（每格只看自己）', 'A2_W8': '參考格 18 → 8', 'A2_W12': '參考格 18 → 12',
        'A2_W24': '參考格 18 → 24', 'A2_W18G0': '保護格 6 → 0', 'B2_K4': '每格再接上前 3 幀的 19 個數字（76 個）', 'B2_K8': '每格再接上前 7 幀（152 個）',
        'B3a_notanh': 'LSTM 外面 BN 後的 tanh 層拿掉（LSTM 內部的 tanh 不變）', 'B3b_nobn': 'LSTM 外面的 BN 和 tanh 層都拿掉', 'C1_nominal': '標籤 → 直接用測距儀的格子，不找峰值',
        'C2_roi2': '找峰值的範圍 ±3 格 → ±2 格（學長論文 p.69 寫的）'}
ASK = {'base': '—', 'B1a_tddense': '沿距離的遞迴整合（LSTM 記憶）是否必要？', 'B1b_rnn': '較簡單的遞迴整合是否就夠？', 'B1c_gru': '較簡單的閘門是否就夠？',
       'B1d_mlp': '只看局部視窗（像 CFAR 一樣）能不能偵測？', 'B4_cellhead': '輸出層依「第幾格」用不同權重，是否影響換房間的表現？',
       'B4b_cellhead174': '同上，排除「只是參數變少」', 'A1a_globalminmax': '每幀各自縮放（拿掉整體功率大小）是否重要？',
       'A1b_logstd': '保留絕對功率、壓縮動態範圍會怎樣？', 'A2_W0': '鄰近格的背景資訊是否必要？', 'A2_W8': '背景要看多寬？（±4 格）',
       'A2_W12': '背景要看多寬？（±6 格）', 'A2_W24': '背景要看多寬？（±12 格）', 'A2_W18G0': '人的回波漏到隔壁格，會不會干擾背景特徵？',
       'B2_K4': '前幾幀（約 0.2 s）的回波能不能讓偵測更穩？', 'B2_K8': '前幾幀（約 0.47 s）的回波能不能讓偵測更穩？',
       'B3a_notanh': '數值範圍與非線性的影響（偏 ML，沒有對應的物理意義）', 'B3b_nobn': '同上',
       'C1_nominal': '量到的人的位置，和回波最強的格子是否一致？', 'C2_roi2': '找峰值的範圍（±25 → ±16.7 cm）影響多大？'}
display(pd.DataFrame([{'代號': v, '名稱': NAMES[v], '階段': 0 if v == 'base' else (1 if v in V1 else 2), '換掉什麼': WHAT[v], '想回答的物理／訊號處理問題': ASK[v], '參數量': PARAMS[v]}
                      for v in ['base'] + V1 + V2]).set_index('代號'))
src(S_ + 'ab_common.py#L41-L66', E_ + 'params.json', E_ + 'phase2/params.json')''')

# ================================================================ 2 方法
md(r'''---
# 2. 實驗怎麼做

## 2.1 兩種資料切法

- **依錄製段 5 折（主要結果）**：15 段走廊錄製分成 5 組，每組 3 段。第 k 折用第 k 組考試、第 k+1 組挑門檻（驗證）、其餘 9 段訓練；第 4 折的驗證繞回第 0 組（⟦ablation_package/scripts/rt_common.py#L53-L69⟧）。考試的錄製段，訓練時完全沒看過。
- **學長的切法**：每段錄製的前 80% 幀訓練、後 20% 測試；固定 150 輪、沒有驗證集（⟦ablation_package/scripts/ab_train_orig.py#L1-L3⟧、⟦ablation_package/scripts/ab_train_orig.py#L52-L56⟧）。同一段錄製前後幾乎一樣，等於考古題；而且門檻是在測試集上定的。
- **會議室 SF736**：只有這一間會議室、8 段錄製，從來不拿來訓練，用來看換一個房間會怎樣。因為只有一間，不能推論到「所有新房間」。''')
step('2.1 5 折切法圖', see='一張 15 列 × 5 欄的彩色格子圖：每一欄（折）有 3 格紅（考試）、3 格黃（驗證）、9 格綠（訓練）。',
     say='每一段錄製在 5 折裡剛好當 1 次考試、1 次驗證、3 次訓練。')
code(r'''#@title 2.1 依錄製段 5 折：每一段錄製在每一折扮演什麼角色
recs = [n for g in R.GROUPS for n in g]
M_ = np.zeros((len(recs), R.N_FOLDS))
for k in range(R.N_FOLDS):
    sp = R.fold_split(k)
    for j, n in enumerate(recs):
        M_[j, k] = 2 if n in sp['test'] else (1 if n in sp['val'] else 0)
from matplotlib.colors import ListedColormap
fig, ax = plt.subplots(figsize=(7, 5.5))
ax.imshow(M_, cmap=ListedColormap(['#9ccc65', '#ffd54f', '#e57373']), aspect='auto')
ax.set_xticks(range(R.N_FOLDS)); ax.set_xticklabels([f'第 {k} 折' for k in range(R.N_FOLDS)]); ax.set_yticks(range(len(recs))); ax.set_yticklabels(recs, fontsize=8)
ax.grid(False); ax.set_title('綠＝訓練、黃＝驗證（挑門檻、早停）、紅＝考試')
plt.tight_layout(); plt.show()
src(S_ + 'rt_common.py#L53-L69')''')

md(r'''## 2.2 公平比較的規則

1. **同樣的誤報率下比偵測率。** PD（偵測率）＝有人的格子被抓到的比例；PFA（誤報率）＝沒人的格子被誤判的比例。每個模型都在**驗證錄製段**上找出讓 PFA ＝ 1% 的門檻，再原封不動套到考試錄製段（⟦ablation_package/scripts/ab_compare.py#L58-L90⟧）。
2. **評分規則**（⟦ablation_package/scripts/rt_common.py#L216⟧）：規則 a＝偵測到的格子要剛好是標籤那一格（主要結果）；規則 c＝一整串連續被判有人的格子，只留分數最高的那一格當作一個偵測（⟦ablation_package/scripts/rt_common.py#L235-L265⟧），離標籤 ±2 格（±16.7 cm）內都算對。
3. **5 個種子**：每個設定 5 折 × 5 個隨機種子 ＝ 25 個模型。同一個種子下「變體 − M36」叫**配對差**。單位是 **pp（百分點）**：PD 從 54% 變成 57% 就是 +3 pp。
4. **95% 信賴區間（CI）**：只有 15 段考試錄製，所以用重複抽樣模擬「換一批錄製來考，差距大概落在哪個範圍」：15 段「抽出放回」重抽 2,000 次，每次重算配對差，取中間 95%。這個方法叫 bootstrap [9]（⟦ablation_package/scripts/ab_compare.py#L161-L162⟧、⟦ablation_package/scripts/ab_compare.py#L176-L182⟧）。CI 只反映錄製段之間的差異，不含種子之間的差異（⟦ablation_package/scripts/ab_compare.py#L15⟧）。
   - **CI 不含 0**：有差別的證據。
   - **CI 包含 0**：證據不足以說有差別，**不等於證明兩者一樣**。要說「一樣」，要事先定一個容許範圍，再看 CI 是否整個落在裡面（等效性檢定；3.1 下面有事後做的版本）。
5. **CFAR 也要調參**：CFAR 的參考格、保護格在驗證錄製段上挑 PD 最高的，門檻一樣定在 PFA 1%（⟦ablation_package/scripts/ab_cfar_tune.py#L36⟧、⟦ablation_package/scripts/ab_cfar_tune.py#L98-L125⟧）。學長論文的 CFAR 用固定的 18／6，沒有調。''')

md(r'''## 2.3 跑了多少模型''')
step('2.3 模型數和時間', see='一張 4 列的表：兩個階段 × 兩種切法的模型數和 A100 上的總訓練時間。',
     say='全部在 A100 主機的 CPU 上跑（每個模型 3 個執行緒，同時跑好幾個）。')
code(r'''#@title 2.3 A100 上訓練了多少模型
rows = []
for k, name, note in (('p1_runs', '第 1 階段：依錄製段', '含 M36 基準 25 個'), ('o1_runs', '第 1 階段：學長切法', '含 M36 重訓 5 個'),
                      ('p2_runs', '第 2 階段：依錄製段', ''), ('o2_runs', '第 2 階段：學長切法', '')):
    per = 25 if '依錄製段' in name else 5                                          # 依錄製段：5 折 × 5 種子；學長切法：5 種子
    d = T[k]; rows.append({'部分': name, '設定數': d.variant.nunique(), '預期（設定數 × ' + '每設定）': f'{d.variant.nunique()} × {per} = {d.variant.nunique() * per}',
                           '模型數': len(d), '每個模型平均（分鐘）': round(d.train_seconds.mean() / 60, 1),
                           '合計（模型・小時）': round(d.train_seconds.sum() / 3600, 1), '備註': note})
tb = pd.DataFrame(rows).set_index('部分'); display(tb)
print(f'合計 {tb["模型數"].sum()} 個模型，{tb["合計（模型・小時）"].sum():.0f} 模型・小時（同時跑多個，實際花的時間比這少很多）')
src(E_ + 'runs_A100.csv', E_ + 'origsplit/runs_origsplit_A100.csv', E_ + 'phase2/runs_A100.csv', E_ + 'origsplit_phase2/runs_origsplit_A100.csv',
    S_ + 'ab_train.py#L104-L110（train_seconds 怎麼記）')''')

md(r'''## 2.4 程式怎麼實作：整條流程

整個消融實驗是 4 支程式串起來的。每個「變體 × 折 × 種子」是一個獨立的訓練工作，彼此不共用任何東西：

| 步驟 | 程式 | 做什麼 | 產出 |
|---|---|---|---|
| ① 排工作 | ⟦ablation_package/scripts/ab_launch.py#L30-L33⟧ | 變體 × 5 折 × 5 種子排成工作清單；同時跑好幾個，已完成（有 DONE 檔）的跳過 | 每個工作一個 log |
| ② 訓練一個模型 | ⟦ablation_package/scripts/ab_train.py#L40-L59⟧ | 讀這個變體的設定 → 依折切資料 → 算特徵和訓練標籤 → 建模型 | — |
| | ⟦ablation_package/scripts/ab_train.py#L70-L88⟧ | 訓練；每一輪結束在驗證錄製段算「PFA 1% 時的 PD」，20 輪沒進步就停，留最好的那一輪 | — |
| | ⟦ablation_package/scripts/ab_train.py#L93-L101⟧ | 存模型，並把驗證、考試、會議室每一幀每一格的分數存下來 | `pred_*.npy`、`y_*.npy` |
| ③ 定門檻、計數 | ⟦ablation_package/scripts/ab_compare.py#L58-L90⟧ | 在驗證錄製段的分數上找「實際 PFA ＝ 1%」的門檻（⟦ablation_package/scripts/rt_common.py#L295-L306⟧），原封不動套到考試錄製段和會議室，逐段記下命中數、目標數、誤報數、非目標格數 | `counts.csv` |
| ④ 彙總、重抽樣 | ⟦ablation_package/scripts/ab_compare.py#L125-L138⟧、⟦ablation_package/scripts/ab_compare.py#L161-L195⟧ | 每個種子把 15 段考試錄製的計數加總成 PD；同種子「變體 − M36」平均成配對差；15 段重抽 2,000 次得到 95% CI | `table_ablation.csv` |

三個實作上的細節（審稿人可能會問）：
- **評估標準不跟著變體改**：C1、C2 只換「訓練標籤」；早停、定門檻、計數一律用學長原本的 ±3 格峰值標籤（⟦ablation_package/scripts/ab_train.py#L1-L4⟧、⟦ablation_package/scripts/ab_common.py#L200-L210⟧）。
- **可重現**：每個工作固定隨機種子，並開啟 TensorFlow 的決定性運算（⟦ablation_package/scripts/ab_train.py#L48-L49⟧）。
- **M36 本身沒有改寫**：設定和基準完全相同時，直接呼叫學長的 `create_model`（⟦ablation_package/scripts/ab_common.py#L214-L218⟧）；從 IQ 重算的特徵和學長的 `.mat` 逐位元相同。''')
step('2.4 流程圖', see='一張由左到右、兩排方塊的流程圖，從「雷達錄製段」到「Colab 讀結果檔」。')
code(r'''#@title 2.4 整條流程（一個方塊＝一步，括號是程式）
steps_ = [('雷達錄製段\n15 段走廊＋8 段會議室', 'IQ → 功率'), ('切資料\n折 k：考試／驗證／訓練', 'rt_common.fold_split'),
          ('依變體設定\n算特徵、訓練標籤', 'ab_common.assemble'), ('建模型', 'ab_common.build_model'),
          ('訓練＋早停\n（驗證 PD @ PFA 1%）', 'ab_train.py'), ('存分數\npred_val/test/sf736', 'ab_train.py'),
          ('驗證集定門檻\n實際 PFA = 1%', 'rt_common.threshold_at_pfa'), ('套到考試段、會議室\n逐段計數', 'ab_compare.one'),
          ('每種子加總 → PD\n配對差、重抽 2,000 次', 'ab_compare.py'), ('結果檔\ncounts.csv、table_ablation.csv', 'expected/'),
          ('這本 Colab\n只讀結果檔', '')]
fig, ax = plt.subplots(figsize=(15, 4.2)); ax.axis('off'); ax.set_xlim(0, 6); ax.set_ylim(0, 2.2)
for j, (t_, s_) in enumerate(steps_):
    r_, c_ = divmod(j, 6); x0 = c_ if r_ == 0 else 5 - c_; y0 = 1.25 if r_ == 0 else 0.15
    ax.add_patch(FancyBboxPatch((x0 + 0.06, y0), 0.86, 0.75, boxstyle='round,pad=0.02', fc='#e3f2fd' if j < 6 else '#fff3e0', ec='0.4'))
    ax.text(x0 + 0.49, y0 + 0.47, t_, ha='center', va='center', fontsize=8.5); ax.text(x0 + 0.49, y0 + 0.1, s_, ha='center', va='center', fontsize=7, color='tab:blue')
    if j < len(steps_) - 1:
        r2, c2_ = divmod(j + 1, 6); x1 = c2_ if r2 == 0 else 5 - c2_
        if r2 == r_:
            ax.annotate('', (x1 + (0.06 if r_ == 0 else 0.92), y0 + 0.37), (x0 + (0.92 if r_ == 0 else 0.06), y0 + 0.37), arrowprops=dict(arrowstyle='->'))
        else:
            ax.annotate('', (x1 + 0.49, 0.9), (x0 + 0.49, 1.25), arrowprops=dict(arrowstyle='->'))
ax.text(0.06, 2.12, '藍底：每個「變體 × 折 × 種子」各做一次（ab_train.py）　橘底：每個變體做一次（ab_compare.py）', fontsize=9)
plt.show()
src(S_ + 'ab_launch.py#L30-L33', S_ + 'ab_train.py#L40-L101', S_ + 'ab_compare.py#L58-L90', S_ + 'ab_compare.py#L161-L195')''')
step('2.4 變體設定表', see='第一行印出 M36 的設定（feat 和 arch 兩組），下面一張 20 列的表：每個變體改了哪幾個設定、每格輸入幾個數字、會走到建模型程式的哪一段。',
     say='重點：一個變體在程式裡就是一組設定，只改一兩個值，其他全部和 M36 一樣。這張表是當場從程式讀出來的，不是手打的。')
code(r'''#@title 2.4 每個變體在程式裡＝一組設定（當場讀 ab_common.VARIANTS）
print('M36 的設定  feat =', A.BASE_FEAT, '\n            arch =', A.BASE_ARCH)
REC = {'lstm': 'LSTM×2', 'rnn': 'SimpleRNN×2', 'gru': 'GRU×2', 'tddense': '逐格 Dense×2', 'none': '（沒有）'}
rows = []
for v, cfg in A.VARIANTS.items():
    if v not in PARAMS:
        continue
    f_, a_ = cfg['feat'], cfg['arch']
    dfe = [f'{k}: {A.BASE_FEAT[k]} → {x}' for k, x in f_.items() if x != A.BASE_FEAT[k]]
    dar = [f'{k}: {A.BASE_ARCH[k]} → {x}' for k, x in a_.items() if x != A.BASE_ARCH[k]]
    if a_ == A.BASE_ARCH:
        path = '學長的 create_model' + ('（只改輸入維度）' if A.n_features(f_) != R.N_FEAT else '')
    else:
        path = f"自建：{REC[a_['rec']]}" + (' → Flatten＋Dense' if a_['head'] == 'flatten' else f" → 每格共用 Dense {a_['head_units']}")
    rows.append({'代號': v, '改了特徵 feat': '；'.join(dfe) or '—', '改了網路 arch': '；'.join(dar) or '—',
                 '每格輸入幾個數字': A.n_features(f_), '建模型走哪一段': path})
display(pd.DataFrame(rows).set_index('代號'))
src(S_ + 'ab_common.py#L33-L38（M36 的設定）', S_ + 'ab_common.py#L41-L66（19 個變體）', S_ + 'ab_common.py#L68-L69（輸入維度 = (W+1)·K）')''')

md(r'''## 2.5 一個設定怎麼變成一個模型

下面這格把 `build_model` 的程式原樣印出來（含行號）。讀法：
- `arch` 和 M36 一樣 → 直接用學長的 `create_model`（第 217–225 行）。A2、B2 只改輸入維度，也走這裡。
- `rec` 決定前兩層：`lstm`／`rnn`／`gru` 是遞迴層，`tddense` 是逐格 Dense（Keras 的 Dense 作用在最後一軸，所以 56 格共用同一份權重），`none` 是不要這兩層（B1d）。
- `bn`、`tanh` 決定遞迴層後面要不要 BN 和 tanh（B3a、B3b）。
- `head` 決定輸出層：`flatten` 是 M36 的 Flatten＋Dense 56；`cell` 是每格共用的 Dense，最後每格一個 sigmoid（B4、B4b、B1d）。

**輸入那一側（特徵）的實作細節**：
- **B2 多幀怎麼接**：每格的 19 個數字後面，依序接上前 1、2、…、K−1 幀同一格的 19 個數字，所以 K=8 時每格是 19 × 8 ＝ 152 個（⟦ablation_package/scripts/ab_common.py#L187-L198⟧）。錄製段開頭不足 K−1 幀的地方補 0。
- **不跨錄製段**：特徵是每段錄製**各自**算完才串起來（⟦ablation_package/scripts/ab_common.py#L200-L210⟧），所以前幾幀永遠來自同一段錄製。
- **縮放用的統計值只來自訓練錄製段**：A1a、A1b 要用整體的最大最小值或平均標準差，只用這一折的 9 段訓練錄製算（⟦ablation_package/scripts/ab_train.py#L52⟧、⟦ablation_package/scripts/ab_common.py#L157-L166⟧），再套到驗證、考試和會議室。M36 的每幀 min-max 不需要統計值。''')
step('2.5 建模型的程式', see='一段約 43 行、有行號的 Python 程式（第 214 行開始）。',
     say='不用逐行講，指三個地方：rec 那一段（換 LSTM）、bn/tanh 那兩個 if（B3）、head 的 if/else（B4）。')
code(r'''#@title 2.5 build_model 原樣印出（ablation_package/scripts/ab_common.py）
import inspect
lines_, start_ = inspect.getsourcelines(A.build_model)
print(''.join(f'{start_ + i:4d}  {l}' for i, l in enumerate(lines_)))
src(S_ + 'ab_common.py#L214-L256', S_ + 'rt_common.py#L116-L140（學長的 create_model）')''')
step('2.5 實際建出的模型', wait='約 20 秒（第一次要載入 TensorFlow）。',
     see='6 段小表（M36、B1a、B1c、B1d、B4、B2 K=8），每段第一行寫「合計 … 個參數（A100：…，相同）」。',
     say='指形狀那一欄：M36 的 LSTM 輸出是 (56, 10)，每一格都有輸出；Flatten 後變 560；最後 56 個分數。B1d、B4 沒有 Flatten，最後是每格一個數字再排成 56。B2 K=8 只有輸入變成 152，其他和 M36 一樣。')
code(r'''#@title 2.5 （續）實際建出 M36 和 6 個變體，印出每一層的輸出形狀和參數量
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3'); os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')     # 只建模型、不訓練，用 CPU 就好
import tensorflow as tf
def layer_table(v):
    cfg = A.VARIANTS[v]; m = A.build_model(cfg['arch'], A.n_features(cfg['feat']))
    rows_ = [{'層': l.__class__.__name__, '輸出形狀（不含批次）': str(tuple(l.output.shape[1:])), '參數': l.count_params()} for l in m.layers]
    return pd.DataFrame(rows_), m.count_params()
for v in ['base', 'B1a_tddense', 'B1c_gru', 'B1d_mlp', 'B4_cellhead', 'B2_K8']:
    tb_, n_ = layer_table(v)
    tb_ = tb_[~tb_['層'].isin(['Dropout'])]       # Dropout 不改形狀、沒有參數，省略
    print(f'\n■ {NAMES[v]}：合計 {n_} 個參數（A100：{PARAMS[v]}，' + ('相同' if n_ == PARAMS[v] else '不同！') + '）')
    print(tb_.to_string(index=False))
print(f'\n（這裡用的 TensorFlow 版本：{tf.__version__}；A100 訓練時是 2.11.0。形狀和參數量不受版本影響）')
src(S_ + 'ab_common.py#L214-L256', E_ + 'params.json', E_ + 'phase2/params.json')''')


md(r'''## 2.6 從計數檔重算一次，和結果表對答案

**計分的定義**（⟦ablation_package/scripts/rt_common.py#L220-L233⟧、⟦ablation_package/scripts/rt_common.py#L268-L287⟧）：
- **目標**：每一幀每一個人一個目標格。通常是峰值標籤那一格；如果名目格 ±3 格內沒有峰值標籤，就用名目格。$n_t$ ＝ 目標總數，$n_{neg}$ ＝ 其餘格子數。
- **偵測**：分數 $\ge$ 門檻的格子（等於門檻也算）。規則 a：偵測格和目標格同一格才算命中；規則 c：先把連續的偵測合併成一個（同分取最左邊那格，⟦ablation_package/scripts/rt_common.py#L235-L247⟧），再一對一配對，距離 ≤ 2 格才算，距離近的先配（⟦ablation_package/scripts/rt_common.py#L250-L265⟧）。
- **定門檻**（⟦ablation_package/scripts/rt_common.py#L295-L306⟧）：在驗證錄製段上，用 800 個候選門檻（⟦ablation_package/scripts/rt_common.py#L323⟧）各算一次 PFA；找到 PFA 剛好跨過 1% 的兩個相鄰候選，在兩者之間線性內插。規則 c 比較慢，用從中抽出的 160 個候選（⟦ablation_package/scripts/ab_compare.py#L48-L55⟧）。
- **一個種子的走廊 PD**（5 折的考試錄製段合起來，共 15 段 $r$）：
  $$\mathrm{PD}_s = \frac{\sum_{r} tp_{s,r}}{\sum_{r} n_{t,s,r}}, \qquad \mathrm{PFA}_s = \frac{\sum_r fp_{s,r}}{\sum_r n_{neg,s,r}}$$
  是先把命中數、目標數加總再相除，不是 15 個比例的平均。
- **配對差**：$\Delta = \frac{1}{5}\sum_{s=1}^{5}\left(\mathrm{PD}^{\text{變體}}_s - \mathrm{PD}^{\text{M36}}_s\right)$。
- **重抽樣**：從 15 段抽出放回抽 15 段（同一組抽樣同時用在變體和 M36、5 個種子），用抽到的錄製段重算 $\Delta$；重複 2,000 次，取第 2.5 和第 97.5 百分位當 95% CI [9]。

為了確認 ④ 的彙總和重抽樣真的照上面的規則做，這一格只用 `counts.csv`（③ 的產出），用另一種寫法重算「M36 和 B2 K=8 的走廊 PD、配對差、95% CI」，再和 `table_ablation.csv` 比。上面那張小表是 `counts.csv` 長什麼樣子：一列是一個模型在一段考試錄製上的計數；`thr` 是在驗證錄製段上定出來的門檻。''')
step('2.6 重算對答案', wait='約 10 秒。', see='一張 4 列的計數表，一張「結果表 vs 重算」的對照表，最後一行 `全部相同`。',
     say='這證明結果表的數字可以從最原始的計數一步一步算回來。')
code(r'''#@title 2.6 從 counts.csv 重算 M36 與 B2 K=8（PFA 1%、規則 a）
c2 = T['c2'][(T['c2'].part == 'test') & (T['c2'].rule == 'a_per_cell')]
display(c2[(c2.variant == 'base') & (c2.seed == 1) & (c2.fold == 0)][['variant', 'fold', 'seed', 'recording', 'thr', 'tp', 'nt', 'fp', 'neg']].set_index('recording'))
recs = sorted(c2.recording.unique()); seeds = sorted(c2.seed.unique())


def mat(v, col):      # (種子, 錄製段) 的計數表
    return c2[c2.variant == v].pivot_table(index='seed', columns='recording', values=col, aggfunc='sum').loc[seeds, recs].to_numpy(float)


rng = np.random.default_rng(0)                                                    # 和 ab_compare.py 一樣的種子
Wb = np.array([np.bincount([recs.index(n) for n in rng.choice(recs, len(recs), replace=True)], minlength=len(recs)) for _ in range(2000)])
pd_b, pd_k = mat('base', 'tp').sum(1) / mat('base', 'nt').sum(1), mat('B2_K8', 'tp').sum(1) / mat('B2_K8', 'nt').sum(1)
boot = ((mat('B2_K8', 'tp') @ Wb.T) / (mat('B2_K8', 'nt') @ Wb.T) - (mat('base', 'tp') @ Wb.T) / (mat('base', 'nt') @ Wb.T)).mean(0)
lo, hi = np.percentile(boot, [2.5, 97.5])
t2 = T['p2'][T['p2'].rule == 'a_per_cell'].set_index('variant')
chk = pd.DataFrame({'結果表': [t2.loc['base', 'PD_pct'], t2.loc['B2_K8', 'PD_pct'], t2.loc['B2_K8', 'diff_pp'], t2.loc['B2_K8', 'diff_CI95_lo'], t2.loc['B2_K8', 'diff_CI95_hi']],
                    '從計數重算': np.round([100 * pd_b.mean(), 100 * pd_k.mean(), 100 * (pd_k - pd_b).mean(), 100 * lo, 100 * hi], 2)},
                   index=['M36 走廊 PD (%)', 'B2 K=8 走廊 PD (%)', '配對差 (pp)', '95% CI 下界', '95% CI 上界'])
display(chk)
print('全部相同' if np.allclose(chk['結果表'], chk['從計數重算'], atol=0.006) else '有不同！')
print('\n---- 定門檻的程式（rt_common.threshold_at_pfa）----')
lines_, start_ = inspect.getsourcelines(R.threshold_at_pfa); print(''.join(f'{start_ + i:4d}  {l}' for i, l in enumerate(lines_)))
src(E_ + 'phase2/counts.csv', E_ + 'phase2/table_ablation.csv', S_ + 'ab_compare.py#L125-L138（每個種子加總）', S_ + 'ab_compare.py#L161-L182（重抽樣）', S_ + 'rt_common.py#L295-L306（定門檻）')''')

# ================================================================ 3 第 1 階段
md(r'''---
# 3. 第 1 階段結果：換網路結構、輸出層、縮放方式

表格的每個欄位在 Drive「消融實驗/第1階段/02_結果表」的〈結果表說明〉裡有完整定義。''')

code_show_table = r'''
def show(tb, vs, rule='a_per_cell'):
    t = tb[tb.rule == rule].set_index('variant').loc[['base'] + vs]
    out = pd.DataFrame({'變體': [NAMES[v] for v in t.index], '參數': t.params,
                        '走廊 PD (%)': t.PD_pct.map('{:.2f}'.format) + ' ± ' + t.PD_sd.map('{:.2f}'.format), '實際 PFA (%)': t.PFA_pct,
                        '配對差 (pp)': t.diff_pp, '5 種子中變好': t.seeds_better,
                        '95% CI': ['—' if v == 'base' else f'[{a:.2f}, {b:.2f}]' for v, a, b in zip(t.index, t.diff_CI95_lo, t.diff_CI95_hi)],
                        '會議室 PD (%)': t.SF736_PD_pct.map('{:.2f}'.format) + ' ± ' + t.SF736_PD_sd.map('{:.2f}'.format)})
    bh = T['ph_fdr_bh'][T['ph_fdr_bh'].rule == rule].set_index('variant')
    out['BH 校正後 p（事後）'] = ['—' if v == 'base' else f"{bh.loc[v, 'p_BH']:.3f}" for v in t.index]
    display(out.set_index('變體'))


def forest(tb, vs, title, xlim=None, rule='a_per_cell'):
    t = tb[tb.rule == rule].set_index('variant').loc[vs]; y = np.arange(len(vs))
    sig = [(lo > 0) or (hi < 0) for lo, hi in zip(t.diff_CI95_lo, t.diff_CI95_hi)]
    col = ['tab:green' if s and d > 0 else ('tab:red' if s else 'tab:gray') for s, d in zip(sig, t.diff_pp)]
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(vs) + 1.2))
    for yy, d, lo, hi, c in zip(y, t.diff_pp, t.diff_CI95_lo, t.diff_CI95_hi, col):
        ax.plot([lo, hi], [yy, yy], c=c, lw=2); ax.plot(d, yy, 'o', c=c)
    ax.axvline(0, c='k', ls='--', lw=0.8); ax.set_yticks(y); ax.set_yticklabels([NAMES[v] for v in vs]); ax.invert_yaxis()
    ax.set_xlabel('配對差：變體 − M36（pp，走廊，PFA 1%）'); ax.set_title(title + '（綠／紅＝95% CI 不含 0；灰＝CI 包含 0，證據不足、不等於沒差；未做多重比較校正）', fontsize=9)
    if xlim:
        ax.set_xlim(*xlim)
    plt.tight_layout(); plt.show()
'''
SRC_P1 = "src(E_ + 'table_ablation.csv', S_ + 'ab_compare.py#L161-L195（產生這張表）', E_ + 'posthoc/fdr_bh.csv（BH 欄）', 'ablation_package/posthoc/posthoc_from_counts.py#L33-L52（BH 校正，事後）')"
SRC_P2 = "src(E_ + 'phase2/table_ablation.csv', S_ + 'ab_compare.py#L161-L195（產生這張表）', E_ + 'posthoc/fdr_bh.csv（BH 欄）', 'ablation_package/posthoc/posthoc_from_counts.py#L33-L52（BH 校正，事後）')"
step('3.1 第 1 階段結果表', see='一張 9 列的表，M36 走廊 PD 54.34 ± 2.59。',
     say='8 個變體的 CI 全部包含 0。換掉 LSTM（B1a、B1b、B1c）走廊上沒有觀察到顯著差別；但「CI 包含 0」只是證據不足，不是證明一樣（3.2 下面的表）。最右欄 BH 是事後補的多重比較校正。')
code(r'''#@title 3.1 第 1 階段：規則 a 的結果表
''' + code_show_table.strip('\n') + r'''


show(T['p1'], V1)
''' + SRC_P1)
step('3.2 第 1 階段配對差圖', see='每個變體一條橫線（95% CI）和一個點，全部是灰色，都跨過虛線 0。下面一張 3 列的小表（B1a、B1b、B1c 的 90% CI）。',
     say='小表是事後做的等效性檢查：把 LSTM 換掉之後，差距的 90% CI 落在 ±2～±3 pp 以內。所以能說的是「差距大概不超過 2～3 個百分點」，不是「完全一樣」。容許範圍是看過結果才定的，論文要標成事後分析。')
code(r'''#@title 3.2 配對差與 95% CI；B1 的等效性檢查（事後）
forest(T['p1'], V1, '第 1 階段')
eq = T['ph_equivalence_b1'][T['ph_equivalence_b1'].rule == 'a_per_cell'].set_index('variant')
display(pd.DataFrame({'配對差 (pp)': eq.diff_pp, '90% CI': [f'[{a}, {b}]' for a, b in zip(eq.CI90_lo, eq.CI90_hi)],
                      '90% CI 落在 ±? pp 以內': eq.smallest_margin_pp, '在 ±2 pp 內': eq.within_2pp, '在 ±3 pp 內': eq.within_3pp}).rename(index=NAMES))
''' + SRC_P1 + r'''
src(E_ + 'posthoc/equivalence_b1.csv', 'ablation_package/posthoc/equivalence_from_counts.py（10,000 次重抽；90% CI ＝ 兩個單邊檢定 α = 0.05；事後）')''')
step('3.3 走廊 vs 會議室，和 CFAR 比', wait='約 20 秒（會議室要重抽樣）。',
     see='長條圖：藍色走廊、橘色會議室；虛線是調參後的 CA-CFAR。下面依序是：CFAR 小表、每一折 CA-CFAR 挑到的視窗、M36 − CA-CFAR 的配對差、會議室的 PD／實際 PFA／CI 表。',
     say='三個重點：(1) CFAR 調參後走廊 56.9%、會議室 39.0%，M36 − CA-CFAR 的 CI 很寬而且包含 0，所以只能說「M36 沒有比調參 CFAR 好」，不能說「一樣」；學長論文的「M36 遠勝 CFAR」是和固定 18/6 的 CFAR 比。(2) 會議室裡 B4／B4b 比 M36 高 12～13 pp，8 段重抽的 CI 不含 0，而且實際 PFA 沒有變高（看 PFA 欄）。(3) 但會議室只有 SF736 一間、8 段錄製；B4／B4b 和調參 CA-CFAR 比，CI 包含 0。')
code(r'''#@title 3.3 走廊與會議室的 PD，和 CFAR 比；會議室的實際 PFA 與 CI
t = T['p1'][T['p1'].rule == 'a_per_cell'].set_index('variant').loc[['base'] + V1]; x = np.arange(len(t))
cf = T['p1_cfar'].set_index(['kind', 'setting'])
fig, ax = plt.subplots(figsize=(13, 4.5))
ax.bar(x - 0.2, t.PD_pct, 0.4, yerr=t.PD_sd, capsize=3, label='走廊（考試錄製段）')
ax.bar(x + 0.2, t.SF736_PD_pct, 0.4, yerr=t.SF736_PD_sd, capsize=3, label='會議室 SF736（沒訓練過）')
ax.axhline(cf.loc[('CA', 'tuned'), 'corridor_PD_pct'], c='tab:blue', ls='--', lw=1, label=f"CA-CFAR 調參：走廊 {cf.loc[('CA', 'tuned'), 'corridor_PD_pct']}%")
ax.axhline(cf.loc[('CA', 'tuned'), 'sf736_PD_pct'], c='tab:orange', ls='--', lw=1, label=f"CA-CFAR 調參：會議室 {cf.loc[('CA', 'tuned'), 'sf736_PD_pct']}%")
ax.set_xticks(x); ax.set_xticklabels([NAMES[v] for v in t.index], rotation=30, ha='right'); ax.set_ylabel('PD (%)，PFA 1%，規則 a'); ax.legend(fontsize=8, ncol=2)
plt.tight_layout(); plt.show()
c = T['p1_cfar'].copy(); c['設定'] = c.setting.map({'tuned': '在驗證集上調參', 'default_18_6': '固定 18/6（學長）'})
display(c.rename(columns={'kind': 'CFAR', 'corridor_PD_pct': '走廊 PD (%)', 'corridor_PFA_pct': '實際 PFA (%)', 'sf736_PD_pct': '會議室 PD (%)'})
         .set_index(['CFAR', '設定']).drop(columns='setting'))
pf = T['p1_cfar_fold']; ca = pf[(pf.kind == 'CA') & (pf.setting == 'tuned')]
print('CA-CFAR 每一折挑到的（參考格／保護格）：', ', '.join(f'{r}/{g}' for r, g in zip(ca.ref, ca.guard)))
src(E_ + 'table_ablation.csv', E_ + 'table_cfar_tuned.csv', E_ + 'table_cfar_tuned_per_fold.csv', S_ + 'ab_cfar_tune.py#L98-L149（調參和寫表）')

# ---- 走廊：M36 − CA-CFAR 的配對差（同一批 15 段考試錄製重抽樣）
rows = []
for rule, lab in (('a_per_cell', '規則 a'), ('c_merge_tol2', '規則 c')):
    dd = pd.read_csv(EXP / 'cfar_mf' / f'compare_{rule}_all' / 'table_cfar_mf_diff.csv')
    r_ = dd[dd.comparison.str.startswith('M36 − CA-CFAR 1 幀')].iloc[0]
    rows.append({'規則': lab, '走廊 PD 配對差 M36 − 調參 CA-CFAR (pp)': r_.diff_pp, '95% CI': f'[{r_.CI95_lo:.2f}, {r_.CI95_hi:.2f}]'})
display(pd.DataFrame(rows).set_index('規則'))
src(E_ + 'cfar_mf/compare_a_per_cell_all/table_cfar_mf_diff.csv（M36 − CA-CFAR 1 幀那一列）', E_ + 'cfar_mf/compare_c_merge_tol2_all/table_cfar_mf_diff.csv', S_ + 'ab_cfar_mf_compare.py#L100-L119')

# ---- 會議室：實際 PFA，和 M36 比的配對差（8 段會議室錄製重抽 2,000 次，當場從 counts.csv 算）
sf = T['c1'][(T['c1'].part == 'sf736') & (T['c1'].rule == 'a_per_cell')]
srec = sorted(sf.recording.unique()); seeds = sorted(sf.seed.unique())
rng = np.random.default_rng(0)
Ws = np.array([np.bincount([srec.index(n) for n in rng.choice(srec, len(srec), replace=True)], minlength=len(srec)) for _ in range(2000)])


def sf_pd(v, W):        # 每個種子：每一折 8 段加總成 PD，再對 5 折平均（和 ab_compare.py 的 sf736_per_seed 相同）
    g = sf[sf.variant == v]
    tp = g.pivot_table(index=['seed', 'fold'], columns='recording', values='tp', aggfunc='sum').loc[:, srec].to_numpy(float)
    nt = g.pivot_table(index=['seed', 'fold'], columns='recording', values='nt', aggfunc='sum').loc[:, srec].to_numpy(float)
    with np.errstate(invalid='ignore', divide='ignore'):
        return (tp @ W.T / (nt @ W.T)).reshape(len(seeds), -1, W.shape[0]).mean(1)      # (種子, 重抽次數)


one_ = np.ones((1, len(srec)))
pfa_sf = T['ph_sf736_test_pfa'][T['ph_sf736_test_pfa'].part == 'sf736'].drop_duplicates('variant').set_index('variant').PFA_pct
mr = T['ph_meeting_room_vs_cfar'][T['ph_meeting_room_vs_cfar'].rule == 'a_per_cell'].set_index('method')
b0, b0b = sf_pd('base', one_), sf_pd('base', Ws)
rows = []
for v in ['base'] + V1:
    d_ = (sf_pd(v, one_) - b0).mean(); bd = np.nanmean(sf_pd(v, Ws) - b0b, 0); bd = bd[~np.isnan(bd)]
    rows.append({'變體': NAMES[v], '會議室 PD (%)': round(100 * sf_pd(v, one_).mean(), 2), '會議室實際 PFA (%)': round(pfa_sf[v], 3),
                 '和 M36 的配對差 (pp)': '—' if v == 'base' else round(100 * d_, 2),
                 '95% CI（8 段重抽）': '—' if v == 'base' else f'[{100 * np.percentile(bd, 2.5):.2f}, {100 * np.percentile(bd, 97.5):.2f}]',
                 '和調參 CA-CFAR 的差 [95% CI]': f"{mr.loc[v, 'diff_vs_CA_tuned_pp']} [{mr.loc[v, 'CI_lo']}, {mr.loc[v, 'CI_hi']}]" if v in mr.index else ''})
display(pd.DataFrame(rows).set_index('變體'))
print(f"調參 CA-CFAR 在會議室：PD {mr.loc['CA-CFAR tuned', 'PD_pct']}%，實際 PFA {mr.loc['CA-CFAR tuned', 'PFA_pct']}%")
src(E_ + 'counts.csv（會議室的計數；配對差和 CI 是這一格當場算的，事後分析）', E_ + 'posthoc/sf736_test_pfa.csv', E_ + 'posthoc/meeting_room_vs_cfar.csv',
    'ablation_package/posthoc/posthoc_from_counts.py#L53-L87（和 CA-CFAR 比的重抽樣）', 'ablation_package/posthoc/sf736_test_pfa.py')''')
md(r'''**可能的物理解釋（假設，沒有直接驗證）**：調參後的 CA-CFAR 每一折都挑很寬的視窗（40～54 個參考格，每邊 20～27 格，約 1.7～2.25 m）、保護格 0。一般 CFAR 會留保護格，避免人的回波混進背景估計 [10, 第 7 章]。一個可能的解釋是：如果參考格的背景功率彼此獨立、分布相同，用 $N$ 格平均，估計值的變異數是單格的 $1/N$，所以視窗越寬背景估得越穩；在這批扣過背景、大部分格子沒有人的資料裡，這個好處可能大於「人的回波混進來」的壞處。實際上相鄰格常常相關，也可能有別的人或雜波，獨立的假設不一定成立；這份資料也沒有把多人錄製分開看。另外，參考格的範圍是放寬兩次才到 54 的（第 7 段揭露）。''')

md(r'''## 3.4 距離平移測試（事後分析）

**觀察**：0.5 m 那段錄製（一個人站在 0.5 m），所有「跨距離格混合資訊」的網路 PD 都是 0；只有逐格 MLP（B1d）和 CFAR 幾乎全中。

**測試方法**（⟦ablation_package/posthoc/ab_rangeshift.py#L1-L17⟧）：不重新訓練，把考試錄製段的功率剖面整段沿距離平移 $s$ 格（1 格 ＝ 8.33 cm），標籤也跟著平移，用**同一個模型、同一個門檻**重新預測。從另一端繞回來的 $|s|$ 格不計分。平移 0 格時和主表的計數 1050／1050 完全相同（⟦ablation_package/expected/posthoc/check_s0.txt|check_s0.txt⟧）。''')
step('3.4 距離平移', see='一張 0.5 m 錄製各變體 PD 的小表；兩張折線圖：橫軸是平移多少公尺，縱軸是 0.5 m 和 3 m 那兩段錄製的 PD。',
     say='M36 把 0.5 m 的人往遠處移 0.5 m，PD 從 0 變成約 99%；把 3 m 的人往遠處移，PD 變 0。CFAR 不管怎麼移都差不多。一個可能的解釋：會跨格混合資訊的網路學到了「人通常出現在哪幾格」。這是假設；平移是人造的，真實回波的強度會隨距離改變。')
code(r'''#@title 3.4 0.5 m 錄製的 PD，以及平移後的 PD（規則 a）
z = T['ph_recording_0_5m_by_variant']; z = z[z.rule == 'a_per_cell'].set_index('variant')
display(pd.DataFrame({'0.5 m 錄製的 PD (%)': z.PD_pct, '命中／目標': z.tp.astype(str) + '／' + z.nt.astype(str)}, index=z.index).rename(index=lambda v: NAMES.get(v, v)).T)
sh = T['ph_shift_summary']; sh = sh[sh.rule == 'a_per_cell']
SHOW = {'base': 'M36', 'B4b_cellhead174': 'B4b 逐格共用輸出（加寬）', 'B1d_mlp': 'B1d 逐格 MLP', 'A2_W0': 'A2 參考格 0', 'CFAR_CA_tuned': 'CA-CFAR 調參'}
fig, axs = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
for ax, col, ttl in zip(axs, ['PD_0_5m', 'PD_3m'], ['0.5 m 那段錄製', '3 m 那段錄製']):
    for v, lab in SHOW.items():
        g = sh[sh.variant == v].sort_values('shift_m')
        ax.plot(g.shift_m, g[col], 'o-', lw=3 if v == 'base' else 1.4, ls='--' if v.startswith('CFAR') else '-', label=lab)
    ax.set_title(ttl); ax.set_xlabel('平移（m，正＝往遠處）'); ax.axvline(0, c='k', lw=0.6)
axs[0].set_ylabel('PD (%)，規則 a，門檻不變'); axs[1].legend(fontsize=8)
plt.tight_layout(); plt.show()
b = sh[sh.variant == 'base'].set_index('shift'); c_ = sh[sh.variant == 'CFAR_CA_tuned'].set_index('shift')
print(f"M36：0.5 m 錄製 平移 0 → {b.loc[0, 'PD_0_5m']}%，往遠處平移 0.5 m → {b.loc[6, 'PD_0_5m']}%；3 m 錄製 平移 0 → {b.loc[0, 'PD_3m']}%，往遠處 0.5 m → {b.loc[6, 'PD_3m']}%")
print(f"CA-CFAR 調參：0.5 m 錄製 {c_.PD_0_5m.min()}～{c_.PD_0_5m.max()}%（不論怎麼平移）")
src(E_ + 'posthoc/recording_0_5m_by_variant.csv', 'ablation_package/posthoc/posthoc_from_counts.py#L118-L126', E_ + 'posthoc/shift_summary.csv', 'ablation_package/posthoc/ab_rangeshift.py#L58-L64（平移）')''')


# ================================================================ 4 第 2 階段
md(r'''---
# 4. 第 2 階段結果：換 CFAR 視窗、多幀輸入、BN／tanh、標籤

多幀輸入 B2 的做法（K ＝ 總共看幾幀，含這一幀）：每格再接上前 K−1 幀的同樣 19 個數字，只看過去（⟦ablation_package/scripts/ab_common.py#L187-L198⟧）。表格欄位的定義見 Drive「消融實驗/第2階段/02_結果表」的〈結果表說明〉。''')
step('4.1 第 2 階段結果表', see='一張 12 列的表。只有 B2 多幀 K=8 的 CI 兩端都是正數 [1.14, 5.29]。',
     say='多幀 K=8 是 19 個變體裡唯一穩定比 M36 好的（+3.3 pp，5 個種子都變好；BH 校正後仍 < 0.05），但會議室沒有變好。保護格 0、拿掉 tanh 的 CI 剛好不含 0，但 BH 校正後都不到 0.05，要保守看。C1、C2 的負值最大，但它們訓練用的標籤和評分用的標籤不一樣（4.3）。')
code(r'''#@title 4.1 第 2 階段：規則 a 的結果表
show(T['p2'], V2)
''' + SRC_P2)
step('4.2 第 2 階段配對差圖', see='B2 K=8 是綠色；保護格 0、拿掉 tanh、拿掉 BN＋tanh 是紅色；C1、C2 在畫面左邊很遠（被切掉）。',
     say='先打預防針：紅色只代表 95% CI 不含 0，這張圖沒有做多重比較校正；校正後的結果看 4.1 表的 BH 欄。')
code(r'''#@title 4.2 配對差與 95% CI（C1、C2 超出畫面，數字見上表）
forest(T['p2'], V2, '第 2 階段', xlim=(-8, 7))
''' + SRC_P2)
step('4.3 規則 c 再看一次', see='一張 12 列的表（規則 c）。B2 K=8 仍然顯著 [1.37, 5.83]；保護格 0、拿掉 tanh 變成包含 0。',
     say='C1 訓練用名目格，但評分仍用 ±3 格峰值標籤，規則 a 對它不公平；規則 c 容許 ±2 格，C1 仍是 −18 pp。不過峰值標籤最多離名目格 3 格，規則 c 只能減少、不能消除這個不一致，所以不能完全說成「名目格標籤沒用」。「C1 看規則 c」是試跑之後才定的，第 7 段會揭露。')
code(r'''#@title 4.3 規則 c（±2 格都算對）
show(T['p2'], V2, 'c_merge_tol2')
''' + SRC_P2)

# ================================================================ 5 兩種切法
md(r'''---
# 5. 兩種切法的結論為什麼不一樣

學長的切法：同一段錄製的前 80% 訓練、後 20% 考試，人全程站著不動，前後幾乎一樣。M36 在這個切法下是 98.8%，換到沒看過的錄製段只剩 54.3%（5.1）。

但兩種切法**不只差在「考試錄製段有沒有看過」**，還同時差在：訓練資料量（15 段各 80% vs 9 段完整錄製）、有沒有驗證集和早停、門檻在哪裡定（學長在考試資料上定，我們在驗證錄製段上定）。所以 5.2 另外做了一個只改「有沒有看過」的對照。''')
step('5.1 兩種切法並排', see='左圖：M36 和調參 CA-CFAR 在兩種切法的 PD（學長切法兩者都用「在考試資料上定門檻」）；右圖：每個變體的配對差，只標出差距大的幾個；下面一張完整的數字表。',
     say='左圖：換切法，CFAR 幾乎不變（51.7 vs 56.9），M36 從 98.8 掉到 54.3。右圖：學長切法下 B4、B1d、A1a 看起來很重要，依錄製段卻看不出差別；多幀 K=8 則相反。右圖中間那一團不用一個一個看，數字在下面的表。')
code(r'''#@title 5.1 兩種切法：M36 vs CFAR，以及每個變體的配對差
oc = T['o1_cfar'].set_index(['method', 'setting']); cf = T['p1_cfar'].set_index(['kind', 'setting'])
# 學長切法：兩者都用 T 欄（門檻／設定在考試的後 20% 上定，學長的做法），基準一致
m36_orig = 100 * oc.loc[('M36', '學長的模型'), 'T_test_PD']; ca_orig = 100 * oc.loc[('CA-CFAR', '調參'), 'T_test_PD']
m36_rec = T['p1'][(T['p1'].rule == 'a_per_cell') & (T['p1'].variant == 'base')].PD_pct.iloc[0]; ca_rec = cf.loc[('CA', 'tuned'), 'corridor_PD_pct']
fig, ax = plt.subplots(1, 2, figsize=(15, 5.2), gridspec_kw={'width_ratios': [1, 1.6]})
xx = np.arange(2)
ax[0].bar(xx - 0.2, [m36_orig, m36_rec], 0.4, label='M36'); ax[0].bar(xx + 0.2, [ca_orig, ca_rec], 0.4, label='CA-CFAR（調參）')
for xi, (a_, b_) in enumerate([(m36_orig, ca_orig), (m36_rec, ca_rec)]):
    ax[0].text(xi - 0.2, a_ + 1, f'{a_:.1f}', ha='center'); ax[0].text(xi + 0.2, b_ + 1, f'{b_:.1f}', ha='center')
ax[0].set_xticks(xx); ax[0].set_xticklabels(['學長切法（前 80% 訓練、後 20% 考）\n門檻在考試資料上定', '依錄製段 5 折（考沒看過的錄製段）\n門檻在驗證錄製段上定'], fontsize=8)
ax[0].set_ylabel('走廊 PD (%)，PFA 1%'); ax[0].legend(); ax[0].set_ylim(0, 110)
rec = pd.concat([T['p1'], T['p2']]); rec = rec[(rec.rule == 'a_per_cell') & (rec.variant != 'base')].drop_duplicates('variant').set_index('variant')
org = pd.concat([T['o1'], T['o2']]); org = org[org.variant != 'base'].drop_duplicates('variant').set_index('variant')
vv = [v for v in rec.index if v in org.index and not v.startswith('C1')]
ax[1].scatter(rec.loc[vv, 'diff_pp'], org.loc[vv, 'diff_a'], c=['tab:blue' if v in V1 else 'tab:purple' for v in vv])
for v in vv:                                                    # 只標差距大的點，避免字疊在一起
    if abs(org.loc[v, 'diff_a']) >= 0.8 or abs(rec.loc[v, 'diff_pp']) >= 3:
        ax[1].annotate(NAMES[v], (rec.loc[v, 'diff_pp'], org.loc[v, 'diff_a']), fontsize=8, xytext=(4, -12) if v == 'B4b_cellhead174' else (4, 4), textcoords='offset points')
ax[1].axhline(0, c='k', lw=0.7); ax[1].axvline(0, c='k', lw=0.7)
ax[1].set_xlabel('依錄製段的配對差（pp）'); ax[1].set_ylabel('學長切法的配對差（pp）'); ax[1].set_title('每個變體在兩種切法的配對差（藍＝第 1 階段，紫＝第 2 階段；C1 太遠沒畫）', fontsize=10)
plt.tight_layout(); plt.show()
print(f"M36：學長切法 {m36_orig:.2f}%、依錄製段 {m36_rec:.2f}%；CA-CFAR 調參：學長切法 {ca_orig:.2f}%、依錄製段 {ca_rec:.2f}%")
print(f"（學長切法若改用「前 80% 上定門檻」的 V 欄：M36 {100 * oc.loc[('M36', '學長的模型'), 'V_test_PD']:.2f}%、CA-CFAR {100 * oc.loc[('CA-CFAR', '調參'), 'V_test_PD']:.2f}%，結論不變）")
display(pd.DataFrame({'依錄製段 (pp)': rec.loc[vv + ['C1_nominal'], 'diff_pp'], '學長切法 (pp)': org.loc[vv + ['C1_nominal'], 'diff_a']}).rename(index=NAMES).T)
src(E_ + 'origsplit/table_origsplit.csv（T_test_PD、V_test_PD 欄，0～1 的比例）', S_ + 'ab_origsplit_cfar.py#L1-L13（T、V 的定義）', E_ + 'table_cfar_tuned.csv', E_ + 'table_ablation.csv',
    E_ + 'phase2/table_ablation.csv', E_ + 'origsplit/table_origsplit_nn.csv', E_ + 'origsplit_phase2/table_origsplit_nn.csv', S_ + 'ab_compare_orig.py')''')

md(r'''## 5.2 只改「考試錄製段有沒有看過」的對照（事後分析）

做法（⟦ablation_package/posthoc/ab_seen_eval.py#L1-L13⟧）：都是 M36、同樣的 5 折 × 5 種子、同樣的驗證錄製段、早停和門檻規則、**同樣的訓練幀數**。唯一的差別：
- **沒看過（U）**：主實驗原本的 25 個模型。
- **看過（S）**：把 3 段考試錄製的前 80% 幀加進訓練，同時從訓練錄製隨機拿掉同樣多幀。

兩者都只在每段考試錄製的**後 20% 幀**上考。沒看過的條件在完整考試錄製段上 ＝ 主表的 54.34%（⟦ablation_package/expected/posthoc/seen_control_check.txt|seen_control_check.txt⟧）。''')
step('5.2 看過／沒看過', see='一張 2 列的表（規則 a、規則 c）：看過比沒看過高約 38～39 pp，95% CI 兩端都是正數，5 個種子都一樣。',
     say='只改「有沒有看過」，其他都不變，PD 就差將近 40 pp。所以學長切法的高分，大部分來自看過同一段錄製；訓練量和門檻定法的影響在這個對照裡已經拿掉。這是看過結果之後才加做的。')
code(r'''#@title 5.2 看過 vs 沒看過考試錄製段（後 20% 幀）
sc = T['ph_seen_control_summary']; sc = sc[sc.test_frames == 'test_tail'].set_index('rule')
display(pd.DataFrame({'沒看過 PD (%)': sc.U_PD_pct.map('{:.2f}'.format) + ' ± ' + sc.U_PD_sd.map('{:.2f}'.format), '沒看過 實際 PFA (%)': sc.U_PFA_pct,
                      '看過 PD (%)': sc.S_PD_pct.map('{:.2f}'.format) + ' ± ' + sc.S_PD_sd.map('{:.2f}'.format), '看過 實際 PFA (%)': sc.S_PFA_pct,
                      '差 看過 − 沒看過 (pp)': sc.diff_pp, '95% CI': [f'[{a}, {b}]' for a, b in zip(sc.diff_CI95_lo, sc.diff_CI95_hi)], '5 種子中變好': sc.seeds_better,
                      '會議室 PD：沒看過／看過 (%)': sc.U_SF736_PD_pct.astype(str) + '／' + sc.S_SF736_PD_pct.astype(str)}).rename(index={'a_per_cell': '規則 a', 'c_merge_tol2': '規則 c'}))
src(E_ + 'posthoc/seen_control_summary.csv', 'ablation_package/posthoc/ab_seen_eval.py#L116-L148（重抽樣和寫表）', 'ablation_package/posthoc/README.md')''')


# ================================================================ 6 多幀 CFAR
md(r'''---
# 6. 對照實驗：CFAR 也看多幀

B2 K=8（LSTM 每格多看前 7 幀）比 M36 高 3.3 pp（第 4 段）。可是 CFAR 只看 1 幀，這樣比不公平。多看幾幀最簡單的好處是**把雜訊平均掉**，雷達裡叫「非同調積分」：只平均功率、不用相位 [10, 第 6 章]，CFAR 也做得到。

所以讓 CFAR 先把前 K 幀的功率平均，K = 4、8（⟦ablation_package/scripts/ab_common.py#L87-L97⟧）。參數和門檻一樣在驗證集上挑，再和 LSTM 比（⟦ablation_package/scripts/ab_cfar_tune.py#L14-L33⟧、⟦ablation_package/scripts/ab_cfar_mf_compare.py#L100-L119⟧）。有兩種平均方式：
- **全部平均（all）**：每一格都先平均。
- **只平均參考格（ref）**：受測格用這一幀，只有估雜訊的參考格用平均。

**時間尺度和一個假設**：每秒 15 幀，K=8 是這一幀加前 7 幀，涵蓋 7 ÷ 15 ≈ 0.47 秒。**如果**各幀的雜訊彼此獨立，平均 K 幀後雜訊的變異數變成 1/K；實際上相鄰幀高度相關，降幅會比較小。這批錄製的人都站著不動，人在走動時多幀平均會把峰值拉寬或拖偏，這份資料沒有測到。

完整說明：Drive〈[消融實驗第2階段補充_多幀CFAR_結果說明](''' + DRIVE_MF + r''')〉。''')
step('6.1 標籤跳格', wait='約 1 分鐘（從原始資料算 6 段錄製）。',
     see='一張 6 列的表（6 段單人錄製）。第 1、2 欄「標籤和上一幀不同格」兩種算法相同，50.0%～65.6%；「平均 8 幀的峰值＝當幀標籤」只有 45%～58%，3m 有 36% 差 2 格以上。',
     say='人站著不動，標籤也有一半以上的幀換格。可能的原因（假設）：人身上不同部位的反射、呼吸和輕微晃動、雜訊，都會讓「最亮的那一格」在 ±25 cm 內換來換去。平均 8 幀之後的峰值常常和當幀的標籤不同格，規則 a 要求剛好同一格，就會把它算錯。所以「規則 a＋全部平均」對 CFAR 不公平，不拿來下結論。')
code(r'''#@title 6.1 為什麼規則 a 對「全部平均」的 CFAR 不公平：標籤會跳格
J = T['ph_label_jitter'].set_index('recording'); rows = []
for nm in ['0_5m', '1m', '1_5m', '2m', '2_5m', '3m']:
    rr = A.recording(nm); y = rr['y_roi3'].astype(bool); P = rr['P']
    y8 = A.labels(A.avg_frames(P, 8), R.ranges_of(nm), 'roi3').astype(bool)    # 同樣的找峰值規則（名目格 ±3 格），但功率先平均 8 幀
    has = y.any(1); cell = y.argmax(1); both = has[1:] & has[:-1]
    ok = has & y8.any(1); dist = np.abs(y8.argmax(1) - cell)[ok]
    rows.append({'錄製段': nm, '標籤和上一幀不同格 (%)': round(100 * np.mean(cell[1:][both] != cell[:-1][both]), 1),
                 '同上，label_jitter.csv (%)': J.loc['y_' + nm, 'changed_pct'],
                 '平均 8 幀的峰值＝當幀標籤 (%)': round(100 * np.mean(dist == 0), 1), '差 1 格 (%)': round(100 * np.mean(dist == 1), 1),
                 '差 2 格以上 (%)': round(100 * np.mean(dist >= 2), 1)})
display(pd.DataFrame(rows).set_index('錄製段'))
src('這一格當場從原始資料算出', S_ + 'ab_common.py#L121-L137（標籤）', S_ + 'ab_common.py#L87-L97（多幀平均）', E_ + 'posthoc/label_jitter.csv', 'ablation_package/posthoc/label_jitter.py')''')
step('6.2 看幾幀 vs PD', see='4 張小圖（規則 a／c × 全部平均／只平均參考格），粗線是 LSTM。',
     say='規則 c、全部平均：CA-CFAR 從 62.4 升到 68.8，比 LSTM 8 幀的 62.6 還高。只平均參考格：CFAR 1 幀和 8 幀差不多，和 LSTM 8 幀也差不多。')
code(r'''#@title 6.2 看幾幀 vs 走廊 PD（PFA 1%）
LAB = {('a_per_cell', 'all'): '規則 a／全部平均（不公平）', ('a_per_cell', 'ref'): '規則 a／只平均參考格',
       ('c_merge_tol2', 'all'): '規則 c／全部平均', ('c_merge_tol2', 'ref'): '規則 c／只平均參考格'}
MF = {k: (pd.read_csv(EXP / 'cfar_mf' / f'compare_{k[0]}_{k[1]}' / 'table_cfar_mf.csv'), pd.read_csv(EXP / 'cfar_mf' / f'compare_{k[0]}_{k[1]}' / 'table_cfar_mf_diff.csv')) for k in LAB}
fig, axs = plt.subplots(1, 4, figsize=(18, 4), sharey=True)
for ax, (k, (t, _)) in zip(axs, MF.items()):
    t = t.copy(); t['fam'] = np.where(t.method.str.contains('LSTM|M36'), 'LSTM', t.method.str.split(' ').str[0])
    for fam, g in t.groupby('fam'):
        g = g.sort_values('frames'); ax.plot(g.frames, g.corridor_PD_pct, 'o-', lw=3 if fam == 'LSTM' else 1.3, label=fam)
    ax.set_title(LAB[k], fontsize=10); ax.set_xticks([1, 4, 8]); ax.set_xlabel('看幾幀')
axs[0].set_ylabel('走廊 PD (%)'); axs[-1].legend(fontsize=8)
plt.tight_layout(); plt.show()
src(*[E_ + f'cfar_mf/compare_{a}_{b}/table_cfar_mf.csv' for a, b in LAB], S_ + 'ab_cfar_mf_compare.py')''')
step('6.3 LSTM 8 幀 vs CFAR 8 幀', see='一張表：3 種公平的組合下，LSTM 8 幀 − CA-CFAR 8 幀的 CI 都包含 0。',
     say='CFAR 也看 8 幀之後，LSTM 8 幀沒有顯著比較好（CI 很寬，也不能說兩者一樣）。所以 K=8 的 +3.3 pp 不能說成「LSTM 學到時間上的模式」，目前的證據不足以把它和「單純多幀平均」分開。')
code(r'''#@title 6.3 配對差和 95% CI（同樣看 8 幀）
rows = []
for k, (_, d) in MF.items():
    for key, lab in (('LSTM 8 幀 − CA-CFAR 8 幀', 'LSTM 8 幀 − CA-CFAR 8 幀'), ('CA-CFAR：8 幀 − 1 幀', 'CA-CFAR 8 幀 − 1 幀'), ('LSTM：8 幀 − 1 幀', 'LSTM 8 幀 − M36')):
        r_ = d[d.comparison.str.startswith(key)].iloc[0]
        rows.append({'規則／平均方式': LAB[k], '比較': lab, '配對差 (pp)': r_.diff_pp, '95% CI': f'[{r_.CI95_lo:.2f}, {r_.CI95_hi:.2f}]'})
tb6 = pd.DataFrame(rows).set_index(['比較', '規則／平均方式']).unstack(0).swaplevel(axis=1)
cmp_ = list(dict.fromkeys(r['比較'] for r in rows))
display(tb6[[(c_, k_) for c_ in cmp_ for k_ in ('配對差 (pp)', '95% CI')]])      # 先點估計、再區間（和 3.1、4.1 相同）
pf8 = MF[('c_merge_tol2', 'all')][0].set_index('method')
print(f"注意：規則 c／全部平均下，CA-CFAR 8 幀實際 PFA {pf8.loc['CA-CFAR 8 幀', 'corridor_PFA_pct']}%，LSTM 8 幀 {pf8.loc['LSTM 8 幀（B2_K8）', 'corridor_PFA_pct']}%（CFAR 稍微佔便宜）")
src(*[E_ + f'cfar_mf/compare_{a}_{b}/table_cfar_mf_diff.csv' for a, b in LAB], S_ + 'ab_cfar_mf_compare.py#L100-L119（配對差和 CI）')''')

# ================================================================ 7 結論
md(r'''---
# 7. 結論

先跑下面這一格：它把結論用到的每個數字從結果檔讀出來，並印出出處。''')
step('7.1 結論的數字', see='一張約 12 列的表，每一列一個結論數字，最右欄是它來自哪個檔案、哪一列。',
     say='結論裡的每個數字都在這張表上，有人問就指這張表和下面的連結。')
code(r'''#@title 7.1 結論用到的數字（全部從結果檔讀出）
def row(tb, v, col, rule='a_per_cell'):
    return tb[(tb.rule == rule) & (tb.variant == v)][col].iloc[0]


p1, p2 = T['p1'], T['p2']; cf = T['p1_cfar'].set_index(['kind', 'setting'])
oc = T['o1_cfar'].set_index(['method', 'setting'])
d_cc = MF[('c_merge_tol2', 'all')][1]; lc8 = d_cc[d_cc.comparison.str.startswith('LSTM 8 幀 − CA-CFAR 8 幀')].iloc[0]
pfa = pd.concat([p1, p2]); pfa = pfa[pfa.rule == 'a_per_cell'].PFA_pct
_d = pd.read_csv(EXP / 'cfar_mf' / 'compare_a_per_cell_all' / 'table_cfar_mf_diff.csv'); m_ca = _d[_d.comparison.str.startswith('M36 − CA-CFAR 1 幀')].iloc[0]
pfa_sf = T['ph_sf736_test_pfa'][T['ph_sf736_test_pfa'].part == 'sf736'].drop_duplicates('variant').set_index('variant').PFA_pct
mr = T['ph_meeting_room_vs_cfar'][T['ph_meeting_room_vs_cfar'].rule == 'a_per_cell'].set_index('method')
_bh = T['ph_fdr_bh']; bh_a = [NAMES[v] for v in _bh[(_bh.rule == 'a_per_cell') & (_bh['sig_BH_0.05'])].variant]
sc_a = T['ph_seen_control_summary'].query("rule == 'a_per_cell' and test_frames == 'test_tail'").iloc[0]
_sh = T['ph_shift_summary']; b_sh = _sh[(_sh.variant == 'base') & (_sh.rule == 'a_per_cell')].set_index('shift')
K = [('M36 走廊 PD (%)', row(p1, 'base', 'PD_pct'), 'table_ablation.csv：base、規則 a、PD_pct'),
     ('M36 會議室 PD (%)', row(p1, 'base', 'SF736_PD_pct'), 'table_ablation.csv：base、SF736_PD_pct'),
     ('B1a LSTM→Dense 配對差 95% CI', f"[{row(p1, 'B1a_tddense', 'diff_CI95_lo')}, {row(p1, 'B1a_tddense', 'diff_CI95_hi')}]", 'table_ablation.csv：B1a_tddense'),
     ('B1c LSTM→GRU 配對差 95% CI', f"[{row(p1, 'B1c_gru', 'diff_CI95_lo')}, {row(p1, 'B1c_gru', 'diff_CI95_hi')}]", 'table_ablation.csv：B1c_gru'),
     ('CA-CFAR 調參 走廊 / 會議室 PD (%)', f"{cf.loc[('CA', 'tuned'), 'corridor_PD_pct']} / {cf.loc[('CA', 'tuned'), 'sf736_PD_pct']}", 'table_cfar_tuned.csv：CA、tuned'),
     ('CA-CFAR 固定 18/6 走廊 PD (%)', cf.loc[('CA', 'default_18_6'), 'corridor_PD_pct'], 'table_cfar_tuned.csv：CA、default_18_6'),
     ('B4 / B4b 會議室 PD (%)', f"{row(p1, 'B4_cellhead', 'SF736_PD_pct')} / {row(p1, 'B4b_cellhead174', 'SF736_PD_pct')}", 'table_ablation.csv：B4、B4b'),
     ('B2 K=8 配對差 (pp) 與 95% CI', f"{row(p2, 'B2_K8', 'diff_pp')} [{row(p2, 'B2_K8', 'diff_CI95_lo')}, {row(p2, 'B2_K8', 'diff_CI95_hi')}]", 'phase2/table_ablation.csv：B2_K8、規則 a'),
     ('LSTM 8 幀 − CA-CFAR 8 幀（規則 c／全部平均）', f'{lc8.diff_pp} [{lc8.CI95_lo}, {lc8.CI95_hi}]', 'cfar_mf/compare_c_merge_tol2_all/table_cfar_mf_diff.csv'),
     ('C1 配對差（規則 c）', f"{row(p2, 'C1_nominal', 'diff_pp', 'c_merge_tol2')} [{row(p2, 'C1_nominal', 'diff_CI95_lo', 'c_merge_tol2')}, {row(p2, 'C1_nominal', 'diff_CI95_hi', 'c_merge_tol2')}]", 'phase2/table_ablation.csv：C1、規則 c'),
     ('C2 配對差（規則 a）', row(p2, 'C2_roi2', 'diff_pp'), 'phase2/table_ablation.csv：C2_roi2'),
     ('M36 學長切法 PD (%)', round(100 * oc.loc[('M36', '學長的模型'), 'T_test_PD'], 2), 'origsplit/table_origsplit.csv：M36、T_test_PD × 100'),
     ('各模型考試錄製段實際 PFA 範圍 (%)，規則 a', f'{pfa.min()}～{pfa.max()}', 'table_ablation.csv、phase2/table_ablation.csv：PFA_pct'),
     ('M36 − 調參 CA-CFAR，走廊配對差（規則 a）', f'{m_ca.diff_pp} [{m_ca.CI95_lo}, {m_ca.CI95_hi}]', 'cfar_mf/compare_a_per_cell_all/table_cfar_mf_diff.csv：M36 − CA-CFAR 1 幀'),
     ('會議室實際 PFA (%)：M36 / B4 / B4b', f"{pfa_sf['base']:.3f} / {pfa_sf['B4_cellhead']:.3f} / {pfa_sf['B4b_cellhead174']:.3f}", 'posthoc/sf736_test_pfa.csv（事後）'),
     ('會議室 B4b − 調參 CA-CFAR (pp) 與 95% CI', f"{mr.loc['B4b_cellhead174', 'diff_vs_CA_tuned_pp']} [{mr.loc['B4b_cellhead174', 'CI_lo']}, {mr.loc['B4b_cellhead174', 'CI_hi']}]", 'posthoc/meeting_room_vs_cfar.csv（事後）'),
     ('B1a 逐格 Dense − M36 的 90% CI（等效性）', f"[{T['ph_equivalence_b1'].iloc[0].CI90_lo}, {T['ph_equivalence_b1'].iloc[0].CI90_hi}]", 'posthoc/equivalence_b1.csv：B1a、規則 a（事後）'),
     ('BH 校正後仍 < 0.05 的變體（規則 a）', '、'.join(bh_a), 'posthoc/fdr_bh.csv（事後）'),
     ('看過 − 沒看過考試錄製段（規則 a，後 20% 幀）', f"{sc_a.diff_pp} [{sc_a.diff_CI95_lo}, {sc_a.diff_CI95_hi}]", 'posthoc/seen_control_summary.csv（事後）'),
     ('M36 在 0.5 m 錄製的 PD：平移 0 → 往遠處 0.5 m (%)', f"{b_sh.loc[0, 'PD_0_5m']} → {b_sh.loc[6, 'PD_0_5m']}", 'posthoc/shift_summary.csv（事後）')]
display(pd.DataFrame(K, columns=['數字', '值', '出處（expected/ 底下）']).set_index('數字'))
src(E_ + 'table_ablation.csv', E_ + 'phase2/table_ablation.csv', E_ + 'table_cfar_tuned.csv', E_ + 'origsplit/table_origsplit.csv',
    E_ + 'cfar_mf/compare_c_merge_tol2_all/table_cfar_mf_diff.csv', E_ + 'cfar_mf/compare_a_per_cell_all/table_cfar_mf_diff.csv', 'ablation_package/expected/posthoc/（事後分析的結果檔，見 posthoc/README.md）')''')
md(r'''## 結論（數字見 7.1 的表）

1. **在這份資料上，把 LSTM 換掉沒有觀察到顯著差別。** 換成逐格 Dense（共用權重）、SimpleRNN、GRU，走廊 PD 配對差的 95% CI 都包含 0（3.1）；事後的等效性檢查顯示差距的 90% CI 落在約 ±2～3 pp 以內（3.2）。M36 的 LSTM 沿距離格讀、不沿時間（1.4），而且 B1a 拿掉 LSTM 後仍保留 Flatten＋Dense，所以這個結果是說「多一層沿距離的遞迴整合沒有顯示出額外的好處」，不是「跨格資訊沒有用」。
2. **學長報告的「M36 遠勝 CFAR」在公平評估下沒有重現。** CA-CFAR 在驗證集上調參後，走廊和會議室的 PD 都不比 M36 低（3.3）；學長論文是和固定 18/6 的 CFAR 比。M36 − 調參 CA-CFAR 的配對差 CI 很寬、包含 0，所以也不能說兩者「一樣」。
3. **在沒訓練過的會議室 SF736（只有這一間、8 段錄製），B4／B4b 的 PD 比 M36 高約 12～13 pp，以 8 段重抽的 95% CI 不含 0，實際 PFA 也沒有變高**（3.3；這個 CI 是事後算的）。但它們和調參 CA-CFAR 比，CI 包含 0；只有一間會議室，不能推論到所有新房間。事後的距離平移測試顯示，會跨格混合資訊的網路對「人在哪幾格」很敏感（3.4），這是 B4 想改善的方向，但 B4b 在 0.5 m 錄製上一樣是 0。
4. **多幀輸入 K=8 有小幅、穩定的幫助（+3.3 pp，BH 校正後仍顯著），但 CFAR 也看 8 幀之後，LSTM 8 幀沒有顯著優勢**（第 4、6 段），目前不能說成「LSTM 學到時間上的模式」。
5. **標籤的寫法影響很大，但要小心解讀。** C1、C2 的配對差是最大的負值（第 4 段）；它們只換訓練標籤、評分仍用 ±3 格峰值標籤，所以下降有一部分是「訓練和評分的標籤不一致」。學長論文 p.69 寫 ±2 格，程式用 ±3 格（⟦ablation_package/scripts/ab_common.py#L121-L137⟧），論文要改成和程式一致。
6. **學長的切法會高估。** M36 在學長切法 98.8%、依錄製段 54.3%（5.1）。兩種切法同時差在好幾件事，但事後只改「考試錄製段有沒有看過」的對照，就差 +39.35 pp [27.82, 50.47]（5.2），所以差距大部分來自看過同一段錄製。某些零件（B1d、B4、A1a）只在學長切法下看起來重要。

## 要揭露的事（審稿人會問）

- **CFAR 的參數範圍放寬過兩次**（⟦ablation_package/scripts/ab_cfar_tune.py#L36⟧ 的註解）。參考格的範圍一開始到 24，多數折挑在邊界 24；擴到 40 又挑在邊界；最後擴到 54，這是 56 格能放的上限。挑設定只用驗證集，但「範圍要多大」是看了前一輪結果才決定的，三輪結果都保留。
- **C1 以規則 c 為主要判讀，這條規則是事後才定的**：在第 0 階段試跑、看到 C1 的驗證 PD 特別低之後才決定（Drive〈[消融實驗第2階段_結果說明](''' + DRIVE_P2 + r''')〉）。
- **多幀 CFAR 的「只平均參考格」和規則 c 的 CFAR 門檻**，是看到規則 a 的結果之後才加的（Drive〈[消融實驗第2階段補充_多幀CFAR_結果說明](''' + DRIVE_MF + r''')〉）。
- **多重比較**：19 個變體 × 兩種規則，加上多幀 CFAR 對照。95% CI 本身沒有校正；事後補了 Benjamini–Hochberg 校正（3.1、4.1 表的 BH 欄）：規則 a 下仍 < 0.05 的只有 B2 K=8、B3b、C1、C2；保護格 0、拿掉 tanh 校正後都不到。
- **事後分析**：BH 校正、B1 的等效性檢查、會議室的 PFA 與 CI、距離平移、看過／沒看過對照，都是看過主結果、經過外部審閱之後才加做的（⟦ablation_package/posthoc/README.md|posthoc/README.md⟧）。
- **各方法的實際 PFA 不同**：門檻在驗證集定在 1%，套到考試錄製段會偏離一點（範圍見 7.1 的表）。
- **學長切法沒有重抽樣 CI**，只看種子間的標準差（⟦ablation_package/scripts/ab_compare_orig.py⟧）。
- **CI 只反映錄製段的差異**，不含種子之間的差異（⟦ablation_package/scripts/ab_compare.py#L15⟧）。

## 下一步

- 補一張「考試錄製段實際 PFA 剛好 1%」的對照表，當作輔助。
- 決定論文主要用規則 a 還是規則 c（規則 a 會懲罰平滑過的偵測器，第 6.1 段）。
- 論文改寫：LSTM 的角色、和 CFAR 的比較方式、標籤 ROI 的寫法。''')
mdS(r'''> **口頭重點（結論）**：先講第 1、2、4 點（換掉 LSTM 沒有觀察到顯著差別、調參 CFAR 沒有輸 M36、多幀的好處 CFAR 也拿得到），再講第 6 點（學長切法高估，看過／沒看過就差將近 40 pp），最後講要揭露的事。用詞要注意：說「沒有觀察到顯著差別」，不要說「一樣」或「沒有用」。被問到「那 M36 還有什麼貢獻」：可以部署在 MCU 上；會議室 B4 輸出層的 PD 較高、PFA 沒有變高，但只有一間會議室，而且和調參 CFAR 比沒有顯著差別。''')

# ================================================================ 8 文獻
md(r'''---
# 8. 參考文獻

每一筆都已在網路上確認存在，連結可以直接點。

| 編號 | 文獻 | 這本筆記本用在哪裡 |
|---|---|---|
| [1] | I. Goodfellow, Y. Bengio, A. Courville, *Deep Learning*. MIT Press, 2016. [deeplearningbook.org](https://www.deeplearningbook.org/)（第 6 章前饋網路、第 10 章遞迴網路） | 神經元、Dense、啟動函數、RNN |
| [2] | S. Hochreiter, J. Schmidhuber, "Long short-term memory," *Neural Computation*, vol. 9, no. 8, pp. 1735–1780, 1997. [doi:10.1162/neco.1997.9.8.1735](https://doi.org/10.1162/neco.1997.9.8.1735) | LSTM |
| [3] | F. A. Gers, J. Schmidhuber, F. Cummins, "Learning to forget: Continual prediction with LSTM," *Neural Computation*, vol. 12, no. 10, pp. 2451–2471, 2000. [doi:10.1162/089976600300015015](https://doi.org/10.1162/089976600300015015) | LSTM 的遺忘閘 |
| [4] | K. Cho et al., "Learning phrase representations using RNN encoder–decoder for statistical machine translation," in *Proc. EMNLP*, 2014, pp. 1724–1734. [arXiv:1406.1078](https://arxiv.org/abs/1406.1078) | GRU |
| [5] | S. Ioffe, C. Szegedy, "Batch normalization: Accelerating deep network training by reducing internal covariate shift," in *Proc. ICML*, PMLR 37, 2015, pp. 448–456. [arXiv:1502.03167](https://arxiv.org/abs/1502.03167) | BN |
| [6] | N. Srivastava et al., "Dropout: A simple way to prevent neural networks from overfitting," *JMLR*, vol. 15, no. 56, pp. 1929–1958, 2014. [jmlr.org](https://jmlr.org/papers/v15/srivastava14a.html) | Dropout |
| [7] | D. P. Kingma, J. Ba, "Adam: A method for stochastic optimization," in *Proc. ICLR*, 2015. [arXiv:1412.6980](https://arxiv.org/abs/1412.6980) | Adam 優化器 |
| [8] | Keras 文件：[LSTM layer](https://keras.io/api/layers/recurrent_layers/lstm/)、[GRU layer](https://keras.io/api/layers/recurrent_layers/gru/)（`reset_after=True` 是預設） | 參數量公式、遺忘閘 |
| [9] | B. Efron, R. J. Tibshirani, *An Introduction to the Bootstrap*. Chapman & Hall, 1993. [出版社頁面](https://www.routledge.com/An-Introduction-to-the-Bootstrap/Efron-Tibshirani/p/book/9780412042317) | 重抽樣 95% CI |
| [10] | M. A. Richards, *Fundamentals of Radar Signal Processing*, 2nd ed. McGraw-Hill, 2014. [出版社頁面](https://www.mheducation.com/highered/mhp/product/fundamentals-radar-signal-processing-second-edition.html)（第 6 章偵測基礎、第 7 章 CFAR；章號從出版社目錄確認，節號沒有核對） | CFAR、非同調積分 |
| [11] | J. Akhtar, K. E. Olsen, "A neural network target detector with partial CA-CFAR supervised training," in *Proc. Int. Conf. Radar (RADAR)*, 2018, pp. 1–6. 學長論文的參考文獻 [18]。 | B1d 逐格 MLP |

**注意**：
- [11] 只透過別篇論文的參考文獻確認它存在（[CFARnet, arXiv:2208.02474](https://arxiv.org/abs/2208.02474)），我沒有讀到原文。B1d 的網路形狀照學長論文 p.45–46 的描述。投稿前要自己找原文核對。
- 學長論文的頁碼是學長碩士論文 PDF 的頁碼。''')

# ================================================================ 9 問答（只放在執行步驟版）
mdS(r'''---
# 9. 可能被問的問題與回答

不用執行。每一題寫了「答案在哪一格」，被問到時捲到那一格、指著圖表或出處連結回答。神經網路和實作的問題放前面。

### A. 神經網路

**A1. 你的 LSTM 在讀什麼？學長說它抓時序關係。**
沿著 56 個距離格讀，一幀是一筆輸入（56 × 19），每一幀都從記憶 0 開始，幀和幀之間不傳記憶（1.4；⟦ablation_package/scripts/rt_common.py#L116-L140⟧）。所以它整合的是「距離方向」的資訊，不是時間。學長論文 p.1 的說法和程式不一致。真的要看時間，是 B2 多幀輸入。

**A2. W 和 U 差在哪？參數量怎麼算？**
W 處理「這一格的 19 個數字」，U 處理「上一格傳來的記憶」。LSTM 有 4 組（3 個閘門＋候選記憶），每組 W 10×19、U 10×10、b 10，所以第一層 4 × 300 ＝ 1,200（1.4 的表，和 A100 建出的模型相同）。

**A3. 「逐格 Dense／MLP」是 56 套不同的權重嗎？**
不是。同一個小網路套在每一格上（共用權重），所以 B1a 第一層只有 200 個參數，不是 56 × 200（1.4 的表、2.5 印出的形狀）。

**A4. B1a 拿掉 LSTM，模型是不是就看不到整條距離剖面了？**
還看得到。B1a 後面仍是 Flatten＋Dense，輸出層看得到整幀；而且每格的 19 個輸入本來就涵蓋前後各 12 格（約 ±1 m）。所以 B1a 測的是「多一層沿距離的遞迴整合」有沒有用（1.4 下面的表；⟦ablation_package/scripts/ab_common.py#L243-L247⟧）。只有 B1d 是完全只看局部。

**A5. GRU 為什麼參數比 3 × 300 多？**
Keras 的 GRU 預設 `reset_after=True`，每組有輸入和遞迴兩份偏差，所以每組 300 ＋ 10，3 組 ＝ 930（1.4 的 GRU 公式和表）[8]。

**A6. B3a 拿掉 tanh，LSTM 裡面的 tanh 也拿掉了嗎？**
沒有。B3a 只拿掉 LSTM 外面、BN 後面另外加的那一層 tanh；LSTM 內部的 tanh 不動（1.5；⟦ablation_package/scripts/ab_common.py#L237-L240⟧）。

**A7. sigmoid 輸出是機率嗎？為什麼門檻不是 0.5？**
它是 0～1 的分數，沒有校正成機率。門檻是在驗證錄製段上找「誤報率剛好 1%」的那個值（1.3、2.2、2.6）。

**A8. B4b 為什麼要加寬到 174？**
B4 的參數只有 5,671（M36 35,976）。B4b 加寬到 174，參數變 36,051，和 M36 相近，用來排除「B4 只是因為參數變少才不一樣」（1.6 的表）。

### B. 實作

**B1. 一個變體在程式裡怎麼定義？會不會不小心改到別的地方？**
一個變體就是一組設定（特徵 feat、網路 arch），只改和 M36 不同的那一兩個值（2.4 的表，當場從程式讀出來）。設定和 M36 完全一樣時，直接呼叫學長的 `create_model`，保證 M36 本身沒被改寫（2.5）。

**B2. 訓練設定是什麼？早停看什麼？**
Adam 0.001、二元交叉熵、批次 32、最多 150 輪；每一輪在驗證錄製段算「PFA 1% 的 PD」，20 輪沒進步就停，並回到最好的那一輪（1.5 的訓練設定表；⟦ablation_package/scripts/ab_train.py#L70-L88⟧）。A100 上是 TensorFlow 2.11.0。

**B3. 種子控制什麼？資料切法會跟著種子變嗎？**
種子固定權重初始值、Dropout 和資料打亂順序，並開啟 TensorFlow 的決定性運算（⟦ablation_package/scripts/ab_train.py#L48-L49⟧）。資料怎麼切只看「第幾折」，和種子無關（2.1）。

**B4. A1a、A1b 的縮放統計值會不會用到考試資料？多幀 B2 會不會接到別段錄製的幀？**
都不會。統計值只用這一折的 9 段訓練錄製算（⟦ablation_package/scripts/ab_train.py#L52⟧）；特徵是每段錄製各自算完才串起來，開頭不足的幀補 0（2.5 的說明；⟦ablation_package/scripts/ab_common.py#L187-L210⟧）。

**B5. PD 是怎麼算的？CI 怎麼來？**
每個種子把 15 段考試錄製的命中數和目標數**先加總再相除**；同種子「變體 − M36」平均成配對差；15 段抽出放回重抽 2,000 次重算，取中間 95%（2.6 的公式；2.6 的程式用另一種寫法從計數重算，和結果表完全相同）。

**B6. 門檻剛好落在兩個候選值中間怎麼辦？分數等於門檻算不算？**
在 PFA 跨過 1% 的兩個相鄰候選門檻之間線性內插；分數「大於等於」門檻就算偵測（2.6 印出的 `threshold_at_pfa`）。

**B7. 為什麼是 600 個模型？**
依錄製段：第 1 階段 9 個設定、第 2 階段 11 個，各 5 折 × 5 種子；學長切法各 5 個種子（2.3 的「預期」欄和實際數量相同）。

### C. 結果

**C1. 學長 M36 98.8% 贏 CFAR，你這邊 54.3% 卻沒贏調參 CFAR（56.9%），為什麼？**
兩件事疊加：學長切法考的是看過的錄製段（只改「看過與否」就差 +39.35 pp，5.2）；學長的 CFAR 用固定 18/6 沒調參，調參後 CA-CFAR 走廊 56.9%（3.3）。M36 − 調參 CA-CFAR 的 CI 包含 0，所以結論是「沒有比較好」，不是「一樣」。

**C2. CFAR 挑 40～54 個參考格、保護格 0，合理嗎？不怕目標混進背景？**
3.3 下面有一個假設性的解釋（視窗越寬，背景估得越穩），但沒有直接驗證；參考格範圍放寬過兩次，已列在第 7 段揭露。多人錄製有沒有遮蔽，這本沒有拆開看。

**C3. B4／B4b 會議室變好，是不是用誤報換來的？**
不是：會議室實際 PFA，M36 1.705%、B4 1.303%、B4b 1.457%（3.3 的表；⟦ablation_package/expected/posthoc/sf736_test_pfa.csv|sf736_test_pfa.csv⟧），和 M36 比的 CI 不含 0。但只有一間會議室、8 段錄製，而且和調參 CA-CFAR 比 CI 包含 0。

**C4. C1 用名目格訓練、卻用峰值格評分，公平嗎？**
規則 a 對它不公平，所以看規則 c（仍 −18.21 pp）。但峰值標籤最多離名目格 3 格，規則 c 也無法完全消除不一致（4.3）。

**C5. CA-CFAR 看 8 幀，規則 a 下 PD 反而大跌，是不是程式錯了？**
不是。標籤每一幀都在找最亮的格子，人不動也有一半以上的幀換格；平均 8 幀後峰值穩定，常和當幀標籤不同格，規則 a 就算錯（6.1）。換成規則 c，CA-CFAR 看 8 幀反而變好（6.2）。

**C6. 0.5 m 那段為什麼大部分網路都是 0？**
事後的距離平移測試：把 0.5 m 的人往遠處移 0.5 m，M36 就幾乎全中；把 3 m 的人往遠處移，就抓不到（3.4）。一個假設是這些網路學到「人通常出現在哪幾格」。只看局部的 B1d 和 CFAR 不受影響。

**C7. 一格 8.33 cm 怎麼來的？**
距離解析度 $c/(2B)$，掃頻頻寬 B ＝ 1.8 GHz（學長論文表 4.1，p.71）。''')

for who, (path, title) in OUTS.items():
    build([(k, t) for w, k, t in cells if who in w], path, title)
    print('寫入', path.name, sum(who in w for w, _, _ in cells), '格')
