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
| 2 | 實驗怎麼做：兩種資料切法、公平比較的規則、跑了多少模型 |
| 3 | 第 1 階段結果：換網路結構、輸出層、縮放方式 |
| 4 | 第 2 階段結果：換 CFAR 視窗、多幀輸入、BN／tanh、標籤 |
| 5 | 兩種切法的結論為什麼不一樣 |
| 6 | 對照實驗：CFAR 也看多幀 |
| 7 | 結論、要揭露的事、下一步 |
| 8 | 參考文獻 |

**出處怎麼看**：每張圖和表下面都有一行「出處」。點連結，會打開 GitHub 上的結果檔，或產生它的程式（直接跳到那幾行）。文字裡的 [n] 是第 8 段的文獻編號；「學長論文 p.N」是學長碩士論文的頁碼。

所有數字都從 `ablation_package/expected/` 讀出來，那是 A100 上跑出的結果。這本筆記本不訓練模型。''')
mdS(r'''# M36 消融實驗報告（執行步驟版）

這本和「M36 消融實驗報告」內容完全相同，只是每一格之前多寫了四件事：要按哪裡、要等多久、正常會看到什麼，還有**口頭要講的重點**。上台前照順序從上往下按一次，確定每一格都有圖和表。

**出處**：每張圖和表下面都有一行「出處」。被問到「這個數字哪裡來」，就點那個連結，它會打開 GitHub 上的結果檔，或產生它的程式（直接跳到那幾行）。[n] 是第 8 段的文獻編號。

### 開始前

1. 打開這本筆記本後，如果上方出現「警告：這個筆記本並非由 Google 建立」，按「仍要執行」。
2. 從上往下一格一格按 ▶。一格跑完（▶ 不再轉圈）再按下一格。
3. 程式都已經收起來，只會看到標題、圖和表。想看程式，點格子上的「顯示程式碼」。
4. 全部跑完約 3–5 分鐘。上台前先跑一次，上台時只要往下捲。

| 段落 | 內容 | 時間 |
|---|---|---|
| 0 | 準備 | 1–2 分鐘 |
| 1 | 神經網路與 LSTM 入門 | 約 1 分鐘（要從雷達原始資料算一張圖） |
| 2–5 | 實驗方法、第 1、2 階段、兩種切法 | 幾秒 |
| 6 | 多幀 CFAR 對照 | 約 1 分鐘 |
| 7 | 結論 | 幾秒 |
| 8 | 參考文獻 | 不用執行 |''')

# ================================================================ 0
md(r'''---
# 0. 準備''')
step('第 0 步：準備', wait='第一次約 1–2 分鐘（下載程式和資料、安裝中文字型）。',
     see='最後一行 `讀到的結果檔：12 個，全部找到`。', bad='出現紅色錯誤：選單「執行階段 → 中斷連線並刪除執行階段」，再從這一格重新執行。')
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
        p, _, ln = s.partition('#')
        if p.startswith('ablation_package/') or p.startswith('colab/'):
            lab = p.replace('ablation_package/', '') + (f' 第 {ln[1:].replace("-L", "–")} 行' if ln else '')
            out.append(f'[{lab}]({GH}{p}' + (f'#{ln}' if ln else '') + ')')
        else:
            out.append(s)
    display(Markdown('**出處：** ' + '；'.join(out)))


FILES = {'p1': EXP / 'table_ablation.csv', 'p1_cfar': EXP / 'table_cfar_tuned.csv', 'p1_cfar_fold': EXP / 'table_cfar_tuned_per_fold.csv',
         'p1_params': EXP / 'params.json', 'p1_runs': EXP / 'runs_A100.csv',
         'o1': EXP / 'origsplit' / 'table_origsplit_nn.csv', 'o1_cfar': EXP / 'origsplit' / 'table_origsplit.csv', 'o1_runs': EXP / 'origsplit' / 'runs_origsplit_A100.csv',
         'p2': EXP / 'phase2' / 'table_ablation.csv', 'p2_runs': EXP / 'phase2' / 'runs_A100.csv',
         'o2': EXP / 'origsplit_phase2' / 'table_origsplit_nn.csv', 'o2_runs': EXP / 'origsplit_phase2' / 'runs_origsplit_A100.csv'}
miss = [k for k, p in FILES.items() if not p.exists()]
T = {k: (json.load(open(p)) if p.suffix == '.json' else pd.read_csv(p)) for k, p in FILES.items() if p.exists()}
PARAMS = {**T['p1_params'], **json.load(open(EXP / 'phase2' / 'params.json'))}
NAMES = {'base': 'M36（基準）',
         'B1a_tddense': 'B1a LSTM→逐格 Dense', 'B1b_rnn': 'B1b LSTM→SimpleRNN', 'B1c_gru': 'B1c LSTM→GRU', 'B1d_mlp': 'B1d 逐格 MLP（Akhtar）',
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

FMCW 雷達每一幀量出 56 個**距離格**的反射功率。每秒 15 幀（學長論文表 4.1，p.71）。每格 0.0833 m（⟦ablation_package/scripts/rt_common.py#L32-L33⟧），56 格涵蓋約 4.7 m。人站在哪裡，那附近的格子功率就比較高。

下圖是「一個人站在 3 m」的錄製：橫軸是距離格，縱軸是時間（幀），顏色是功率。白點是訓練標籤：測距儀量到的距離附近 ±3 格裡，這一幀的功率峰值那一格（⟦ablation_package/scripts/ab_common.py#L121-L137⟧）。學長論文 p.69 寫的是 ±2 格，程式用 ±3 格，兩者不一致；第 2 階段的 C2 就是在測這個差別。''')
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

M36 把這個做法變成神經網路的輸入。每一格取「受測格 ＋ 18 個參考格」共 19 個數字，跳過 6 個保護格（⟦ablation_package/scripts/ab_common.py#L176-L184⟧）。每一幀先各自縮放到 0～1，叫 min-max 縮放（⟦ablation_package/scripts/ab_common.py#L99-L102⟧）。所以一幀的輸入是一個 56 × 19 的表（⟦ablation_package/scripts/ab_common.py#L187-L198⟧）。超出 1～56 格範圍的參考格補 0。''')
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
src(S_ + 'ab_common.py#L176-L184', S_ + 'ab_common.py#L33', '學長論文 p.15–16（CFAR 的參考格、保護格）')''')

md(r'''## 1.3 最基本的單位：神經元與全連接層（Dense）

一個**神經元**做三件事：把輸入乘上各自的**權重**、加起來再加一個**偏差**，然後通過一個**啟動函數**。啟動函數把數字壓到某個範圍，讓網路能學非直線的關係 [1, 第 6 章]：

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
- **sigmoid**：壓到 0～1。最後一層用它，輸出就是「這一格有人的機率」。''')
step('1.3 啟動函數圖', see='左圖一個神經元的示意，右圖 tanh 和 sigmoid 兩條 S 形曲線。')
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
- **GRU** [4]：LSTM 的簡化版，只有兩個閘門（重設閘、更新閘），沒有另外的長期記憶 $c_t$，所以只有 3 組 $W, U, b$。

**參數量從哪裡來（和 M36 實際的數字對起來）**：LSTM 有 4 組（$f, i, o, c$），每組 $W$ 190 個 ＋ $U$ 100 個 ＋ $b$ 10 個 ＝ 300 個，所以第一層是 4 × 300 ＝ **1,200**。第二層的輸入是第一層的 10 個輸出，每組 $W$ 10 × 10 ＝ 100 ＋ $U$ 100 ＋ $b$ 10 ＝ 210，4 組 ＝ **840**。這兩個數字就是 1.5 那張表裡 LSTM 1、LSTM 2 的參數量（和 A100 實測相同）。SimpleRNN 只有 1 組、GRU 3 組；Keras 的 GRU 在 `reset_after=True`（預設）時每組多一份偏差 [8]，所以是 3 ×（190 ＋ 100 ＋ 20）＝ 930。下面的表用這些公式算，再和 A100 建出的模型對答案。

**M36 的 LSTM 是沿著「距離格」讀，不是沿著時間。** 一筆輸入就是一幀，形狀是 56 格 × 19 個數字（⟦ablation_package/scripts/rt_common.py#L121⟧、⟦ablation_package/scripts/ab_common.py#L187-L198⟧）。LSTM 從第 1 格讀到第 56 格，所以它的「記憶」是「前面幾格長什麼樣子」，不是「前幾幀發生什麼」。學長論文 p.1（1.1 節）說 LSTM 能抓「時序關係」，和模型實際做的不一致。''')
step('1.4 LSTM 示意圖', see='上面一排方塊（距離格），箭頭從左往右傳記憶；下面一張表比較三種層的參數量，最右兩欄完全相同。',
     say='這是報告的關鍵點之一：M36 的 LSTM 沿距離格讀，不看前後幀。真的要看時間，要用第 2 階段的 B2 多幀輸入。表的最後兩欄證明參數量的公式和 A100 上建出的模型一樣。')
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
 → Dense 56（sigmoid）＝ 每一格有人的機率
```

- **BN（批次正規化）** [5]：把一層的輸出拉回平均 0、標準差 1 附近，訓練比較穩。
- **Dropout** [6]：訓練時隨機關掉一部分神經元，避免背答案。程式是 0.2（關掉 20%，⟦ablation_package/scripts/rt_common.py#L125⟧）；學長論文 p.68 寫「隨機省略一半」，兩者不一致。
- **Flatten＋Dense**：把 56 格的結果攤平後全部接在一起，所以**每一個輸出格都看得到整幀**，也記得住「第幾格」。這是 B4 要測的地方。
- **訓練**：損失函數是二元交叉熵，也就是每一格「有人／沒人」的分類誤差。優化器是 Adam [7]，學習率 0.001（⟦ablation_package/scripts/rt_common.py#L138-L139⟧）。最多 150 輪；驗證錄製段上的 PD（PFA 1%）連續 20 輪沒進步就停，叫早停（⟦ablation_package/scripts/ab_train.py#L20-L21⟧、⟦ablation_package/scripts/ab_train.py#L84⟧）。

下面這格用公式算每一層的參數量，再和 A100 上建出來的模型（`params.json`）對答案。''')
step('1.5 M36 每一層的參數量', see='一張 9 列的表，最後一行 `合計 35976，和 A100 的 M36 相同`。',
     say='3.6 萬個參數裡，Flatten 後面那一層 Dense 就佔了約 78%。B4 把它換成「每格共用」之後，參數只剩 5,671（1.6 的表）。')
code(r'''#@title 1.5 M36 每一層的參數量（公式計算，和 A100 對答案）
layers = [('LSTM 1（19→10）', p_rnn('lstm', 19, 10)), ('BN', 4 * 10), ('LSTM 2（10→10）', p_rnn('lstm', 10, 10)), ('BN', 4 * 10),
          ('Dense 50（560→50）', 560 * 50 + 50), ('BN', 4 * 50), ('Dense 50（50→50）', 50 * 50 + 50), ('BN', 4 * 50), ('Dense 56 輸出（50→56）', 50 * 56 + 56)]
tb = pd.DataFrame(layers, columns=['層', '參數量']); tot = tb['參數量'].sum(); tb['佔全部'] = (100 * tb['參數量'] / tot).round(1).astype(str) + '%'
display(tb)
print(f'合計 {tot}，' + ('和 A100 的 M36 相同' if tot == PARAMS['base'] else f'和 A100 的 {PARAMS["base"]} 不同！'))
print('（BN 每個單元 4 個數字：2 個要訓練、2 個是統計值 [5]）')
src(S_ + 'rt_common.py#L116-L140', E_ + 'params.json（A100 上 model.count_params() 的結果）', 'Keras 文件 [8]')''')

md(r'''## 1.6 消融變體：每次只換掉一個零件

**消融實驗**：把模型的一個零件拿掉或換掉，其他都不變，看效能掉多少。掉很多，那個零件就重要；沒差，那個零件就可以省。

下面這張表是兩個階段全部 19 個變體（定義在 ⟦ablation_package/scripts/ab_common.py#L41-L66⟧），參數量來自 A100 實際建出的模型。B1d 是學長論文 p.45–46 討論的 Akhtar [11] 逐格 MLP。''')
step('1.6 變體一覽表', see='一張 20 列的表（M36 加 19 個變體），有「階段」「換掉什麼」「參數量」三欄。',
     say='第 1 階段換「網路本身」（B1、B4、A1），第 2 階段換「輸入和標籤」（A2、B2、B3、C）。B2 嚴格說是「加東西」，論文要寫成延伸實驗。')
code(r'''#@title 1.6 全部變體
WHAT = {'base': '—', 'B1a_tddense': 'LSTM → 每格各自的 Dense（沒有沿距離的記憶）', 'B1b_rnn': 'LSTM → SimpleRNN', 'B1c_gru': 'LSTM → GRU',
        'B1d_mlp': '整個網路 → 每格各自的 MLP 19→50→50→1（Akhtar [11]）', 'B4_cellhead': 'Flatten＋Dense → 每格共用的 Dense 50→50→1',
        'B4b_cellhead174': '同 B4，加寬到 174 讓參數量和 M36 相近', 'A1a_globalminmax': '每幀 min-max → 整個訓練集共用 min-max',
        'A1b_logstd': 'log 後用訓練集平均／標準差標準化', 'A2_W0': '參考格 18 → 0（每格只看自己）', 'A2_W8': '參考格 18 → 8', 'A2_W12': '參考格 18 → 12',
        'A2_W24': '參考格 18 → 24', 'A2_W18G0': '保護格 6 → 0', 'B2_K4': '每格再接上前 3 幀的 19 個數字（76 個）', 'B2_K8': '每格再接上前 7 幀（152 個）',
        'B3a_notanh': 'LSTM 後面的 BN→tanh 拿掉 tanh', 'B3b_nobn': 'LSTM 後面的 BN 和 tanh 都拿掉', 'C1_nominal': '標籤 → 直接用測距儀的格子，不找峰值',
        'C2_roi2': '找峰值的範圍 ±3 格 → ±2 格（學長論文 p.69 寫的）'}
display(pd.DataFrame([{'代號': v, '名稱': NAMES[v], '階段': 0 if v == 'base' else (1 if v in V1 else 2), '換掉什麼': WHAT[v], '參數量': PARAMS[v]}
                      for v in ['base'] + V1 + V2]).set_index('代號'))
src(S_ + 'ab_common.py#L41-L66', E_ + 'params.json', E_ + 'phase2/params.json')''')

# ================================================================ 2 方法
md(r'''---
# 2. 實驗怎麼做

## 2.1 兩種資料切法

- **依錄製段 5 折（主要結果）**：15 段走廊錄製分成 5 組，每組 3 段。第 k 折用第 k 組考試、第 k+1 組挑門檻（驗證）、其餘 9 段訓練（⟦ablation_package/scripts/rt_common.py#L53-L69⟧）。考試的錄製段，訓練時完全沒看過。
- **學長的切法**：每段錄製的前 80% 幀訓練、後 20% 測試；固定 150 輪、沒有驗證集（⟦ablation_package/scripts/ab_train_orig.py#L1-L3⟧、⟦ablation_package/scripts/ab_train_orig.py#L52-L56⟧）。同一段錄製前後幾乎一樣，等於考古題；而且門檻是在測試集上定的。
- **會議室 SF736**：8 段，從來不拿來訓練，用來看換一個房間會怎樣。''')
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
2. **評分規則**（⟦ablation_package/scripts/rt_common.py#L216⟧）：規則 a＝偵測到的格子要剛好是標籤那一格（主要結果）；規則 c＝相鄰的偵測先合併，離標籤 ±2 格內都算對。
3. **5 個種子**：每個設定 5 折 × 5 個隨機種子 ＝ 25 個模型。同一個種子下「變體 − M36」叫**配對差**。單位是 **pp（百分點）**：PD 從 54% 變成 57% 就是 +3 pp。
4. **95% 信賴區間（CI）**：15 段考試錄製「抽出放回」重抽 2,000 次，看配對差的範圍，這個方法叫 bootstrap [9]（⟦ablation_package/scripts/ab_compare.py#L161-L162⟧、⟦ablation_package/scripts/ab_compare.py#L176-L182⟧）。**CI 包含 0，就是看不出差別。**
5. **CFAR 也要調參**：CFAR 的參考格、保護格在驗證錄製段上挑 PD 最高的，門檻一樣定在 PFA 1%（⟦ablation_package/scripts/ab_cfar_tune.py#L36⟧、⟦ablation_package/scripts/ab_cfar_tune.py#L98-L125⟧）。學長論文的 CFAR 用固定的 18／6，沒有調。''')

md(r'''## 2.3 跑了多少模型''')
step('2.3 模型數和時間', see='一張 4 列的表：兩個階段 × 兩種切法的模型數和 A100 上的總訓練時間。',
     say='全部在 A100 主機的 CPU 上跑（每個模型 3 個執行緒，同時跑好幾個）。')
code(r'''#@title 2.3 A100 上訓練了多少模型
rows = []
for k, name, note in (('p1_runs', '第 1 階段：依錄製段', '含 M36 基準 25 個'), ('o1_runs', '第 1 階段：學長切法', '含 M36 重訓 5 個'),
                      ('p2_runs', '第 2 階段：依錄製段', ''), ('o2_runs', '第 2 階段：學長切法', '')):
    d = T[k]; rows.append({'部分': name, '設定數': d.variant.nunique(), '模型數': len(d), '每個模型平均（分鐘）': round(d.train_seconds.mean() / 60, 1),
                           '合計（模型・小時）': round(d.train_seconds.sum() / 3600, 1), '備註': note})
tb = pd.DataFrame(rows).set_index('部分'); display(tb)
print(f'合計 {tb["模型數"].sum()} 個模型，{tb["合計（模型・小時）"].sum():.0f} 模型・小時（同時跑多個，實際花的時間比這少很多）')
src(E_ + 'runs_A100.csv', E_ + 'origsplit/runs_origsplit_A100.csv', E_ + 'phase2/runs_A100.csv', E_ + 'origsplit_phase2/runs_origsplit_A100.csv',
    S_ + 'ab_train.py#L104-L110（train_seconds 怎麼記）')''')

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
    display(out.set_index('變體'))


def forest(tb, vs, title, xlim=None, rule='a_per_cell'):
    t = tb[tb.rule == rule].set_index('variant').loc[vs]; y = np.arange(len(vs))
    sig = [(lo > 0) or (hi < 0) for lo, hi in zip(t.diff_CI95_lo, t.diff_CI95_hi)]
    col = ['tab:green' if s and d > 0 else ('tab:red' if s else 'tab:gray') for s, d in zip(sig, t.diff_pp)]
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(vs) + 1.2))
    for yy, d, lo, hi, c in zip(y, t.diff_pp, t.diff_CI95_lo, t.diff_CI95_hi, col):
        ax.plot([lo, hi], [yy, yy], c=c, lw=2); ax.plot(d, yy, 'o', c=c)
    ax.axvline(0, c='k', ls='--', lw=0.8); ax.set_yticks(y); ax.set_yticklabels([NAMES[v] for v in vs]); ax.invert_yaxis()
    ax.set_xlabel('配對差：變體 − M36（pp，走廊，PFA 1%）'); ax.set_title(title + '（綠＝顯著變好，紅＝顯著變差，灰＝看不出差別）', fontsize=10)
    if xlim:
        ax.set_xlim(*xlim)
    plt.tight_layout(); plt.show()
'''
SRC_P1 = "src(E_ + 'table_ablation.csv', S_ + 'ab_compare.py#L161-L195（產生這張表）')"
SRC_P2 = "src(E_ + 'phase2/table_ablation.csv', S_ + 'ab_compare.py#L161-L195（產生這張表）')"
step('3.1 第 1 階段結果表', see='一張 9 列的表，M36 走廊 PD 54.34 ± 2.59。',
     say='8 個變體的 CI 全部包含 0。換掉 LSTM（B1a、B1b、B1c）走廊上看不出差別。')
code(r'''#@title 3.1 第 1 階段：規則 a 的結果表
''' + code_show_table.strip('\n') + r'''


show(T['p1'], V1)
''' + SRC_P1)
step('3.2 第 1 階段配對差圖', see='每個變體一條橫線（95% CI）和一個點，全部是灰色，都跨過虛線 0。')
code(r'''#@title 3.2 配對差與 95% CI
forest(T['p1'], V1, '第 1 階段')
''' + SRC_P1)
step('3.3 走廊 vs 會議室，和 CFAR 比', see='長條圖：藍色走廊、橘色會議室；虛線是調參後的 CA-CFAR。下面一張 CFAR 的小表。',
     say='兩個重點：(1) B4／B4b（每格共用輸出）會議室從 32% 升到 44～45%；(2) CFAR 調參後走廊 56.9%、會議室 39.0%，和 M36 差不多甚至更好。學長論文的「M36 遠勝 CFAR」是和固定 18/6 的 CFAR 比。')
code(r'''#@title 3.3 走廊與會議室的 PD，和 CFAR 比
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
src(E_ + 'table_ablation.csv', E_ + 'table_cfar_tuned.csv', E_ + 'table_cfar_tuned_per_fold.csv', S_ + 'ab_cfar_tune.py#L98-L149（調參和寫表）')''')

# ================================================================ 4 第 2 階段
md(r'''---
# 4. 第 2 階段結果：換 CFAR 視窗、多幀輸入、BN／tanh、標籤

多幀輸入 B2 的做法（K ＝ 總共看幾幀，含這一幀）：每格再接上前 K−1 幀的同樣 19 個數字，只看過去（⟦ablation_package/scripts/ab_common.py#L187-L198⟧）。表格欄位的定義見 Drive「消融實驗/第2階段/02_結果表」的〈結果表說明〉。''')
step('4.1 第 2 階段結果表', see='一張 12 列的表。只有 B2 多幀 K=8 的 CI 兩端都是正數 [1.14, 5.29]。',
     say='多幀 K=8 是 19 個變體裡唯一穩定比 M36 好的（+3.3 pp，5 個種子都變好），但會議室沒有變好。標籤（C1、C2）影響最大。')
code(r'''#@title 4.1 第 2 階段：規則 a 的結果表
show(T['p2'], V2)
''' + SRC_P2)
step('4.2 第 2 階段配對差圖', see='B2 K=8 是綠色；保護格 0、拿掉 tanh、拿掉 BN＋tanh 是紅色；C1、C2 在畫面左邊很遠（被切掉）。')
code(r'''#@title 4.2 配對差與 95% CI（C1、C2 超出畫面，數字見上表）
forest(T['p2'], V2, '第 2 階段', xlim=(-8, 7))
''' + SRC_P2)
step('4.3 規則 c 再看一次', see='一張 12 列的表（規則 c）。B2 K=8 仍然顯著 [1.37, 5.83]；保護格 0、拿掉 tanh 變成包含 0。',
     say='C1 依事先寫好的規則看規則 c：仍然 −18 pp，「找峰值」的標籤做法有用。這條規則是試跑之後才定的，第 7 段會揭露。')
code(r'''#@title 4.3 規則 c（±2 格都算對）
show(T['p2'], V2, 'c_merge_tol2')
''' + SRC_P2)

# ================================================================ 5 兩種切法
md(r'''---
# 5. 兩種切法的結論為什麼不一樣

學長的切法是考古題：同一段錄製的前 80% 和後 20% 幾乎一樣。M36 在這個切法下是 98.8%，換到沒看過的錄製段只剩 54.3%（下面的圖和表）。消融的結論也會跟著變。''')
step('5.1 兩種切法並排', see='左圖：M36 和調參 CA-CFAR 在兩種切法的 PD；右圖：每個變體的配對差，橫軸是依錄製段、縱軸是學長切法。',
     say='左圖：換切法，CFAR 幾乎不變（56.9 vs 51.7），M36 從 98.8 掉到 54.3，M36 的高分主要來自考古題。右圖：學長切法下 B4、B1d、A1a 看起來很重要，依錄製段卻看不出差別；多幀 K=8 則相反。')
code(r'''#@title 5.1 兩種切法：M36 vs CFAR，以及每個變體的配對差
oc = T['o1_cfar'].set_index(['method', 'setting']); cf = T['p1_cfar'].set_index(['kind', 'setting'])
m36_orig = 100 * oc.loc[('M36', '學長的模型'), 'T_test_PD']; ca_orig = 100 * oc.loc[('CA-CFAR', '調參'), 'V_test_PD']
m36_rec = T['p1'][(T['p1'].rule == 'a_per_cell') & (T['p1'].variant == 'base')].PD_pct.iloc[0]; ca_rec = cf.loc[('CA', 'tuned'), 'corridor_PD_pct']
fig, ax = plt.subplots(1, 2, figsize=(15, 5.2), gridspec_kw={'width_ratios': [1, 1.6]})
xx = np.arange(2)
ax[0].bar(xx - 0.2, [m36_orig, m36_rec], 0.4, label='M36'); ax[0].bar(xx + 0.2, [ca_orig, ca_rec], 0.4, label='CA-CFAR（調參）')
for xi, (a_, b_) in enumerate([(m36_orig, ca_orig), (m36_rec, ca_rec)]):
    ax[0].text(xi - 0.2, a_ + 1, f'{a_:.1f}', ha='center'); ax[0].text(xi + 0.2, b_ + 1, f'{b_:.1f}', ha='center')
ax[0].set_xticks(xx); ax[0].set_xticklabels(['學長切法\n（前 80% 訓練、後 20% 考）', '依錄製段 5 折\n（考沒看過的錄製段）']); ax[0].set_ylabel('走廊 PD (%)，PFA 1%'); ax[0].legend(); ax[0].set_ylim(0, 110)
rec = pd.concat([T['p1'], T['p2']]); rec = rec[(rec.rule == 'a_per_cell') & (rec.variant != 'base')].drop_duplicates('variant').set_index('variant')
org = pd.concat([T['o1'], T['o2']]); org = org[org.variant != 'base'].drop_duplicates('variant').set_index('variant')
vv = [v for v in rec.index if v in org.index and not v.startswith('C1')]
ax[1].scatter(rec.loc[vv, 'diff_pp'], org.loc[vv, 'diff_a'], c=['tab:blue' if v in V1 else 'tab:purple' for v in vv])
for v in vv:
    ax[1].annotate(NAMES[v], (rec.loc[v, 'diff_pp'], org.loc[v, 'diff_a']), fontsize=7, xytext=(3, 3), textcoords='offset points')
ax[1].axhline(0, c='k', lw=0.7); ax[1].axvline(0, c='k', lw=0.7)
ax[1].set_xlabel('依錄製段的配對差（pp）'); ax[1].set_ylabel('學長切法的配對差（pp）'); ax[1].set_title('每個變體在兩種切法的配對差（藍＝第 1 階段，紫＝第 2 階段；C1 太遠沒畫）', fontsize=10)
plt.tight_layout(); plt.show()
print(f"M36：學長切法 {m36_orig:.2f}%、依錄製段 {m36_rec:.2f}%；CA-CFAR 調參：學長切法 {ca_orig:.2f}%、依錄製段 {ca_rec:.2f}%")
print(f"C1 名目格標籤：依錄製段 {rec.loc['C1_nominal', 'diff_pp']}、學長切法 {org.loc['C1_nominal', 'diff_a']}")
src(E_ + 'origsplit/table_origsplit.csv（T_test_PD、V_test_PD 欄，0～1 的比例）', E_ + 'table_cfar_tuned.csv', E_ + 'table_ablation.csv',
    E_ + 'phase2/table_ablation.csv', E_ + 'origsplit/table_origsplit_nn.csv', E_ + 'origsplit_phase2/table_origsplit_nn.csv',
    S_ + 'ab_origsplit_cfar.py', S_ + 'ab_compare_orig.py')''')

# ================================================================ 6 多幀 CFAR
md(r'''---
# 6. 對照實驗：CFAR 也看多幀

B2 K=8（LSTM 每格多看前 7 幀）比 M36 高 3.3 pp（第 4 段）。可是 CFAR 只看 1 幀，這樣比不公平。多看幾幀最簡單的好處是**把雜訊平均掉**，雷達裡叫「非同調積分」[10, 第 6 章]，CFAR 也做得到。

所以讓 CFAR 先把前 K 幀的功率平均，K = 4、8（⟦ablation_package/scripts/ab_common.py#L87-L97⟧）。參數和門檻一樣在驗證集上挑，再和 LSTM 比（⟦ablation_package/scripts/ab_cfar_tune.py#L14-L33⟧、⟦ablation_package/scripts/ab_cfar_mf_compare.py#L100-L119⟧）。有兩種平均方式：
- **全部平均（all）**：每一格都先平均。
- **只平均參考格（ref）**：受測格用這一幀，只有估雜訊的參考格用平均。

完整說明：Drive〈[消融實驗第2階段補充_多幀CFAR_結果說明](''' + DRIVE_MF + r''')〉。''')
step('6.1 標籤跳格', wait='約 1 分鐘（從原始資料算 6 段錄製）。', see='一張 6 列的表：「標籤和上一幀不同格」53.5%～65.6%；「平均 8 幀的峰值＝標籤」大多約一半，3m 只有 17.2%。',
     say='人站著不動，標籤也有一半以上的幀換格。平均 8 幀的峰值常差 1 格，規則 a 會把它算錯。所以「規則 a＋全部平均」對 CFAR 不公平，不拿來下結論。')
code(r'''#@title 6.1 為什麼規則 a 對「全部平均」的 CFAR 不公平：標籤會跳格
rows = []
for nm in ['0_5m', '1m', '2m', '3m', '1m_1_9m', 'SF736_1_86m']:
    rr = A.recording(nm); y = rr['y_roi3']; P = rr['P']
    has = y.any(1); cell = y.argmax(1); both = has[1:] & has[:-1]
    P8 = A.avg_frames(P, 8); a1 = []; a8 = []
    for f in np.where(has)[0]:
        c = cell[f]; lo, hi = max(0, c - 3), min(P.shape[1], c + 4)
        a1.append(lo + np.argmax(P[f, lo:hi]) == c); a8.append(lo + np.argmax(P8[f, lo:hi]) == c)
    rows.append({'錄製段': nm, '標籤和上一幀不同格 (%)': round(100 * np.mean(cell[1:][both] != cell[:-1][both]), 1),
                 '1 幀的峰值＝標籤 (%)': round(100 * np.mean(a1), 1), '平均 8 幀的峰值＝標籤 (%)': round(100 * np.mean(a8), 1)})
display(pd.DataFrame(rows).set_index('錄製段'))
src('這一格當場從原始資料算出', S_ + 'ab_common.py#L121-L137（標籤）', S_ + 'ab_common.py#L87-L97（多幀平均）')''')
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
     say='CFAR 也看 8 幀之後，LSTM 8 幀沒有顯著比較好。所以 K=8 的 +3.3 pp 不能說成「LSTM 學到時間上的模式」，它和多幀平均對 CFAR 的幫助同一量級。')
code(r'''#@title 6.3 配對差和 95% CI（同樣看 8 幀）
rows = []
for k, (_, d) in MF.items():
    for key, lab in (('LSTM 8 幀 − CA-CFAR 8 幀', 'LSTM 8 幀 − CA-CFAR 8 幀'), ('CA-CFAR：8 幀 − 1 幀', 'CA-CFAR 8 幀 − 1 幀'), ('LSTM：8 幀 − 1 幀', 'LSTM 8 幀 − M36')):
        r_ = d[d.comparison.str.startswith(key)].iloc[0]
        rows.append({'規則／平均方式': LAB[k], '比較': lab, '配對差 (pp)': r_.diff_pp, '95% CI': f'[{r_.CI95_lo:.2f}, {r_.CI95_hi:.2f}]'})
display(pd.DataFrame(rows).set_index(['比較', '規則／平均方式']).unstack(0).swaplevel(axis=1).sort_index(axis=1))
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
     ('各模型考試錄製段實際 PFA 範圍 (%)，規則 a', f'{pfa.min()}～{pfa.max()}', 'table_ablation.csv、phase2/table_ablation.csv：PFA_pct')]
display(pd.DataFrame(K, columns=['數字', '值', '出處（expected/ 底下）']).set_index('數字'))
src(E_ + 'table_ablation.csv', E_ + 'phase2/table_ablation.csv', E_ + 'table_cfar_tuned.csv', E_ + 'origsplit/table_origsplit.csv',
    E_ + 'cfar_mf/compare_c_merge_tol2_all/table_cfar_mf_diff.csv')''')
md(r'''## 結論（數字見 7.1 的表）

1. **LSTM 不是效能的來源。** 換成每格各自的 Dense、SimpleRNN、GRU，走廊 PD 的 95% CI 都包含 0（第 3 段）。而且 M36 的 LSTM 是沿距離格讀，不是沿時間（第 1.4 段）。
2. **調參後的 CFAR 和 M36 差不多。** CA-CFAR 在驗證集上調參後，走廊和會議室的 PD 都不比 M36 低（第 3.3 段）。學長論文是和固定 18/6 的 CFAR 比。
3. **每格共用的輸出層對新房間有幫助。** B4／B4b 會議室 PD 比 M36 高約 12～13 個百分點（第 3.3 段）。
4. **多幀輸入 K=8 有小幅幫助（約 +3.3 pp），但 CFAR 也看 8 幀之後就沒有顯著優勢**（第 4、6 段）。
5. **標籤的定義影響最大。** C1、C2 的配對差是所有變體裡最大的負值（第 4 段）。學長論文 p.69 寫 ±2 格，程式用 ±3 格（⟦ablation_package/scripts/ab_common.py#L121-L137⟧），論文要改成和程式一致。
6. **學長的切法會誤導。** M36 在學長切法 98.8%、依錄製段 54.3%；某些零件只在考古題上看起來重要（第 5 段）。

## 要揭露的事（審稿人會問）

- **CFAR 的參數範圍放寬過兩次**（⟦ablation_package/scripts/ab_cfar_tune.py#L36⟧ 的註解）。參考格的範圍一開始到 24，多數折挑在邊界 24；擴到 40 又挑在邊界；最後擴到 54，這是 56 格能放的上限。挑設定只用驗證集，但「範圍要多大」是看了前一輪結果才決定的，三輪結果都保留。
- **C1 主要看規則 c**：這條判讀規則是在第 0 階段試跑、看到 C1 的驗證 PD 特別低之後才定的（Drive〈[消融實驗第2階段_結果說明](''' + DRIVE_P2 + r''')〉）。
- **多幀 CFAR 的「只平均參考格」和規則 c 的 CFAR 門檻**，是看到規則 a 的結果之後才加的（Drive〈[消融實驗第2階段補充_多幀CFAR_結果說明](''' + DRIVE_MF + r''')〉）。
- **比較了很多組**：第 1 階段 8 個、第 2 階段 11 個變體，共 19 個（第 1.6 段的表），兩種規則，加上多幀 CFAR 對照，都沒有做多重比較校正。CI 剛好不含 0 的結果（保護格 0、拿掉 tanh）要保守看。
- **各方法的實際 PFA 不同**：門檻在驗證集定在 1%，套到考試錄製段會偏離一點（範圍見 7.1 的表）。
- **學長切法沒有重抽樣 CI**，只看種子間的標準差（⟦ablation_package/scripts/ab_compare_orig.py⟧）。

## 下一步

- 補一張「考試錄製段實際 PFA 剛好 1%」的對照表，當作輔助。
- 決定論文主要用規則 a 還是規則 c（規則 a 會懲罰平滑過的偵測器，第 6.1 段）。
- 論文改寫：LSTM 的角色、和 CFAR 的比較方式、標籤 ROI 的寫法。''')
mdS(r'''> **口頭重點（結論）**：先講第 1、2、4 點（LSTM 不是關鍵、CFAR 調參後差不多、多幀的好處 CFAR 也拿得到），再講第 6 點（學長切法會誤導），最後講要揭露的事。被問到「那 M36 還有什麼貢獻」：可以部署在 MCU 上、會議室用 B4 輸出層有改善，但要誠實說走廊上和調參 CFAR 差不多。''')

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

for who, (path, title) in OUTS.items():
    build([(k, t) for w, k, t in cells if who in w], path, title)
    print('寫入', path.name, sum(who in w for w, _, _ in cells), '格')
