"""產生消融實驗第 2 階段的兩本 Colab 筆記本（程式格完全相同，只有說明不同）：
  M36_消融實驗第2階段.ipynb          精簡版
  M36_消融實驗第2階段_執行步驟.ipynb  步驟版：每一格之前寫明要按哪裡、要不要改設定、等多久、應該看到什麼、看到別的怎麼辦
第 2 階段的變體：A2（CFAR 視窗大小）、B2（多幀輸入）、B3（BN／tanh）、C1、C2（訓練標籤）。
兩種資料切法：A. 依錄製段 5 折（主要結果）、B. 學長的切法。C. 對照：CFAR 也看多幀。A100 的結果在 ablation_package/expected/phase2、origsplit_phase2、cfar_mf。
執行：python tools/build_nb5.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nbbuild import SETUP, build          # noqa: E402

HERE = Path(__file__).resolve().parents[1]
OUTS = {'W': (HERE / 'M36_消融實驗第2階段.ipynb', 'M36_消融實驗第2階段'),
        'S': (HERE / 'M36_消融實驗第2階段_執行步驟.ipynb', 'M36_消融實驗第2階段_執行步驟')}
cells = []


def md(t, who='WS'):
    cells.append((who, 'md', t))


def mdW(t):
    md(t, 'W')


def mdS(t):
    md(t, 'S')


def code(t):
    cells.append(('WS', 'code', t))


def step(title, press='格子左邊的 ▶', change='沒有，直接執行。', wait=None, see=None, bad=None):
    L = [f'> **▶ 操作：{title}**', '>', f'> - **按**：{press}。', f'> - **要改的設定**：{change}']
    if wait:
        L.append(f'> - **要等多久**：{wait}')
    if see:
        L.append(f'> - **正常會看到**：{see}')
    if bad:
        L.append(f'> - **如果不一樣**：{bad}')
    mdS('\n'.join(L))


# ================================================================ 開頭
mdW(r'''# M36 消融實驗第 2 階段（精簡版）

第 2 階段換掉的零件：CFAR 視窗大小（A2）、多幀輸入（B2）、LSTM 區塊的 BN／tanh（B3）、訓練標籤（C1、C2）。執行的是研究室包 `ablation_package/scripts/` 裡的同一份程式（和第 1 階段相同），環境是 Python 3.10 + TensorFlow 2.11（CPU）。

| 部分 | 內容 | Colab 上的時間（推估） |
|---|---|---|
| 0 | 準備環境 | 3–5 分鐘 |
| A1 | 檢查資料和程式（ALL_OK） | 約 1 分鐘 |
| A2 | 每個變體改了什麼：視窗、多幀、標籤 | 1–2 分鐘 |
| A3 | 示範訓練 1 個模型並和 A100 比對（預設 B3b、第 0 折、種子 1） | 10–30 分鐘 |
| A4 | 用 A100 的計數重建完整結果表（11 個變體 × 25 個模型） | 1–3 分鐘 |
| B1 | 學長切法：示範訓練 1 個模型（預設不執行，要勾選） | 1–2 小時 |
| B2 | 學長切法：用 A100 的每模型結果重建結果表；兩種切法並排 | 1 分鐘 |
| C | 對照：CFAR 也看多幀（先平均 4、8 幀）再和 LSTM 比；選做：在 Colab 重跑 CFAR 8 幀 | 1–3 分鐘；選做 10–30 分鐘 |

全部 275 + 55 個模型的訓練在 Colab 免費版要好幾天，請用 A100；這裡只示範各 1 個。

**名詞**：PD＝有人的格子被抓到的比例；PFA＝沒人的格子被誤判的比例；一律在實際 PFA = 1% 下比 PD。規則 a＝偵測要剛好在標籤那一格（主要結果）；規則 c＝相鄰偵測合併、±2 格內算對。配對差＝同一個種子下變體減 M36。95% CI 包含 0＝看不出差別。
''')
mdS(r'''# M36 消融實驗第 2 階段：執行步驟

這本筆記本帶你跑一次消融實驗第 2 階段，**每一個程式格的上面都寫了要做什麼**，照著做就可以。第 1 階段的筆記本（`M36_消融實驗第1階段_執行步驟.ipynb`）已經介紹過的東西，這裡會簡短複習。

**消融實驗**就是「一次只拿掉或換掉一個零件，看效能掉多少」。第 2 階段換掉的零件：

| 代號 | 換掉什麼 | 要回答的問題 |
|---|---|---|
| A2_W0／W8／W12／W24 | 每格輸入的「參考格」18 個 → 0、8、12、24 個（保護格 6 不變） | 為什麼是 18 格？LSTM 已經沿距離讀，還需要鄰居格嗎？ |
| A2_W18G0 | 「保護格」6 個 → 0 個 | 保護格有必要嗎？ |
| B2_K4、B2_K8 | 每格再接上前 3、前 7 幀的同一格 | 論文說 LSTM「捕捉時序關係」，但 M36 只看一幀。真的給它時間資訊會更好嗎？ |
| B3a | 拿掉 LSTM 區塊 BN 後面的 tanh | MCU 上能省掉這個運算嗎？ |
| B3b | 拿掉 LSTM 區塊的 BN 和 tanh | 同上，連 BN 一起 |
| C1 | 訓練標籤改用測距儀的格子（不在 ROI 裡找峰值） | 學長「找峰值」的標籤做法有必要嗎？ |
| C2 | 訓練標籤的 ROI ±3 格 → ±2 格 | 論文 p.69 寫 ±2，程式用 ±3，差多少？ |

這本筆記本執行的就是 `ablation_package/scripts/` 裡的那幾支 `.py`（和研究室包、A100 同一份），環境是另外建的 Python 3.10 + TensorFlow 2.11，只用 CPU。

### 每一部分要做什麼、要多久

| 部分 | 做什麼 | 時間（Colab 免費版 CPU，推估） |
|---|---|---|
| 0 | 準備環境 | 約 3–5 分鐘 |
| A1 | 檢查資料和程式 | 約 1 分鐘 |
| A2 | 看每個變體改了什麼（視窗、多幀、標籤，畫圖說明） | 1–2 分鐘 |
| A3 | **只訓練 1 個模型示範**（預設 B3b、第 0 折、種子 1），和 A100 比對 | 約 10–30 分鐘 |
| A4 | 用 A100 跑完 275 個模型留下的「計數表」重建完整結果表 | 約 1–3 分鐘 |
| B1 | 學長切法：**只訓練 1 個模型示範**。每個模型固定 150 輪，很久，**預設不執行**，要勾選才會跑 | 約 1–2 小時 |
| B2 | 學長切法的結果表；兩種切法並排 | 1 分鐘以內 |
| C1–C3 | 對照：CFAR 也看多幀，和 LSTM 同表比較。C2 重跑 CFAR **預設不執行**，要勾選 | 約 2–4 分鐘；C2 勾了約 10–30 分鐘 |

### 怎麼操作

1. 從上往下，一格一格執行：滑鼠移到程式格上，按左邊出現的 **▶**（或按 Shift＋Enter）。
2. 一格跑完（左邊的 ▶ 不再轉圈，下面出現輸出）才按下一格。
3. 有表單的格子（右邊有輸入框或勾選框）可以改設定再執行。步驟說明裡寫「沒有，直接執行」的就不要改。
4. Colab 閒置太久會斷線。斷線後要從第 0 步重新執行。

### 名詞

- **偵測率 PD**：真的有人的格子被抓到的比例（越高越好）。**誤報率 PFA**：沒人的格子被說成有人的比例（越低越好）。比較 PD 一定要在同樣的 PFA 下比，這裡一律是實際 PFA = 1%。
- **種子**：訓練開始時隨機數的起點。每個設定訓練 5 個種子。
- **配對差**：同一個種子下，變體的 PD 減 M36 的 PD，單位 pp（百分點）。
- **95% CI**：把 15 段考試錄製抽出放回、重抽 2,000 次得到的配對差範圍。**包含 0 就是看不出差別。**
- **規則 a**：偵測到的格子要剛好是標籤那一格（主要結果）。**規則 c**：相鄰的偵測合併，離標籤 ±2 格內都算對。
- **走廊／會議室**：15 段走廊錄製用來訓練和考試；8 段會議室（SF736）錄製從來不訓練，用來看換到新房間的表現。
''')
step('第 0 步：準備環境', wait='第一次約 3–5 分鐘。',
     see='依序印出「中文字型：有」、「工作資料夾：…」、建環境的過程，最後一行是 `變體數： 20`。',
     bad='如果出現紅色的錯誤，先按上方選單「執行階段 → 中斷連線並刪除執行階段」，再從這一格重新執行一次；還是不行就截圖給負責人。')
code(SETUP + r'''
# ---- 消融實驗用的設定 ----
from pathlib import Path
import json, shutil, time
import senior as S                                  # 借用它建立 Python 3.10 + TensorFlow 2.11 環境的函式
ROOT = Path(WORK).parent                            # 整個 m36-repro
AB = ROOT / 'ablation_package' / 'scripts'          # 研究室包的消融程式
EXP = ROOT / 'ablation_package' / 'expected'        # A100 的結果：第 1 階段
EXP2 = EXP / 'phase2'                               # A100 的結果：第 2 階段，依錄製段
EXO2 = EXP / 'origsplit_phase2'                     # A100 的結果：第 2 階段，學長切法
EXC = EXP / 'cfar_mf'                               # A100 的結果：對照實驗「CFAR 也看多幀」
os.environ.update(RC=str(Path(WORK).parent), DATA_IQ=str(Path(WORK) / 'data' / 'iq'), DATA_PY=str(Path(WORK) / 'data' / 'no_mat'),
                  RT_SCRIPTS=str(AB), MPLBACKEND='Agg', PYTHONUNBUFFERED='1')
os.environ.setdefault('OUT_AB', '/content/out_ablation' if os.path.exists('/content') else str(Path(WORK).parent / 'out_ablation'))
OUT_AB = Path(os.environ['OUT_AB']); OUT_AB.mkdir(parents=True, exist_ok=True)
print('消融程式：', AB)
print('結果存在：', OUT_AB)

S.make_env()
PY = str(S.PY)


def ab(script, *args, log=None):
    """用 Python 3.10 + TensorFlow 2.11 環境執行一支消融程式，輸出即時顯示。"""
    cmd = [PY, script, *map(str, args)]
    print('$ python', script, *args, flush=True)
    t0 = time.time()
    p = subprocess.Popen(cmd, cwd=AB, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = []
    for line in p.stdout:
        print(line, end='', flush=True); lines.append(line)
    p.wait()
    print(f'[耗時] {(time.time() - t0) / 60:.1f} 分鐘', flush=True)
    if log:
        (OUT_AB / log).write_text(''.join(lines))
    if p.returncode != 0:
        raise RuntimeError(f'{script} 失敗（結束碼 {p.returncode}）')
    return ''.join(lines)


def use_drive(on):
    """勾了「存到 Google 雲端硬碟」：結果改存到 Google Drive，斷線也不會不見。"""
    global OUT_AB
    if on and os.path.exists('/content'):
        from google.colab import drive
        drive.mount('/content/drive')
        OUT_AB = Path('/content/drive/MyDrive/m36_ablation'); OUT_AB.mkdir(parents=True, exist_ok=True)
        os.environ['OUT_AB'] = str(OUT_AB)
        print('結果存到：', OUT_AB)


sys.path.insert(0, str(AB))
import ab_common as A
NAMES = {'base': 'M36（基準）', 'A2_W0': 'A2 參考格 0', 'A2_W8': 'A2 參考格 8', 'A2_W12': 'A2 參考格 12', 'A2_W24': 'A2 參考格 24',
         'A2_W18G0': 'A2 保護格 0', 'B2_K4': 'B2 多幀 K=4', 'B2_K8': 'B2 多幀 K=8', 'B3a_notanh': 'B3a 拿掉 tanh',
         'B3b_nobn': 'B3b 拿掉 BN＋tanh', 'C1_nominal': 'C1 名目格標籤', 'C2_roi2': 'C2 ROI ±2'}
V11 = ','.join(v for v in NAMES if v != 'base')
print('變體數：', len(A.VARIANTS))''')

step('變體設定表', see='一張 20 列的表，第 2 階段的 11 列在「第2階段」欄打 ✓；B2_K8 的參數量是 41296。')
code(r'''#@title 變體設定表（ab_common.VARIANTS），第 2 階段的列標出來
params = {**json.load(open(EXP / 'params.json')), **json.load(open(EXP2 / 'params.json'))}
rows = []
for v, c in A.VARIANTS.items():
    ch = {k: x for k, x in {**c['feat'], **c['arch']}.items() if (A.BASE_FEAT | A.BASE_ARCH).get(k) != x}
    rows.append(dict(變體=v, 第2階段='✓' if v in NAMES and v != 'base' else '', 和M36不同的設定=ch or '（無）', 參數量=params.get(v, ''), 說明=c['note']))
pd.set_option('display.max_colwidth', 90)
display(pd.DataFrame(rows))''')
mdS(r'''**怎麼讀這張表**：「和M36不同的設定」那一欄列出這個變體和 M36 不一樣的地方。`W`＝參考格數、`G`＝保護格數、`K`＝幾幀、`bn`／`tanh`＝LSTM 區塊有沒有 BN、tanh、`label`＝訓練標籤。參數量變的只有 A2（每格輸入的數字變多變少）和 B2（每格輸入變 K 倍）。''')

# ================================================================ A
md(r'''---
# A. 依錄製段 5 折交叉驗證（主要結果）''')
mdW(r'''## A1. 檢查資料和程式

重算的特徵和標籤和學長的檔案逐位元相同、20 個變體都建得出來。最後要印出 **ALL_OK**。''')
mdS(r'''## A1. 訓練前先檢查資料和程式

和第 1 階段相同：從雷達 IQ 重算的特徵和標籤，要和學長存下的檔案逐位元相同（Colab 上比的是檔案內容的 SHA-256 指紋），20 個變體都要建得出模型。''')
step('A1 檢查', wait='約 1 分鐘。',
     see='23 段錄製每一段都印「相同」，接著印出 20 個變體的參數量，最後一行是 `A1 完成：ALL_OK`。',
     bad='出現 `AssertionError`：往上找印「不同」的那一行，截圖給負責人。後面的步驟先不要跑。')
code(r'''#@title A1：檢查（約 1 分鐘）
out = ab('ab_check0.py', log='check0_stdout.log')
assert out.strip().endswith('ALL_OK'), '檢查沒有通過'
print('\nA1 完成：ALL_OK')''')

# ---- A2 變體內容
md(r'''---
## A2. 每個變體到底改了什麼

### A2：參考格和保護格

M36 每一格的輸入是 19 個數字：這一格自己，加上左右各 9 個「參考格」，中間各跳過 3 個緊鄰的「保護格」（W=18、G=6）。這個做法借自 CFAR：CFAR 用參考格估計背景雜訊，保護格避免人的反射漏到參考格裡。A2 改的就是 W 和 G。W=0 時，每格只剩自己 1 個數字。
''')
step('印出第 28 格用到哪些格子', see='5 行，每行列出一種設定下，第 28 格的輸入取自哪些格子（−1 代表超出範圍、補 0）。')
code(r'''for v in ['base', 'A2_W0', 'A2_W8', 'A2_W24', 'A2_W18G0']:
    f = A.VARIANTS[v]['feat']; idx = A.window_index(f['W'], f['G'])
    print(f'{NAMES[v]:12s} W={f["W"]:2d} G={f["G"]}：第 28 格的輸入 = 第 {list(idx[27] + 1)} 格（共 {idx.shape[1]} 個數字）')''')
md(r'''### B2：多幀輸入

M36 一次只看一幀。論文說 LSTM 能「捕捉時序關係」，但 M36 的 LSTM 是沿著 56 個**距離格**一格一格讀，幀和幀之間沒有任何連結。B2 把每一格的 19 個數字，接上同一格在前 K−1 幀的 19 個數字（每秒 15 幀：K=4 約 0.27 秒、K=8 約 0.53 秒）。只看過去，不看未來；錄製開頭不夠的幀補 0。網路結構不動，只有第一層 LSTM 的輸入變寬。

注意：B2 不是「拿掉零件」，是「加東西」，論文要寫成延伸實驗。它也讓 MCU 要多存前 K−1 幀的特徵。
''')
step('看多幀輸入的形狀', see='三行：M36 每格 19 個數字，K=4 是 76 個，K=8 是 152 個；每行也印出一段錄製的輸入陣列大小。')
code(r'''sp = A.C.fold_split(0)
for v in ['base', 'B2_K4', 'B2_K8']:
    f = A.VARIANTS[v]['feat']; st = A.norm_stats(f, sp['train'])
    X = A.features(A.transform(A.recording('3m')['P'], f, st), f)
    print(f'{NAMES[v]:12s} 每格 {A.n_features(f):3d} 個數字；錄製段 3m 的輸入陣列 {X.shape}（幀數, 格數, 每格數字）')''')
md(r'''### C1、C2：訓練標籤

訓練時要告訴模型「哪一格有人」。學長的做法：從測距儀量到的距離換算出「名目格」，在名目格前後 ±3 格（ROI）裡找功率最高的那一格當作有人。
- **C1**：直接用名目格，不找峰值。
- **C2**：ROI 改成 ±2 格（論文 p.69 寫的），程式原本是 ±3 格。

**評分用的標籤不跟著改**，一律用學長原本的（±3 格找峰值），否則等於換了考卷。所以 C1 在規則 a（要剛好命中）天生吃虧，事先定好 C1 主要看規則 c（容許 ±2 格）。
''')
step('畫出三種標籤', see='一張圖，三條線：學長的標籤（±3 找峰值）、C2（±2 找峰值）、C1（名目格），橫軸是幀、縱軸是有人的那一格。下面印出三種標籤不同的幀數。')
code(r'''r = A.recording('3m')
lab = {'學長的標籤（ROI ±3 找峰值）': r['y_roi3'], 'C2（ROI ±2 找峰值）': r['y_roi2'], 'C1（名目格）': r['y_nominal']}
fig, ax = plt.subplots(figsize=(11, 3.5))
for (k, y), ls in zip(lab.items(), ['-', '--', ':']):
    cell = np.where(y.any(1), y.argmax(1), np.nan)
    ax.plot(cell, ls, label=k, lw=1.2)
ax.set_xlabel('幀'); ax.set_ylabel('有人的格子'); ax.set_title('錄製段 3m（一個人站在 3 m）'); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()
for k in ['C2（ROI ±2 找峰值）', 'C1（名目格）']:
    print(f'{k} 和學長的標籤不同的幀：{int((lab[k] != r["y_roi3"]).any(1).sum())} / {len(r["P"])}')''')
md(r'''### B3：BN 和 tanh

M36 每一層 LSTM 後面接 BN（把數值拉回固定範圍）和 tanh。B3a 拿掉 tanh，B3b 連 BN 一起拿掉。如果效能不變，部署到 MCU 時就可以省掉這兩個運算。
''')
step('建出 4 個模型看每一層', wait='約 30 秒。',
     see='4 段 `Model: ...` 的層表。M36 35,976 個參數；B2_K8 41,296 個；B3b 沒有 `BatchNormalization`；A2_W0 第一層的輸入是 (56, 1)。')
code(r'''#@title 建出 M36、B2_K8、B3b、A2_W0 看每一層（在 TensorFlow 2.11 環境裡建）
_ = ab('-c', """
import ab_common as A
for v in ['base', 'B2_K8', 'B3b_nobn', 'A2_W0']:
    c = A.VARIANTS[v]; m = A.build_model(c['arch'], A.n_features(c['feat']))
    print('=' * 20, v, '：', c['note']); m.summary(line_length=90)
""")''')

# ---- A3 訓練
md(r'''---
## A3. 訓練（示範 1 個模型）

訓練設定和第 1 階段相同（`ab_train.py`）：Adam、學習率 0.001、批次 32、最多 150 輪；每一輪在驗證集上算「實際 PFA = 1% 時的 PD」，20 輪沒有進步就停，退回最好的那一輪。每個模型 3 個執行緒、打開確定性模式：同一台電腦重跑結果完全相同，換一台 CPU 會慢慢分岔。
''')
step('看 A100 上每個模型花多久', see='一張 11 列的表：模型數 25、平均幾分鐘、平均跑幾輪。')
code(r'''#@title A100 上每個模型花多久（ablation_package/expected/phase2/runs_A100.csv）
runs = pd.read_csv(EXP2 / 'runs_A100.csv')
t = runs.groupby('variant', sort=False).agg(模型數=('seed', 'size'), 平均分鐘=('train_seconds', lambda s: round(s.mean() / 60, 1)),
                                             最久分鐘=('train_seconds', lambda s: round(s.max() / 60, 1)),
                                             平均跑幾輪=('epochs_run', 'mean'), 平均最好在第幾輪=('best_epoch', 'mean')).round(1)
display(t)
print('A100（AMD EPYC 7352）每個模型 3 執行緒、同時 10 個（B2 補跑時同時 7 個）。Colab 免費版只有 2 個 CPU 核心，一次只能跑 1 個。')
print('B2 每個模型要 3～4 GB 記憶體：A100 第一次同時跑 10 個，超過容器的 32 GB 上限，有 19 個被系統砍掉，改成同時 7 個補跑。')''')
mdS(r'''**怎麼讀這張表**：「平均跑幾輪」比 150 少，是因為早停。A100 同時跑很多個模型，時間互相影響，只能當參考。''')
step('A3 示範訓練', press='先看右邊的表單，再按 ▶',
     change='預設（B3b_nobn、折 0、種子 1，A100 上約 11 分鐘）就好。想看多幀可以改成 `B2_K8`（A100 上 29 分鐘，Colab 上可能要 1 小時）。勾「存到Google雲端硬碟」的話，結果存在自己的雲端硬碟，斷線不會不見。',
     wait='預設約 10–30 分鐘。',
     see='先印出時間估計，接著是訓練過程，最後是和 A100 的比對（「相同」或「不同」），以及 `ALL_DONE`。',
     bad='比對出現「不同」是正常的（不同的 CPU）。如果出現紅色錯誤或 `HAS_FAILURES`，截圖給負責人。')
code(r'''#@title A3（示範）：訓練設定
要訓練的變體 = 'B3b_nobn'  #@param {type:"string"}
折 = '0'  #@param {type:"string"}
種子 = '1'  #@param {type:"string"}
存到Google雲端硬碟 = False  #@param {type:"boolean"}
use_drive(存到Google雲端硬碟)
_ = ab('ab_runs.py', 'estimate', '--variants', 要訓練的變體, '--folds', 折, '--seeds', 種子, '--workers', 1)
_ = ab('ab_launch.py', '--variants', 要訓練的變體, '--folds', 折, '--seeds', 種子, '--workers', 1, '--threads', 3, '--tag', 'colab')
_ = ab('ab_runs.py', 'compare', '--variants', 要訓練的變體, '--folds', 折, '--seeds', 種子)''')
step('畫出剛才那個模型的訓練過程', change='上一格改過變體、折、種子的話，這裡改成一樣的。',
     see='左圖：訓練 loss 和驗證 loss；右圖：驗證集 PD，虛線是最好的那一輪。')
code(r'''#@title 看一個模型的訓練過程
變體 = 'B3b_nobn'  #@param {type:"string"}
折 = 0  #@param {type:"integer"}
種子 = 1  #@param {type:"integer"}
run = OUT_AB / 變體 / 'runs' / 'B' / f'f{折}_s{種子}_w1'
h = json.load(open(run / 'history.json')); man = json.load(open(run / 'manifest.json'))
fig, ax = plt.subplots(1, 2, figsize=(13, 3.5))
ax[0].plot(h['loss'], label='訓練 loss'); ax[0].plot(h['val_loss'], label='驗證 loss'); ax[0].legend(); ax[0].set_xlabel('輪')
ax[1].plot(h['val_pd1'], 'g'); ax[1].axvline(man['best_epoch'] - 1, ls='--', c='k'); ax[1].set_xlabel('輪')
ax[1].set_title(f'驗證集 PD（實際 PFA 1%）：最好在第 {man["best_epoch"]} 輪，{man["best_val_pd1"]:.4f}')
plt.tight_layout(); plt.show()
print(f'參數 {man["params"]}、跑了 {man["epochs_run"]} 輪、{man["train_seconds"] / 60:.1f} 分鐘')''')

# ---- A4 彙整
md(r'''---
## A4. 彙整成結果表

`ab_compare.py`（和第 1 階段同一支）：每個模型在**驗證集**上定實際 PFA = 1% 的門檻，套到考試的錄製段和會議室；同一個種子算配對差；把 15 段考試錄製重抽 2,000 次算 95% CI。

下面這格用 A100 訓練的 275 個模型（加上基準 M36 的 25 個）留下的計數表（`expected/phase2/counts.csv`），執行同一支程式重建結果表，並確認和 A100 的表每一格都相同。
''')
step('A4 重建結果表', wait='約 1–3 分鐘（重抽樣 2,000 次）。', see='最後一行 `和 A100 的 table_ablation.csv（列的順序不算）： 每一格都相同`。',
     bad='如果是「不同！」，截圖給負責人。')
code(r'''#@title A4：用 A100 的計數重建完整結果表（約 1–3 分鐘）
_ = ab('ab_compare.py', '--variants', V11, '--seeds', '1-5', '--from-counts', EXP2 / 'counts.csv', '--out', OUT_AB / 'compare_phase2_A100')
mine = pd.read_csv(OUT_AB / 'compare_phase2_A100' / 'table_ablation.csv'); ref = pd.read_csv(EXP2 / 'table_ablation.csv')
key = ['rule', 'variant']
same = mine.sort_values(key).reset_index(drop=True).equals(ref.sort_values(key).reset_index(drop=True))
print('和 A100 的 table_ablation.csv（列的順序不算）：', '每一格都相同' if same else '不同！')''')
step('顯示結果表（規則 a）', see='一張 12 列的表。只有 B2_K8 的 95% CI 兩端都是正數。')
code(r'''#@title 結果表（規則 a，PFA 1%）
def show_table(tb, rule='a_per_cell'):
    t = tb[tb.rule == rule].copy()
    out = pd.DataFrame({'變體': t.variant.map(NAMES), '參數': t.params,
                        '走廊 PD (%)': t.PD_pct.map('{:.2f}'.format) + ' ± ' + t.PD_sd.map('{:.2f}'.format),
                        '實際 PFA (%)': t.PFA_pct, '配對差 (pp)': t.diff_pp, '5 種子中變好': t.seeds_better,
                        '95% CI (pp)': '[' + t.diff_CI95_lo.astype(str) + ', ' + t.diff_CI95_hi.astype(str) + ']',
                        '會議室 PD (%)': t.SF736_PD_pct.map('{:.2f}'.format) + ' ± ' + t.SF736_PD_sd.map('{:.2f}'.format)})
    display(out.reset_index(drop=True))
show_table(mine)''')
mdS(r'''**怎麼讀這張表**：
1. **先找 CI 兩端都是正數的列**：只有 B2_K8 [1.14, 5.29]，5 個種子都變好。K=4 方向一樣，但 CI 包含 0。
2. **B2 的會議室 PD** 和 M36 一樣（約 31.5% vs 32.0%）：多幀只在走廊有幫助。
3. **A2 的 W0～W24**：CI 都包含 0。W0 每格只有自己 1 個數字，和 M36 沒有差別。
4. **W18G0、B3a、B3b**：CI 都是負數，比 M36 差一點。W18G0、B3a 的 CI 上限很接近 0。
5. **C1、C2**：差很多。C1 要看下面規則 c 的表。''')
step('顯示結果表（規則 c）', see='同樣格式的表，數字整體比規則 a 高。C1 的配對差約 −18。')
code(r'''#@title 規則 c（相鄰合併、±2 格都算對）的結果表
show_table(mine, 'c_merge_tol2')''')
mdS(r'''**怎麼讀這張表**：C1 照事先定好的規則看這張表：仍然低 18 個百分點，CI 不含 0，所以「找峰值」的標籤做法是有用的。B2_K8 在規則 c 也成立（CI [1.37, 5.83]）。W18G0、B3a 在規則 c 的 CI 包含 0，這兩個的結論要保守看。''')
step('畫圖：配對差和 CFAR', see='左圖：每個變體的配對差和 95% CI（橫線），虛線是 0；右圖：走廊和會議室 PD，加上調參後 CA-CFAR 的水準（虛線）。')
code(r'''#@title 圖：配對差（含 95% CI）；走廊 vs 會議室，和調參後的 CA-CFAR 比
t = mine[mine.rule == 'a_per_cell'].set_index('variant')
v11 = [v for v in NAMES if v != 'base']
fig, ax = plt.subplots(1, 2, figsize=(15, 4.8))
y = np.arange(len(v11)); d = t.loc[v11]
ax[0].errorbar(d.diff_pp, y, xerr=[d.diff_pp - d.diff_CI95_lo, d.diff_CI95_hi - d.diff_pp], fmt='o', capsize=3)
ax[0].axvline(0, c='k', ls='--', lw=0.8); ax[0].set_yticks(y); ax[0].set_yticklabels([NAMES[v] for v in v11]); ax[0].invert_yaxis()
ax[0].set_xlabel('配對差：變體 − M36（pp，規則 a）'); ax[0].set_title('配對差與 95% CI（C1、C2 在畫面左邊很遠）'); ax[0].set_xlim(-15, 8)
vv = ['base'] + v11; x = np.arange(len(vv)); d = t.loc[vv]
ax[1].bar(x - 0.2, d.PD_pct, 0.4, yerr=d.PD_sd, label='走廊', color='tab:blue', capsize=3)
ax[1].bar(x + 0.2, d.SF736_PD_pct, 0.4, yerr=d.SF736_PD_sd, label='會議室 SF736', color='tab:orange', capsize=3)
cf = pd.read_csv(EXP / 'table_cfar_tuned.csv'); ca = cf[(cf.kind == 'CA') & (cf.setting == 'tuned')].iloc[0]
ax[1].axhline(ca.corridor_PD_pct, c='tab:blue', ls='--', lw=1, label=f'CA-CFAR 調參：走廊 {ca.corridor_PD_pct}%')
ax[1].axhline(ca.sf736_PD_pct, c='tab:orange', ls='--', lw=1, label=f'CA-CFAR 調參：會議室 {ca.sf736_PD_pct}%')
ax[1].set_xticks(x); ax[1].set_xticklabels([NAMES[v] for v in vv], rotation=35, ha='right'); ax[1].legend(fontsize=8, loc='upper right')
ax[1].set_ylabel('PD (%)，PFA 1%，規則 a')
plt.tight_layout(); plt.show()''')
md(r'''### A 部分的結論（依錄製段切法）

1. **多幀輸入有幫助，但只在走廊。** K=8 +3.32 pp，95% CI [1.14, 5.29]，5 個種子都變好；K=4 +1.97 pp，CI 包含 0。會議室沒有變好。
2. **K=8 最好也只和調參後的 CA-CFAR 差不多**：走廊 57.7% vs 56.9%，會議室 31.6% vs 39.0%。K=8 看了 8 幀、CFAR 只看 1 幀；讓 CFAR 也看 8 幀的對照在 C 部分：LSTM 8 幀沒有顯著比 CFAR 8 幀好。
3. **CFAR 視窗大小影響不大**：參考格 0、8、12、24 的 CI 都包含 0；拿掉保護格只在規則 a 下 CI 剛好不含 0。
4. **BN 有小幅幫助，tanh 證據較弱**：B3b 兩個規則下都比較差；B3a 只有規則 a 的 CI 不含 0。
5. **標籤的定義很重要**：C1 規則 c 也低 18 pp；C2（論文寫的 ±2 格）低 8～11 pp。論文 p.69 要改成和程式一致的 ±3 格。
6. 第 2 階段比了 11 個變體，沒有做多重比較校正。CI 剛好不含 0 的結果要保守解讀。
''')

# ================================================================ B
md(r'''---
# B. 學長的切法：每段錄製前 80% 訓練、後 20% 測試''')
mdW(r'''照學長 `LSTM_norm.py:87-91`：每段走廊錄製前 80% 的幀訓練、後 20% 測試；固定 150 輪、沒有驗證集、沒有早停；門檻在測試集上定在實際 PFA 1%。同一段錄製前後的幀幾乎一樣，等於考古題。''')
mdS(r'''## 學長的切法（複習）

學長每段走廊錄製前 80% 的幀訓練、後 20% 的幀測試。同一段錄製裡，人站的位置和房間的回波前後幾乎一樣，所以後 20% 的考題，模型在前 80% 已經看過，等於考古題。第 1 階段已經看到：在這個切法下 M36 是 98.8%，換成依錄製段只剩 54.3%。

B 部分照學長的做法（固定 150 輪、沒有早停、門檻在測試集上定）重訓第 2 階段的 11 個變體，每個 5 個種子，看結論會不會不一樣。''')

# ---- B1
md(r'''## B1. 學長切法：示範訓練 1 個模型（預設不執行）

學長切法每個模型固定訓練 150 輪，A100 上每個約 45–65 分鐘，Colab 上可能要 1–2 小時。所以這一格**預設不執行**，要勾「執行示範訓練」才會跑。訓練完用 `ab_compare_orig.py --ref` 和 A100 的同一個模型比對 6 個數字；換一台 CPU 會分岔，「不同」是正常的。
''')
step('B1 示範訓練（選做）', press='想跑的話先勾右邊的「執行示範訓練」，再按 ▶；不想跑就直接按 ▶',
     change='不想等就不用改，直接執行（會印「沒有勾選，跳過」）。想跑的話勾「執行示範訓練」，變體預設 C2_roi2、種子 5（A100 上 27 分鐘，最快的一個）。',
     wait='沒勾：幾秒鐘。勾了：約 1–2 小時。',
     see='沒勾：`沒有勾選「執行示範訓練」，跳過`。勾了：`完成 C2_roi2_s5`、`ALL_DONE`，接著是和 A100 的比對（「相同」或「不同」都正常）。',
     bad='出現 `HAS_FAILURES` 或紅色錯誤：打開 `out_ablation/logs/origsplit/` 裡的記錄檔看最後幾行，截圖給負責人。')
code(r'''#@title B1（示範，選做）：學長切法訓練
執行示範訓練 = False  #@param {type:"boolean"}
要訓練的變體 = 'C2_roi2'  #@param {type:"string"}
種子 = '5'  #@param {type:"string"}
存到Google雲端硬碟 = False  #@param {type:"boolean"}
ro = pd.read_csv(EXO2 / 'runs_origsplit_A100.csv')
display(ro.groupby('variant', sort=False).agg(模型數=('seed', 'size'), 參數=('params', 'first'),
                                              平均分鐘=('train_seconds', lambda s: round(s.mean() / 60, 1))))
if 執行示範訓練:
    use_drive(存到Google雲端硬碟)
    _ = ab('ab_launch_orig.py', '--variants', 要訓練的變體, '--seeds', 種子, '--workers', 1, '--threads', 3)
    _ = ab('ab_compare_orig.py', '--variants', 要訓練的變體, '--seeds', 種子, '--out', OUT_AB / 'origsplit_mine', '--ref', EXO2 / 'per_model_origsplit.csv')
else:
    print('沒有勾選「執行示範訓練」，跳過')''')

# ---- B2
mdW(r'''## B2. 學長切法的結果表（55 個模型），兩種切法並排

用 A100 的每模型結果（`expected/origsplit_phase2/per_model_origsplit.csv`，12 個設定 × 5 種子）執行同一支 `ab_compare_orig.py` 重建表，確認和 A100 的表相同。沒有重抽樣 CI。''')
mdS(r'''## B2. 學長切法的結果表，和兩種切法並排

A100 上已經把 11 個變體加上 M36，共 12 個設定 × 5 個種子 = 60 個模型都訓練完（M36 的 5 個是第 1 階段重訓的）。每個模型的 6 個數字存在 `expected/origsplit_phase2/per_model_origsplit.csv`。這一格用**同一支** `ab_compare_orig.py` 彙整成表，並確認和 A100 的表每一格都相同。學長切法沒有重抽樣 CI（每重抽一次都要在測試集上重畫 ROC、重定門檻），只看種子之間的標準差和配對差。''')
step('B2 重建學長切法的結果表', wait='幾秒鐘。', see='最後一行 `和 A100 的 table_origsplit_nn.csv： 每一格都相同`。', bad='「不同！」請截圖給負責人。')
code(r'''#@title B2：用 A100 的每模型結果重建學長切法的結果表
_ = ab('ab_compare_orig.py', '--from-per-model', EXO2 / 'per_model_origsplit.csv', '--variants', V11, '--out', OUT_AB / 'origsplit_phase2_A100')
on = pd.read_csv(OUT_AB / 'origsplit_phase2_A100' / 'table_origsplit_nn.csv'); ref = pd.read_csv(EXO2 / 'table_origsplit_nn.csv')
print('和 A100 的 table_origsplit_nn.csv：', '每一格都相同' if on.equals(ref) else '不同！')''')
step('兩種切法並排的表', see='一張 12 列的表。學長切法那幾欄，前 10 列都在 97.8%～99.0%。')
code(r'''#@title 兩種切法並排（規則 a，PFA 1%）
ra = mine[mine.rule == 'a_per_cell'].set_index('variant'); rc = mine[mine.rule == 'c_merge_tol2'].set_index('variant')
o = on.set_index('variant')
tb = pd.DataFrame({'變體': [NAMES[v] for v in o.index],
                   '學長切法：走廊後20% PD': o.PD_a.map('{:.2f}'.format) + ' ± ' + o.PD_a_sd.map('{:.2f}'.format),
                   '學長切法：配對差 (pp)': o.diff_a, '學長切法：5種子中變好': o.seeds_better, '學長切法：規則 c': o.PD_c,
                   '學長切法：會議室 PD（實際PFA）': o.SF736_PD.map('{:.1f}'.format) + '（' + o.SF736_PFA.map('{:.1f}'.format) + '%）',
                   '依錄製段：走廊 PD': ra.loc[o.index, 'PD_pct'].values, '依錄製段：配對差 (pp)': ra.loc[o.index, 'diff_pp'].values,
                   '依錄製段：規則 c 配對差 (pp)': rc.loc[o.index, 'diff_pp'].values})
display(tb)''')
mdS(r'''**怎麼讀這張表**：
- 學長切法下，結構和輸入的變體全部在 97.8%～99.0%，已經頂到天花板，分不出好壞。
- **K=8 在兩種切法下方向相反**：學長切法 −0.37，依錄製段 +3.32。考古題上看一幀就夠了；換到沒看過的錄製段，多幾幀才有幫助。
- **C1 規則 a 13.9%、規則 c 100%**：解讀（推論，還沒有直接證明）：每段錄製的人站在固定距離，名目格是固定的一格，模型可以完全記住「這段錄製 → 這一格」；這一格和評分用的峰值格差 1～2 格，所以規則 a 幾乎都不算對，規則 c 全部算對。
- 會議室那一欄不能直接比 PD：門檻在走廊後 20% 定，套到會議室後實際 PFA 是 0.7%～4.7%。''')
step('畫圖：兩種切法的配對差', see='一張橫向長條圖。灰色是學長切法、藍色是依錄製段。C1、C2 的長條很長，所以橫軸範圍限制在 −25～+5，超出的會被切掉。')
code(r'''#@title 圖：每個變體的配對差，兩種切法並排
v11 = [v for v in o.index if v != 'base']
y = np.arange(len(v11))
fig, ax = plt.subplots(figsize=(9, 5))
ax.barh(y + 0.2, o.loc[v11, 'diff_a'], 0.4, color='gray', label='學長切法（後 20%）')
ax.barh(y - 0.2, ra.loc[v11, 'diff_pp'], 0.4, color='tab:blue', label='依錄製段 5 折')
ax.axvline(0, c='k', lw=0.8); ax.set_yticks(y); ax.set_yticklabels([NAMES[v] for v in v11]); ax.invert_yaxis(); ax.set_xlim(-25, 5)
ax.set_xlabel('配對差：變體 − M36（pp，走廊，規則 a）'); ax.legend(loc='lower left'); ax.set_title('第 2 階段：兩種切法的配對差（C1 超出畫面）')
plt.tight_layout(); plt.show()''')
md(r'''### B 部分的結論（學長切法）

1. 結構和輸入的 9 個變體（A2、B2、B3）都在 98～99%，學長切法分不出好壞，和第 1 階段一樣。
2. 多幀輸入 K=8 在學長切法下沒有幫助（−0.37），在依錄製段才有（+3.32）。用學長切法挑設計，會挑不出這個改善。
3. 只有標籤變體（C1、C2）在學長切法下也會掉。

完整說明：「消融實驗第 2 階段 結果說明」和「結果解讀步驟」兩份 PDF（向負責人索取）。
''')

# ================================================================ C
md(r"""---
# C. 對照：CFAR 也看多幀""")
mdW(r"""B2_K8（LSTM 看 8 幀）比 M36 高 3.3 pp。問題：這是 LSTM 學到時間上的模式，還是只是多幀把雜訊平均掉？對照做法：CFAR 先把功率對前 K 幀做非同調平均（non-coherent integration），K = 4、8；參數和門檻一樣在驗證集上挑（實際 PFA 1%）；和 LSTM 用同一套重抽樣比較。

兩種平均方式（`ab_cfar_tune.py --mode`）：
- **all**：每一格的功率都先平均，再做 CFAR。
- **ref**：受測格用當下這一幀的功率，只有參考格（估雜訊的那些格）用平均後的功率。

**揭露**：一開始只做 all、規則 a。看到 CFAR 在規則 a 下大幅變差之後，才加了 ref 和規則 c 的 CFAR 門檻（規則 c 的門檻在驗證集的規則 c 曲線上定在 PFA 1%）。""")
mdS(r"""## C 部分在做什麼

A 部分看到 B2_K8（LSTM 一次看 8 幀）比 M36 高 3.3 個百分點。但 LSTM 多看了 8 幀，CFAR 只看 1 幀，不公平。多看幾幀最簡單的好處是**把雜訊平均掉**：人一直在，雜訊每一幀不一樣，平均之後人比較明顯。這件事 CFAR 也做得到，不需要神經網路。

所以這裡讓 CFAR 也看 4、8 幀：先把前 K 幀的功率平均（叫「非同調平均」），再做 CFAR。參數和門檻一樣在驗證集上挑（PFA 1%），再和 LSTM 放在同一張表比。如果 LSTM 8 幀還是明顯比 CFAR 8 幀好，才能說 LSTM 學到了平均以外的東西。

兩種平均方式：
- **all**：每一格都先平均，再做 CFAR。
- **ref**：要判斷的那一格（受測格）用這一幀的功率，只有旁邊用來估雜訊的參考格用平均後的功率。

**要先講清楚**：一開始只做 all、規則 a。看到結果很奇怪（CFAR 大幅變差）之後，才加了 ref 和規則 c 的 CFAR 門檻。看了結果才加的東西，論文裡要寫出來。""")

mdW(r"""## C1. 為什麼規則 a 對「全部平均」的 CFAR 不公平

標籤 = ROI ±3 格內**當下這一幀**功率最高的那一格。下面算：人沒有移動的錄製裡，標籤有多少幀跳到別的格；平均 8 幀後的峰值，有多少幀還對得上標籤。""")
mdS(r"""## C1. 先看標籤會不會跳格

規則 a 要求偵測到的格子和標籤**同一格**才算對。標籤是「人附近 ±3 格裡，**這一幀**能量最高的那一格」。如果人站著不動，標籤卻常常跳到隔壁格，那把 8 幀平均後再找峰值，就常常會差 1 格，在規則 a 下被算錯。""")
step('C1 標籤跳格的比例', wait='約 1 分鐘。', see='一張表，每段錄製一列。「標籤和上一幀不同格」大多在 50%～65%；「平均 8 幀的峰值＝標籤」約 50%，比「1 幀的峰值＝標籤」低很多。')
code(r"""#@title C1：標籤跳格的比例（走廊的考試錄製段＋會議室各取幾段）
names = ['0_5m', '1m', '2m', '3m', '1m_1_9m', 'SF736_1_86m']
rows = []
for n in names:
    y = A.recording(n)['y_roi3']; P = A.C.load_power(n)
    has = y.any(1); cell = y.argmax(1); both = has[1:] & has[:-1]
    P8 = A.avg_frames(P, 8); a1 = []; a8 = []
    for f in np.where(has)[0]:
        c = cell[f]; lo, hi = max(0, c - 3), min(P.shape[1], c + 4)
        a1.append(lo + np.argmax(P[f, lo:hi]) == c); a8.append(lo + np.argmax(P8[f, lo:hi]) == c)
    rows.append({'錄製段': n, '標籤和上一幀不同格 (%)': round(100 * np.mean(cell[1:][both] != cell[:-1][both]), 1),
                 '1 幀的峰值＝標籤 (%)': round(100 * np.mean(a1), 1), '平均 8 幀的峰值＝標籤 (%)': round(100 * np.mean(a8), 1)})
display(pd.DataFrame(rows))""")
mdS(r"""**怎麼讀這張表**：人沒動，標籤卻有一半以上的幀換格；平均 8 幀後的峰值只有約一半對得上標籤。所以在規則 a 下，「全部平均」的 CFAR 會被扣很多分，這是評分方式造成的，不是 CFAR 真的變差。規則 c（差 2 格內都算對）和 ref 平均方式不受這個影響。""")

md(r"""## C2. 重跑 CFAR 8 幀（選做）

A100 上 K=1、4、8 和 all、ref 的結果都在 `expected/cfar_mf/`。這一格在 Colab 重跑其中一組（預設 K=8、all），和 A100 的每段錄製計數比對。CFAR 沒有隨機性，應該每一格都相同。""")
step('C2 重跑 CFAR（選做）', press='想跑的話先勾「執行」，再按 ▶；不想跑就直接按 ▶',
     change='不想等就不用改。想跑的話勾「執行」；幀數和平均方式可以改（K=4 或 8；all 或 ref）。',
     wait='沒勾：幾秒鐘。勾了：約 10–30 分鐘（5 折 × 3 種 CFAR × 參數網格）。',
     see='沒勾：`沒有勾選「執行」，跳過`。勾了：每折每種 CFAR 印一行，最後 `和 A100 的 counts_per_recording.csv： 每一格都相同`。',
     bad='「不同！」請截圖給負責人。')
code(r"""#@title C2（選做）：在 Colab 重跑多幀 CFAR 並和 A100 比對
執行 = False  #@param {type:"boolean"}
幀數 = 8  #@param [4, 8] {type:"raw"}
平均方式 = 'all'  #@param ["all", "ref"]
if 執行:
    _ = ab('ab_cfar_tune.py', '--K', 幀數, '--mode', 平均方式)
    sub = f'cfar_tune_K{幀數}' + ('_ref' if 平均方式 == 'ref' else '')
    a_ = pd.read_csv(OUT_AB / sub / 'counts_per_recording.csv'); b_ = pd.read_csv(EXC / sub / 'counts_per_recording.csv')
    print('和 A100 的 counts_per_recording.csv：', '每一格都相同' if a_.equals(b_) else '不同！')
else:
    print('沒有勾選「執行」，跳過')""")

md(r"""## C3. 和 LSTM 同表比較

`ab_cfar_mf_compare.py`：讀 CFAR 的每段錄製計數（`expected/cfar_mf/`）和 A 部分 LSTM 的計數（`expected/phase2/counts.csv`），15 段考試錄製重抽 2,000 次（亂數種子 0，和 A4 相同）算配對差的 95% CI。兩種規則 × 兩種平均方式各做一次，並確認和 A100 的表相同。""")
step('C3 重建對照表', wait='約 1–3 分鐘（4 次重抽樣）。', see='4 行 `規則 … 平均 …：和 A100 每一格都相同`。', bad='「不同！」請截圖給負責人。')
code(r"""#@title C3：重建「CFAR 也看多幀」的對照表（2 種規則 × 2 種平均方式）
cmf = {}
for rule in ('a_per_cell', 'c_merge_tol2'):
    for mode in ('all', 'ref'):
        out = OUT_AB / f'cfar_mf_{rule}_{mode}'
        _ = ab('ab_cfar_mf_compare.py', '--cfar', EXC, '--nn', EXP2 / 'counts.csv', '--rule', rule, '--mode', mode, '--out', out)
        same = all(pd.read_csv(out / f).equals(pd.read_csv(EXC / f'compare_{rule}_{mode}' / f)) for f in ('table_cfar_mf.csv', 'table_cfar_mf_diff.csv'))
        cmf[rule, mode] = (pd.read_csv(out / 'table_cfar_mf.csv'), pd.read_csv(out / 'table_cfar_mf_diff.csv'))
        print(f'規則 {rule} 平均 {mode}：', '和 A100 每一格都相同' if same else '不同！', flush=True)""")
step('C3 表：走廊 PD', see='一張表，列是方法（LSTM 1/4/8 幀、三種 CFAR 1/4/8 幀），欄是兩種規則 × 兩種平均方式。')
code(r"""#@title 走廊 PD（%）：方法 × 規則 × 平均方式（PFA 1%）
lab = {('a_per_cell', 'all'): '規則 a／全部平均', ('a_per_cell', 'ref'): '規則 a／只平均參考格',
       ('c_merge_tol2', 'all'): '規則 c／全部平均', ('c_merge_tol2', 'ref'): '規則 c／只平均參考格'}
pdt = pd.DataFrame({lab[k]: v[0].set_index('method').corridor_PD_pct for k, v in cmf.items()})
pfa = pd.DataFrame({lab[k]: v[0].set_index('method').corridor_PFA_pct for k, v in cmf.items()})
print('走廊 PD (%)'); display(pdt)
print('實際 PFA (%)（門檻在驗證集上定在 1%，套到考試錄製段會有一點偏差）'); display(pfa)""")
step('C3 表：配對差和 95% CI', see='每種規則 × 平均方式一張小表：CFAR 多幀 − 1 幀、LSTM 8 幀 − CFAR 8 幀。')
code(r"""#@title 配對差（pp）和 95% CI
for k, (_, d) in cmf.items():
    dd = d[d.comparison.str.contains('8 幀 − 1 幀|8 幀 − .*8 幀')].copy()
    dd['95% CI'] = '[' + dd.CI95_lo.astype(str) + ', ' + dd.CI95_hi.astype(str) + ']'
    print(lab[k]); display(dd[['comparison', 'diff_pp', '95% CI']].reset_index(drop=True))""")
step('C3 圖', see='4 張小圖（兩種規則 × 兩種平均方式），橫軸是看幾幀，每條線一個方法。')
code(r"""#@title 圖：看幾幀 vs 走廊 PD
fig, axs = plt.subplots(1, 4, figsize=(18, 4), sharey=True)
for ax, (k, (t, _)) in zip(axs, cmf.items()):
    t = t.copy(); t['family'] = t.method.str.replace(r'\s*\d+ 幀.*$', '', regex=True).str.replace(r'（.*', '', regex=True)
    t.loc[t.method.str.contains('LSTM|M36'), 'family'] = 'LSTM'
    for fam, g in t.groupby('family'):
        g = g.sort_values('frames'); ax.plot(g.frames, g.corridor_PD_pct, 'o-', lw=2.5 if fam == 'LSTM' else 1.2, label=fam)
    ax.set_title(lab[k]); ax.set_xticks([1, 4, 8]); ax.set_xlabel('看幾幀'); ax.grid(alpha=0.3)
axs[0].set_ylabel('走廊 PD (%)，PFA 1%'); axs[-1].legend(fontsize=8)
plt.tight_layout(); plt.show()""")
mdS(r"""**怎麼讀這些表和圖**：
1. **規則 a／全部平均**：CFAR 從 1 幀到 8 幀掉了約 20～29 個百分點。這是 C1 看到的標籤跳格造成的，不能拿來說 LSTM 贏 CFAR 30 個百分點。
2. **規則 c／全部平均**：平均反而讓 CA-CFAR 進步 6.4 個百分點（CI [2.9, 10.1]），比 LSTM 從 1 幀到 8 幀的 +3.6 還多。CA-CFAR 8 幀 68.8% 比 LSTM 8 幀 62.6% 高，但差異的 CI 包含 0。注意 CA-CFAR 8 幀的實際 PFA 是 1.69%，比 LSTM 的 1.27% 高一點，對 CFAR 稍微有利。
3. **只平均參考格**：CFAR 1 幀和 8 幀差不多；LSTM 8 幀減 CA-CFAR 8 幀，規則 a +2.9、規則 c −0.4，CI 都包含 0。
4. 不論哪一種組合，LSTM 8 幀都**沒有顯著**比 CA-CFAR 8 幀好。""")
md(r"""### C 部分的結論

1. CFAR 也看 8 幀之後，LSTM 8 幀沒有顯著比 CA-CFAR 8 幀好（規則 c／全部平均 −6.1 pp，CI [−24.2, 8.7]；規則 a／只平均參考格 +2.9 pp，CI [−11.8, 15.1]）。
2. 所以 B2_K8 的 +3.3 pp 不能說成「LSTM 學到時間上的模式」；它和多幀平均能帶來的好處同一個量級（CA-CFAR 規則 c +6.4 pp）。
3. 規則 a 會懲罰「全部平均」的 CFAR，因為標籤是每一幀的峰值格，人不動也會跳格。論文如果用規則 a 比較多幀方法，要說明這一點。
4. 學長切法（`expected/cfar_mf/origsplit_K4`、`origsplit_K8`，規則 a）也是同樣的模式：CFAR 平均越多幀，規則 a 的 PD 越低。
5. 揭露：ref 平均方式和規則 c 的 CFAR 門檻是看到規則 a 的結果之後才加的。
""")

for who, (path, title) in OUTS.items():
    build([(k, t) for w, k, t in cells if who in w], path, title)
    print('寫入', path.name, sum(who in w for w, _, _ in cells), '格')
