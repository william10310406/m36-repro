"""產生消融實驗第 1 階段的兩本 Colab 筆記本（程式格完全相同，只有說明不同）：
  M36_消融實驗第1階段.ipynb          精簡版：每一步做什麼、結果怎麼看
  M36_消融實驗第1階段_執行步驟.ipynb  步驟版：每一格之前寫明要按哪裡、要不要改設定、等多久、應該看到什麼、看到別的怎麼辦；
                                     每個結果之後寫明怎麼讀；名詞和背景說明完整保留
兩本都包含兩種資料切法：A. 依錄製段 5 折（主要結果）、B. 學長的切法（每段錄製前 80% 訓練、後 20% 測試）。
執行的程式都在 ablation_package/scripts/（研究室包同一份）。
執行：python tools/build_nb4.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nbbuild import SETUP, build          # noqa: E402

HERE = Path(__file__).resolve().parents[1]
OUTS = {'W': (HERE / 'M36_消融實驗第1階段.ipynb', 'M36_消融實驗第1階段'),
        'S': (HERE / 'M36_消融實驗第1階段_執行步驟.ipynb', 'M36_消融實驗第1階段_執行步驟')}
cells = []                                 # (版本, 種類, 內容)；版本 'WS' 兩本都有，'W' 只有精簡版，'S' 只有步驟版


def md(t, who='WS'):
    cells.append((who, 'md', t))


def mdW(t):
    md(t, 'W')


def mdS(t):
    md(t, 'S')


def code(t):
    cells.append(('WS', 'code', t))


def step(title, press='格子左邊的 ▶', change='沒有，直接執行。', wait=None, see=None, bad=None):
    """步驟版：每一個程式格之前的操作說明。"""
    L = [f'> **▶ 操作：{title}**', '>', f'> - **按**：{press}。', f'> - **要改的設定**：{change}']
    if wait:
        L.append(f'> - **要等多久**：{wait}')
    if see:
        L.append(f'> - **正常會看到**：{see}')
    if bad:
        L.append(f'> - **如果不一樣**：{bad}')
    mdS('\n'.join(L))


# ================================================================ 開頭
mdW(r'''# M36 消融實驗第 1 階段（精簡版）

**消融實驗**：一次只換掉一個零件，看效能掉多少。這本筆記本執行的是研究室包 `ablation_package/scripts/` 裡的同一份程式，環境是 Python 3.10 + TensorFlow 2.11（CPU），和 A100、研究室包相同。

兩種資料切法都在這本裡：
- **A. 依錄製段 5 折**（主要結果）：同一段錄製不會同時出現在訓練和測試。
- **B. 學長的切法**：每段走廊錄製前 80% 的幀訓練、後 20% 測試，門檻在測試集上定（照學長的做法）。用來說明學長的 98.8% 是怎麼來的。

| 部分 | 內容 | Colab 上的時間（推估） |
|---|---|---|
| 0 | 準備環境 | 3–5 分鐘 |
| A1 | 檢查資料和程式（ALL_OK） | 約 1 分鐘 |
| A2–A3 | 變體內容、示範訓練 1 個模型並和 A100 比對 | 5–40 分鐘 |
| A4 | CFAR 調參（和 A100 完全相同） | 2–10 分鐘 |
| A5 | 用 A100 的計數重建完整結果表 | 1–3 分鐘 |
| B1 | 學長切法下的 M36 vs CFAR | 2–10 分鐘 |
| B2 | 學長切法：示範訓練 1 個模型並和 A100 比對 | 10–20 分鐘 |
| B3 | 學長切法：用 A100 的每模型結果重建結果表；兩種切法並排 | 1 分鐘 |

全部 225 + 45 個模型的訓練在 Colab 免費版要好幾天，請用研究室包或 A100；這裡只示範各 1 個。

**名詞**：PD＝有人的格子被抓到的比例；PFA＝沒人的格子被誤判的比例；一律在實際 PFA = 1% 下比 PD。規則 a＝偵測要剛好在標籤那一格（主要結果）；規則 c＝相鄰偵測合併、±2 格內算對。種子＝訓練隨機數的起點。
''')
mdS(r'''# M36 消融實驗第 1 階段：執行步驟

這本筆記本帶你從頭到尾跑一次消融實驗第 1 階段，**每一個程式格的上面都寫了要做什麼**，照著做就可以。說明一個字都沒有省略，看不懂的名詞先看下面的「名詞」。

**消融實驗**就是「一次只拿掉或換掉一個零件，看效能掉多少」。掉越多，代表那個零件越重要；沒掉，代表那個零件不是效能的來源，論文說它重要的理由就站不住。

這本筆記本是研究室 Windows 一鍵包（`消融實驗/一鍵跑完.bat`）的 Colab 版：
- **程式完全相同**：這裡執行的就是 `ablation_package/scripts/` 裡的那幾支 `.py`，沒有另外改寫。
- **環境相同**：另外建一個 Python 3.10 + TensorFlow 2.11 的環境（和研究室包、A100 一樣），只用 CPU。
- **步驟相同**：A 部分的 A1～A5 對應研究室包的 4～8 號 `.bat`（第 1～3 步是裝 Ubuntu、下載資料、建 Python 環境，在 Colab 上由第 0 步代替）。
- **資料比較小**：只需要 23 段雷達 IQ 錄製（約 3 MB，跟著程式一起下載），不需要下載學長 8 GB 的資料包。學長存下的特徵和標籤檔，改用「內容指紋」比對（A1）。

這本分成兩部分，用的是**兩種不同的資料切法**：
- **A. 依錄製段 5 折交叉驗證**（主要結果，論文要用的）。
- **B. 學長的切法**：每段走廊錄製前 80% 的幀訓練、後 20% 的幀測試。學長的論文就是這樣切的。B 部分用同樣的變體、同樣的程式，看看換成學長的切法，結論會變成什麼樣子。

### 每一部分要做什麼、要多久

| 部分 | 做什麼 | 在 Colab 上 | 時間（Colab 免費版 CPU，推估） |
|---|---|---|---|
| 0 | 準備環境 | 全部 | 約 3–5 分鐘 |
| A1 | 檢查資料和程式 | 全部 | 約 1 分鐘 |
| A2 | 看每個變體改了什麼 | 全部 | 1 分鐘以內 |
| A3 | 訓練 | **只訓練 1 個模型示範**（預設 B1a、第 0 折、種子 1）。全部 45 個（快速版）或 225 個（完整版）在 Colab 免費版要好幾天，請用研究室包或 A100 | 每個模型約 5–40 分鐘 |
| A4 | CFAR 調參 | 全部；結果應該和 A100 完全相同 | 約 2–10 分鐘（A100 上 1.7 分鐘） |
| A5 | 彙整成結果表 | 用 A100 跑完 225 個模型留下的「計數表」重建完整結果表 | 約 1–3 分鐘 |
| B1 | 學長切法下的 M36 vs CFAR | 全部 | 約 2–10 分鐘 |
| B2 | 學長切法的訓練 | **只訓練 1 個模型示範**（預設 B1a、種子 1） | 約 10–20 分鐘 |
| B3 | 學長切法的結果表；兩種切法並排 | 用 A100 跑完 45 個模型留下的每模型結果重建 | 1 分鐘以內 |

### 怎麼操作

1. 從上往下，一格一格執行。執行的方法：滑鼠移到程式格上，按左邊出現的 **▶**（或按 Shift＋Enter）。
2. 一格跑完（左邊的 ▶ 不再轉圈，下面出現輸出）才按下一格。
3. 有表單的格子（右邊有輸入框或勾選框）可以改設定再執行。步驟說明裡寫「沒有，直接執行」的就不要改。
4. Colab 閒置太久會斷線。斷線後要從第 0 步重新執行（A3、B2 勾了「存到 Google 雲端硬碟」的話，訓練好的模型不會不見）。

### 名詞

- **偵測率 PD**：真的有人的格子，被抓到的比例（越高越好）。**誤報率 PFA**：沒人的格子，被說成有人的比例（越低越好）。
- **門檻**：模型對每一格輸出 0～1 的機率，超過門檻就算有人。門檻越低，PD 越高、PFA 也越高，所以比較 PD 一定要在**同樣的 PFA** 下比。A 部分一律在「驗證集上實際 PFA = 1%」的地方定門檻；B 部分照學長的做法，在測試集上定。
- **種子（seed）**：訓練開始時隨機數的起點。同樣的設定、不同的種子，訓練出來的模型會有點不同，所以每個設定訓練好幾個種子取平均。
- **走廊／會議室**：15 段走廊錄製用來訓練和考試；8 段會議室（SF736）錄製**從來不拿來訓練**，用來看模型換到新房間還準不準。
- **規則 a**：每一格分開算，偵測到的格子要**剛好**是標籤那一格。**規則 c**：相鄰的偵測合併成一個，離標籤 ±2 格內都算對。主要結果用規則 a。
- **pp（百分點）**：兩個百分比相減的單位。54% 和 52% 差 2 pp。
''')
step('第 0 步：準備環境', wait='第一次約 3–5 分鐘。',
     see='依序印出「中文字型：有」、「工作資料夾：…」、建環境的過程（`Python 3.10…`、`TensorFlow 2.11.0`），最後一行是 `變體數： 20`。',
     bad='如果出現紅色的錯誤，先按上方選單「執行階段 → 中斷連線並刪除執行階段」，再從這一格重新執行一次；還是不行就截圖給負責人。')
code(SETUP + r'''
# ---- 消融實驗用的設定 ----
from pathlib import Path
import json, shutil, time
import senior as S                                  # 借用它建立 Python 3.10 + TensorFlow 2.11 環境的函式
ROOT = Path(WORK).parent                            # 整個 m36-repro
AB = ROOT / 'ablation_package' / 'scripts'          # 研究室包的消融程式（就是這幾支）
EXP = ROOT / 'ablation_package' / 'expected'        # A100 的結果（對照用）
EXO = EXP / 'origsplit'                             # A100 的結果：學長切法
os.environ.update(RC=str(Path(WORK).parent), DATA_IQ=str(Path(WORK) / 'data' / 'iq'), DATA_PY=str(Path(WORK) / 'data' / 'no_mat'),
                  RT_SCRIPTS=str(AB), MPLBACKEND='Agg', PYTHONUNBUFFERED='1')
os.environ.setdefault('OUT_AB', '/content/out_ablation' if os.path.exists('/content') else str(Path(WORK).parent / 'out_ablation'))
OUT_AB = Path(os.environ['OUT_AB']); OUT_AB.mkdir(parents=True, exist_ok=True)
M36_H5 = Path(WORK) / 'data' / 'models' / 'LSTM_norm_model36_epoch150.h5'   # 學長的 M36（B1 用）
print('消融程式：', AB)
print('結果存在：', OUT_AB)

S.make_env()                                        # 第一次約 1–2 分鐘；版本全部寫死在 requirements_tf211.txt
PY = str(S.PY)


def ab(script, *args, log=None):
    """用 Python 3.10 + TensorFlow 2.11 環境執行一支消融程式，輸出即時顯示（研究室包也是這樣執行同一支程式）。"""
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
import ab_common as A                               # 不訓練的部分（特徵、標籤、變體表）在這本筆記本裡直接用，畫圖說明
NAMES = {'base': 'M36（基準）', 'B1a_tddense': 'B1a LSTM→逐格 Dense', 'B1b_rnn': 'B1b LSTM→SimpleRNN', 'B1c_gru': 'B1c LSTM→GRU',
         'B1d_mlp': 'B1d Akhtar 逐格 MLP', 'B4_cellhead': 'B4 逐格輸出', 'B4b_cellhead174': 'B4b 逐格輸出（加寬）',
         'A1a_globalminmax': 'A1a 共用 min-max', 'A1b_logstd': 'A1b log 標準化'}
print('變體數：', len(A.VARIANTS))''')

# ================================================================ 變體總覽
md(r'''---
## 第 1 階段要比哪些東西

M36 的流程是：雷達每一幀 → 每一格取 19 個數字（CFAR 視窗）→ **每幀各自 min-max 縮放** → **兩層 LSTM** → **Flatten＋兩層全連接** → 56 格各一個機率。第 1 階段針對其中三個零件，各換一種做法，其他全部不動：

| 代號 | 換掉什麼 | 想回答的問題 |
|---|---|---|
| B1a | LSTM → 逐格 Dense（每格各自算，沒有沿距離傳遞的記憶） | LSTM 是效能的來源嗎？ |
| B1b、B1c | LSTM → SimpleRNN、GRU | 換別種「會記憶」的層有差嗎？ |
| B1d | 整個網路 → Akhtar [18] 的逐格小網路 19→50→50→1（學長參考的原始做法，只有 4,001 個參數） | 學長的大網路比它的參考做法好多少？ |
| B4 | Flatten＋全連接 → 每格共用的輸出（每格只看自己的 LSTM 輸出） | 模型是不是記住了「人常站在哪幾格」？ |
| B4b | 同 B4，但加寬到和 M36 一樣多的參數（36,051 vs 35,976） | 排除「B4 只是模型變小」的解釋 |
| A1a | 每幀各自 min-max → 整個訓練集共用一組 min-max | 每幀縮放重要嗎？ |
| A1b | 取 log 後，用訓練集的平均、標準差標準化 | 換一種常見的縮放方式呢？ |
| E1 | 傳統 CFAR 的參數也挑過（不再固定 18／6） | 學長「M36 遠勝 CFAR」的比較公平嗎？ |
''')
md(r'''第 2 階段（視窗大小 A2、多幀 B2、tanh／BN 的 B3、標籤 C1／C2）在另一本：`M36_消融實驗第2階段.ipynb`。

**程式在哪裡**（都在 `ablation_package/scripts/`；建議照這個順序看）：

| 檔案 | 做什麼 | 用在 |
|---|---|---|
| `ab_common.py` | 變體設定表 `VARIANTS`；從 IQ 算特徵和標籤；`build_model` 建各種網路（基準直接呼叫學長的 `create_model`） | 每一步都用 |
| `rt_common.py` | 5 折切法、CFAR、偵測評估、學長的 `create_model`（從 11/29 重新訓練包原樣複製，沒有改） | 每一步都用 |
| `ab_check0.py` | 檢查：重算的特徵和標籤和學長的檔案逐位元相同、每個變體建得出來 | A1 |
| `ab_train.py`、`ab_launch.py` | 訓練一個模型（一個變體、一折、一個種子）；排很多個同時跑，已完成的自動跳過 | A3 |
| `ab_runs.py` | 粗估時間；訓練完和 A100 比對每個模型的訓練過程 | A3 |
| `ab_cfar_tune.py` | E1：CFAR 參數在驗證集上挑 | A4 |
| `ab_compare.py` | 彙整：配對差、5 種子中變好幾個、重抽樣 95% 信賴區間 | A5 |
| `ab_check_expected.py` | 和 A100 的結果逐項比對 | A5 |
| `ab_origsplit_cfar.py` | 學長切法下的 M36 vs CFAR（固定 18／6 和調參） | B1 |
| `ab_train_orig.py`、`ab_launch_orig.py` | 學長切法：訓練一個模型（固定 150 輪、沒有驗證集）；排很多個同時跑 | B2 |
| `ab_compare_orig.py` | 學長切法的彙整：測試集上定門檻、配對差；和 A100 逐個模型比對 | B2、B3 |
''', 'S')
mdW(r'''程式都在 `ablation_package/scripts/`：`ab_common.py`（變體表、特徵、建網路）→ A 部分 `ab_check0` / `ab_train` / `ab_cfar_tune` / `ab_compare`；B 部分 `ab_origsplit_cfar` / `ab_train_orig` / `ab_compare_orig`。''')
step('變體設定表', see='一張 20 列的表，第 1 階段的 9 列在「第1階段」欄打 ✓；base 的參數量是 35976。')
code(r'''#@title 變體設定表（ab_common.VARIANTS），第 1 階段的列標出來
P1 = list(NAMES)
params = json.load(open(EXP / 'params.json'))
rows = []
for v, c in A.VARIANTS.items():
    ch = {k: x for k, x in {**c['feat'], **c['arch']}.items() if (A.BASE_FEAT | A.BASE_ARCH).get(k) != x}
    rows.append(dict(變體=v, 第1階段='✓' if v in P1 else '', 和M36不同的設定=ch or '（無）', 參數量=params.get(v, ''), 說明=c['note']))
pd.set_option('display.max_colwidth', 90)
display(pd.DataFrame(rows))''')
mdS(r'''**怎麼讀這張表**：「和M36不同的設定」那一欄列出這個變體跟 M36 不一樣的地方，其他設定全部相同。例如 B1a 只有 `rnn` 這一項不同（LSTM 換成逐格 Dense）。「參數量」是模型裡要學的數字有幾個，M36 是 35,976 個。''')

# ================================================================ A
md(r'''---
# A. 依錄製段 5 折交叉驗證（主要結果）''')

# ---- A1 檢查
mdW(r'''## A1. 檢查資料和程式（研究室包第 4 步）

確認：重算的特徵和標籤和學長的 `.mat` 逐位元相同（Colab 上比 SHA-256 指紋）、CFAR 視窗兩種寫法相同、20 個變體都建得出來（M36 = 35,976 個參數）。最後要印出 **ALL_OK**。''')
mdS(r'''## A1. 訓練前先檢查資料和程式（對應研究室包 `4_檢查資料和程式.bat`）

消融實驗每次只改一個零件，所以「什麼都不改」的版本（base）必須和學長的 M36 **完全相同**，比較才有意義。這一步檢查三件事：

1. **特徵和標籤**：`ab_common` 從雷達 IQ 重新算出來的特徵（每格 19 個數）和標籤（哪一格有人），和學長用 MATLAB 存下的 `X_*_R18G6_norm.mat`、`y_*_R18G6.mat` 逐位元相同（23 段錄製每一個數字都一樣）。Colab 上沒有下載學長的 `.mat`，所以比對的是學長檔案內容的 **SHA-256 指紋**：指紋可以想成檔案內容的身分證號碼，差一個位元就完全不同。
2. **CFAR 視窗**：用學長的迴圈寫法再算一次，和向量化的寫法相同。
3. **20 個變體都建得出模型**，印出參數量（M36 應該是 35,976）。
''')
step('A1 檢查', wait='約 1 分鐘。',
     see='23 段錄製每一段都印「特徵相同 標籤相同」（或「指紋相同」），接著印出 20 個變體的參數量，最後一行是 `A1 完成：ALL_OK`。',
     bad='出現 `AssertionError: 檢查沒有通過`：往上找印「不同」的那一行，截圖給負責人。後面的步驟先不要跑。')
code(r'''#@title A1：檢查（約 1 分鐘）
out = ab('ab_check0.py', log='check0_stdout.log')
assert out.strip().endswith('ALL_OK'), '檢查沒有通過'
print('\nA1 完成：ALL_OK')''')

md(r'''### 資料怎麼切：依錄製段 5 折交叉驗證

15 段走廊錄製分成 5 組。第 k 折：第 k 組考試（測試集）、第 k+1 組用來**挑門檻和決定何時停止訓練**（驗證集）、其餘 3 組訓練。輪 5 次，每段錄製都正好考一次試。同一段錄製**不會**同時出現在訓練和考試（學長的切法會，見 B 部分）。
''')
step('印出 5 折怎麼切', see='5 行，每行是一折的考試、驗證、訓練用了哪些錄製段和幾幀；最後一行列出 8 段會議室錄製。')
code(r'''for k in range(A.C.N_FOLDS):
    sp = A.C.fold_split(k)
    fr = {p: sum(len(A.recording(n)['P']) for n in names) for p, names in sp.items()}
    print(f'第 {k} 折　考試 {sp["test"]}（{fr["test"]} 幀）　驗證 {sp["val"]}（{fr["val"]} 幀）　訓練 {len(sp["train"])} 段（{fr["train"]} 幀）')
print('會議室 SF736（每一折都拿來考，從不訓練）：', A.C.SF736)''')

# ---- A2 變體內容
md(r'''---
## A2. 每個變體到底改了什麼

### A1a、A1b：縮放方式

M36 每一幀各自做 min-max：這一幀最小的格變 0、最大的變 1。好處是不管人離雷達多遠、訊號多強，峰都是 1；壞處是**丟掉了絕對強度**，而且沒人的幀也一定有一格是 1。
- **A1a**：整個訓練集共用一組最小值、最大值（只用訓練的錄製段算，避免偷看考試資料）。
- **A1b**：先取 log10(功率+1)，再用訓練集的平均和標準差標準化。
''')
step('畫出三種縮放', see='三張並排的圖，每張有三條線（0.5 m 有人、3 m 有人、沒人）。')
code(r'''sp = A.C.fold_split(0)
fig, ax = plt.subplots(1, 3, figsize=(15, 3.5))
for a_, (v, title) in zip(ax, [('base', 'M36：每幀 min-max'), ('A1a_globalminmax', 'A1a：訓練集共用 min-max'), ('A1b_logstd', 'A1b：log 後標準化')]):
    feat = A.VARIANTS[v]['feat']; st = A.norm_stats(feat, sp['train'])
    for n, f, c in [('0_5m', 500, 'tab:blue'), ('3m', 500, 'tab:orange'), ('no_one', 400, 'gray')]:
        D = A.transform(A.recording(n)['P'], feat, st)
        a_.plot(np.arange(56) * A.C.CELL_M, D[f], c=c, label=n)
    a_.set_title(title); a_.set_xlabel('距離 (m)'); a_.legend(fontsize=8)
plt.tight_layout(); plt.show()
print('A1a 的縮放參數（第 0 折訓練集）：', A.norm_stats(A.VARIANTS['A1a_globalminmax']['feat'], sp['train']))''')
md(r'''**看到什麼**：每幀 min-max 讓 0.5 m 和 3 m 的峰都變成 1，沒人的幀也有一格是 1。共用 min-max 時，遠處的人幾乎是 0（被近處的強反射壓扁）；log 標準化則保留了強弱的差別，又不會壓扁。

### B1、B4：網路結構

`ab_common.build_model` 依設定組出網路。設定和 M36 完全一樣時，直接呼叫學長的 `create_model(2, 10, 2, 50)`（從 `LSTM_norm.py` 原樣複製），保證基準就是 M36。
- **逐格（per-cell）**：Keras 的 `Dense` 作用在最後一軸，輸入是 (56 格, 19 個數) 時，56 格**共用同一組權重**、各算各的。這就是 B1a（取代 LSTM）和 B4（取代 Flatten＋全連接）的做法。
- **Flatten＋全連接（M36）**：先把 56 格攤平成一排，每一格的輸出都看得到**全部** 56 格，而且每一格有自己的權重，所以模型可以學到「第 12 格常常有人」這種跟位置綁在一起的規則。錄製時人只站在少數固定距離，這可能讓模型換到新房間就不準，B4 就是在檢驗這件事。
''')
step('印出 build_model 的程式', see='`def build_model(...)` 的完整程式碼。不用全部看懂，重點是 `rnn`、`head` 兩個設定決定用哪一種層。')
code(r'''import inspect
print(inspect.getsource(A.build_model))''')
step('建出 4 個模型看每一層', wait='約 30 秒。',
     see='4 段 `Model: ...` 的層表。M36 的 `Total params` 是 35,976；B1a 的第二、三層是 `TimeDistributed(Dense)`；B4 沒有 `Flatten`。')
code(r'''#@title 建出 M36、B1a、B4、B1d 看每一層（在 TensorFlow 2.11 環境裡建，和訓練時相同）
_ = ab('-c', """
import ab_common as A
for v in ['base', 'B1a_tddense', 'B4_cellhead', 'B1d_mlp']:
    c = A.VARIANTS[v]; m = A.build_model(c['arch'], A.n_features(c['feat']))
    print('=' * 20, v, '：', c['note']); m.summary(line_length=90)
""")''')

# ---- A3 訓練
md(r'''---
## A3. 訓練（研究室包第 5、6 步）

每個模型的訓練設定和 11/29 重新訓練 M36 時完全相同（`ab_train.py`）：
- Adam、學習率 0.001、批次 32、最多 150 輪（epoch：整個訓練集看過一次叫一輪）。
- **早停**：每一輪結束後，在驗證集上算「實際 PFA = 1% 時的 PD」，20 輪沒有進步就停，並且退回最好的那一輪。評分用的永遠是學長原本的標籤，不管變體改了什麼。
- 每個模型固定用 3 個執行緒，打開 TensorFlow 的「確定性模式」：同一台電腦重跑會得到完全相同的模型。**換一台 CPU 不同的電腦**，浮點運算的順序可能不同，訓練會從某一輪開始慢慢分岔，最後的數字會有一點不同。
''')
step('看 A100 上每個模型花多久', see='一張表，每個變體一列：模型數 25、平均幾分鐘、平均跑了幾輪。')
code(r'''#@title A100 上每個模型花多久（ablation_package/expected/runs_A100.csv）
runs = pd.read_csv(EXP / 'runs_A100.csv')
t = runs.groupby('variant', sort=False).agg(模型數=('seed', 'size'), 平均分鐘=('train_seconds', lambda s: round(s.mean() / 60, 1)),
                                             最久分鐘=('train_seconds', lambda s: round(s.max() / 60, 1)),
                                             平均跑幾輪=('epochs_run', 'mean'), 平均最好在第幾輪=('best_epoch', 'mean')).round(1)
display(t)
print('A100（AMD EPYC 7352）每個模型 3 執行緒、同時 12 個。Colab 免費版只有 2 個 CPU 核心，一次只能跑 1 個，每個約是上表的 1–2 倍（推估）。')''')
md(r'''### 在 Colab 上訓練 1 個模型（示範）

預設只訓練 **B1a、第 0 折、種子 1**（A100 上約 3 分鐘）。訓練完會和 A100 的同一個模型比對：跑了幾輪、最好在第幾輪、驗證集 PD。三個都一樣代表這台電腦和 A100 算得一模一樣；不一樣也是正常的（換一台 CPU 會慢慢分岔）。
''')
step('A3 示範訓練', press='先看右邊的表單，再按 ▶',
     change='預設（B1a_tddense、折 0、種子 1）就好。想讓結果存在自己的 Google 雲端硬碟（斷線不會不見），勾「存到Google雲端硬碟」，執行後會跳出授權視窗，選自己的帳號並按「允許」。',
     wait='Colab 上約 5–10 分鐘。',
     see='先印出時間估計，接著每一輪一行 `epoch …`，最後是和 A100 的比對（「相同」或「不同」），以及 `ALL_DONE`。',
     bad='比對出現「不同」是正常的（不同的 CPU）。如果出現紅色錯誤或 `HAS_FAILURES`，截圖給負責人。')
code(r'''#@title A3（示範）：訓練設定
要訓練的變體 = 'B1a_tddense'  #@param {type:"string"}
折 = '0'  #@param {type:"string"}
種子 = '1'  #@param {type:"string"}
存到Google雲端硬碟 = False  #@param {type:"boolean"}
use_drive(存到Google雲端硬碟)
_ = ab('ab_runs.py', 'estimate', '--variants', 要訓練的變體, '--folds', 折, '--seeds', 種子, '--workers', 1)
_ = ab('ab_launch.py', '--variants', 要訓練的變體, '--folds', 折, '--seeds', 種子, '--workers', 1, '--threads', 3, '--tag', 'colab')
_ = ab('ab_runs.py', 'compare', '--variants', 要訓練的變體, '--folds', 折, '--seeds', 種子)''')
step('畫出剛才那個模型的訓練過程', change='上一格改過變體、折、種子的話，這裡改成一樣的。',
     see='左圖：訓練 loss 和驗證 loss 隨輪數下降；右圖：驗證集 PD，虛線是最好的那一輪。')
code(r'''#@title 看一個模型的訓練過程（每一輪的驗證集 PD）
變體 = 'B1a_tddense'  #@param {type:"string"}
折 = 0  #@param {type:"integer"}
種子 = 1  #@param {type:"integer"}
run = OUT_AB / 變體 / 'runs' / 'B' / f'f{折}_s{種子}_w1'
h = json.load(open(run / 'history.json')); man = json.load(open(run / 'manifest.json'))
fig, ax = plt.subplots(1, 2, figsize=(13, 3.5))
ax[0].plot(h['loss'], label='訓練 loss'); ax[0].plot(h['val_loss'], label='驗證 loss'); ax[0].legend(); ax[0].set_xlabel('輪')
ax[1].plot(h['val_pd1'], 'g'); ax[1].axvline(man['best_epoch'] - 1, ls='--', c='k'); ax[1].set_xlabel('輪')
ax[1].set_title(f'驗證集 PD（實際 PFA 1%）：最好在第 {man["best_epoch"]} 輪，{man["best_val_pd1"]:.4f}')
plt.tight_layout(); plt.show()
print(f'參數 {man["params"]}、跑了 {man["epochs_run"]} 輪、{man["train_seconds"] / 60:.1f} 分鐘、環境 {man["env"]}')''')
mdS(r'''**怎麼讀這兩張圖**：loss 是模型「錯得多離譜」的分數，越低越好，訓練時會一直往下。右圖的驗證集 PD 會先上升、後來持平或下降；早停就是在它 20 輪都沒有再創新高時停下，並且退回到虛線那一輪的模型。''')

# ---- A4 CFAR
md(r'''---
## A4. CFAR 也在驗證集上挑參數（E1，研究室包第 7 步）

**CFAR**（恆定虛警率偵測）是傳統的雷達偵測方法：判斷一格有沒有人時，拿這一格的功率，除以旁邊「參考格」的平均（CA）、兩側平均取大的（GOCA）、或排序後的第 k 個（OS），超過門檻就算有人。「保護格」是緊鄰受測格、不拿來當參考的格子（人的反射會擴散到隔壁格）。

**為什麼要做**：學長拿 M36 和 CFAR 比，CFAR 用的是固定的 18 個參考格、6 個保護格；但 M36 是從 36 組網路設定裡挑出來的。只讓一邊挑設定，比較不公平。這一步讓 CFAR 也挑：參考格 8–54、保護格 0–6、OS 的排序位置是參考格數 × 0.5、0.625、0.75。每一折在**驗證集**上挑 PD 最高的設定，再把設定和門檻**原封不動**套到考試的錄製段和會議室。

⚠️ **揭露**：參考格的範圍擴大過兩次。第一次只到 24，多數折挑在 24（邊界）；擴到 40，又多數挑在 40；最後擴到 54（56 格能放的上限）。挑設定只用驗證集，但「範圍要多大」是看了前一輪結果才決定的。

CFAR 沒有隨機性，所以結果應該和 A100 **完全相同**。
''')
step('A4 CFAR 調參', change='不想等可以取消勾選「執行CFAR調參」，下一格會直接顯示 A100 的結果。',
     wait='約 2–10 分鐘。', see='最後印出 `和 A100 比對： 完全相同`，下面一張 6 列的表（CA、GOCA、OS 各兩列）。',
     bad='如果是「不同」，截圖給負責人（CFAR 沒有隨機性，不應該不同）。')
code(r'''#@title A4：CFAR 調參（約 2–10 分鐘；不想等可以取消勾選，直接看 A100 的結果）
執行CFAR調參 = True  #@param {type:"boolean"}
if 執行CFAR調參:
    shutil.rmtree(OUT_AB / 'cfar_tune', ignore_errors=True)
    _ = ab('ab_cfar_tune.py', log='cfar_tune_stdout.log')
    mine = pd.read_csv(OUT_AB / 'cfar_tune' / 'table_cfar_tuned.csv')
    ref = pd.read_csv(EXP / 'table_cfar_tuned.csv')
    print('\n和 A100 比對：', '完全相同' if mine.equals(ref) else '不同（見下表）')
    display(mine.merge(ref, on=['kind', 'setting'], suffixes=('_Colab', '_A100')))''')
step('每一折挑到的 CFAR 設定', see='15 列（5 折 × 3 種 CFAR），ref＝參考格數、guard＝保護格數。')
code(r'''#@title 每一折挑到的設定（A100 的結果；上一格有跑的話換成你的）
f = OUT_AB / 'cfar_tune' / 'table_cfar_tuned_per_fold.csv'
pf = pd.read_csv(f if f.exists() else EXP / 'table_cfar_tuned_per_fold.csv')
print('來源：', f if f.exists() else EXP / 'table_cfar_tuned_per_fold.csv')
display(pf[pf.setting == 'tuned'][['fold', 'kind', 'ref', 'guard', 'rank', 'val_PD_pct', 'test_PD_pct', 'test_PFA_pct', 'sf736_PD_pct']])''')
md(r'''**看到什麼**：CA 和 GOCA 幾乎每一折都挑到很多參考格（40–54）、保護格 0，也就是「用整條距離資料的平均當背景」。固定 18／6 是學長的設定，表現差很多。''')

# ---- A5 彙整
md(r'''---
## A5. 彙整成結果表（研究室包第 8 步）

`ab_compare.py` 做的事：
1. **定門檻**：每個模型在**驗證集**上找實際 PFA = 1% 的門檻，套到考試的錄製段和會議室。
2. **走廊 PD**：每個種子把 5 折的考試結果加總，得到一個 PD；再對種子取平均 ± 標準差。
3. **配對差**：同一個種子，變體的 PD 減 M36 的 PD（同樣的資料切法、同樣的隨機起點，只差那個零件）。「5 種子中變好」是配對差 > 0 的個數。
4. **95% 信賴區間（CI）**：把 15 段考試錄製「抽出放回」重抽 2,000 次，每次重算配對差，取中間 95% 的範圍。**CI 包含 0，就代表看不出差別**。這個 CI 只反映「換一批錄製段」的變異，不含種子的變異。
5. **會議室 PD**：每折都考全部 8 段，先算每折的 PD 再對 5 折平均，再對種子平均。

⚠️ 門檻是在驗證集定的，所以每個變體在考試資料上的**實際 PFA** 不一樣（約 1.06%–1.78%），PFA 比較高的變體 PD 會比較占便宜，表裡兩個一起看。

下面這格用 A100 訓練的 225 個模型留下的計數表（`expected/counts.csv`：每個模型、每段錄製的偵測數和誤報數），執行**同一支** `ab_compare.py` 重建結果表，並確認和 A100 的表每一格都相同。
''')
step('A5 重建結果表', wait='約 1–3 分鐘（重抽樣 2,000 次）。', see='最後一行 `和 A100 的 table_ablation.csv（列的順序不算）： 每一格都相同`。',
     bad='如果是「不同！」，截圖給負責人。')
code(r'''#@title A5：用 A100 的計數重建完整結果表（約 1–3 分鐘）
V8 = 'B1a_tddense,B1b_rnn,B1c_gru,B1d_mlp,B4_cellhead,B4b_cellhead174,A1a_globalminmax,A1b_logstd'
_ = ab('ab_compare.py', '--variants', V8, '--seeds', '1-5', '--from-counts', EXP / 'counts.csv', '--out', OUT_AB / 'compare_A100')
mine = pd.read_csv(OUT_AB / 'compare_A100' / 'table_ablation.csv'); ref = pd.read_csv(EXP / 'table_ablation.csv')
key = ['rule', 'variant']
same = mine.sort_values(key).reset_index(drop=True).equals(ref.sort_values(key).reset_index(drop=True))
print('和 A100 的 table_ablation.csv（列的順序不算）：', '每一格都相同' if same else '不同！')''')
step('顯示結果表', see='兩張表：上面是 9 個神經網路設定，下面是 6 列 CFAR。')
code(r'''#@title 結果表（規則 a，PFA 1%）
def show_table(tb, rule='a_per_cell'):
    t = tb[tb.rule == rule].copy()
    out = pd.DataFrame({'變體': t.variant.map(NAMES), '參數': t.params,
                        '走廊 PD (%)': t.PD_pct.map('{:.2f}'.format) + ' ± ' + t.PD_sd.map('{:.2f}'.format),
                        '實際 PFA (%)': t.PFA_pct, '配對差 (pp)': t.diff_pp, '5 種子中變好': t.seeds_better,
                        '95% CI (pp)': '[' + t.diff_CI95_lo.astype(str) + ', ' + t.diff_CI95_hi.astype(str) + ']',
                        '會議室 PD (%)': t.SF736_PD_pct.map('{:.2f}'.format) + ' ± ' + t.SF736_PD_sd.map('{:.2f}'.format)})
    display(out.reset_index(drop=True))
show_table(mine)
cf = pd.read_csv(EXP / 'table_cfar_tuned.csv')
cf['方法'] = cf.kind + '-CFAR ' + cf.setting.map({'tuned': '驗證集挑參數', 'default_18_6': '固定 18／6（學長的比較）'})
display(cf[['方法', 'corridor_PD_pct', 'corridor_PFA_pct', 'sf736_PD_pct']].rename(columns={'corridor_PD_pct': '走廊 PD (%)', 'corridor_PFA_pct': '實際 PFA (%)', 'sf736_PD_pct': '會議室 PD (%)'}))''')
mdS(r'''**怎麼讀這張表**（一欄一欄看）：
- **走廊 PD**：5 個種子的平均 ± 標準差。標準差大，代表換種子結果變很多。
- **實際 PFA**：門檻套到考試資料後真正的誤報率。理想是 1%，實際在 1.06%–1.78% 之間。
- **配對差**：負的代表變體比 M36 差，正的代表比較好。
- **95% CI**：如果這個範圍**同時有負數和正數（包含 0）**，就是「看不出差別」。例如 B1a 是 [−2.08, 1.42]，包含 0，所以「LSTM 換掉之後看不出差別」。
- **會議室 PD**：換到沒看過的房間的表現。B4、B4b 在這一欄比 M36 高很多（44–45% vs 32%）。''')
step('畫圖：走廊 vs 會議室', see='一張長條圖，藍色是走廊、橘色是會議室，兩條虛線是調參後 CA-CFAR 的水準。')
code(r'''#@title 圖：走廊 vs 會議室
t = mine[mine.rule == 'a_per_cell']
fig, ax = plt.subplots(figsize=(11, 4.5))
x = np.arange(len(t))
ax.bar(x - 0.2, t.PD_pct, 0.4, yerr=t.PD_sd, label='走廊（考試錄製段）', color='tab:blue', capsize=3)
ax.bar(x + 0.2, t.SF736_PD_pct, 0.4, yerr=t.SF736_PD_sd, label='會議室 SF736（從沒訓練過）', color='tab:orange', capsize=3)
for _, r in cf[cf.setting == 'tuned'].iterrows():
    if r.kind == 'CA':
        ax.axhline(r.corridor_PD_pct, c='tab:blue', ls='--', lw=1, label=f'CA-CFAR 調參：走廊 {r.corridor_PD_pct}%')
        ax.axhline(r.sf736_PD_pct, c='tab:orange', ls='--', lw=1, label=f'CA-CFAR 調參：會議室 {r.sf736_PD_pct}%')
ax.set_xticks(x); ax.set_xticklabels([NAMES[v] for v in t.variant], rotation=25, ha='right')
ax.set_ylabel('PD (%)，PFA 1%，規則 a'); ax.legend(fontsize=8, loc='lower right'); ax.set_title('依錄製段切法（誤差線：5 個種子的標準差）')
plt.tight_layout(); plt.show()''')
step('規則 c 的結果表', see='和上面同樣格式的表，數字整體比規則 a 高（±2 格都算對）。')
code(r'''#@title 規則 c（相鄰合併、±2 格都算對）的結果表
show_table(mine, 'c_merge_tol2')''')
step('彙整自己訓練的模型（選做）',
     see='只在 Colab 上示範訓練 1 個模型時，會印「還沒湊齊…」，這是正常的。要湊齊 9 個設定 × 5 折 × 同一個種子才會彙整，那要用研究室包或 A100。')
code(r'''#@title 自己訓練的模型湊齊了嗎？湊齊就用同一支程式彙整、並和 A100 比對
need = ['base'] + V8.split(',')
seeds_ok = [s for s in range(1, 6) if all((OUT_AB / v / 'runs' / 'B' / f'f{f}_s{s}_w1' / 'DONE').exists() for v in need for f in range(5))]
if not seeds_ok:
    have = sorted(p.parent.relative_to(OUT_AB).as_posix() for p in OUT_AB.glob('*/runs/B/*/DONE'))
    print('還沒湊齊（要 9 個設定 × 5 折 × 同一個種子）。目前完成的模型：', have or '沒有')
else:
    s = ','.join(map(str, seeds_ok)); print('湊齊的種子：', s)
    _ = ab('ab_compare.py', '--variants', V8, '--seeds', s, '--workers', 2)
    _ = ab('ab_compare.py', '--variants', V8, '--seeds', s, '--from-counts', EXP / 'counts.csv', '--out', OUT_AB / 'compare_A100_same_seeds')
    _ = ab('ab_check_expected.py', '--mine', OUT_AB / 'compare' / 'table_ablation.csv', '--ref', OUT_AB / 'compare_A100_same_seeds' / 'table_ablation.csv',
           '--full', EXP / 'table_ablation.csv', '--cfar-mine', (OUT_AB / 'cfar_tune' / 'table_cfar_tuned.csv') if (OUT_AB / 'cfar_tune' / 'table_cfar_tuned.csv').exists() else EXP / 'table_cfar_tuned.csv',
           '--cfar-ref', EXP / 'table_cfar_tuned.csv', '--seeds', s, '--out', OUT_AB / 'summary.md')''')

md(r'''### A 部分的結論（依錄製段切法）

1. **LSTM 本身不是效能的來源。** 換成沒有記憶的逐格 Dense（B1a），走廊 PD 只差 −0.28 pp，CI [−2.08, 1.42] 包含 0；換成 SimpleRNN、GRU 也一樣看不出差別。M36 的 LSTM 是沿「距離格」讀，不是沿時間讀。
2. **Flatten＋全連接讓模型比較難推廣到新房間。** 換成逐格輸出（B4、B4b），走廊 PD 不變，會議室 PD 從 32.0% 提高到 44–45%，會議室的實際 PFA 反而比較低（B4 1.30%、B4b 1.46%，M36 1.71%）。B4b 參數量和 M36 相同，排除了「只是模型變小」。走廊那邊 B4b 的實際 PFA 比較高（1.78% vs 1.37%）。
3. **CFAR 只要參數也調過，就和 M36 差不多。** CA-CFAR 調參後走廊 56.9%、會議室 39.0%；M36 是 54.3%、32.0%。走廊的差距（2.5 pp）比 M36 自己不同種子之間的標準差（2.59）還小，只能說兩者差不多。
4. **每幀縮放**：A1a −3.0 pp（CI 包含 0），A1b 沒有差別。
5. Akhtar 的逐格 MLP（B1d，4,001 個參數）走廊比較差（−6.2 pp，5 個種子都比較差），會議室反而比 M36 好（37.6% vs 32.0%）。
''')

# ================================================================ B
md(r'''---
# B. 學長的切法：每段錄製前 80% 訓練、後 20% 測試''')
mdW(r'''照學長 `LSTM_norm.py:87-91`：每段走廊錄製 `k = int(幀數 × 0.8)`，前 k 幀訓練（共 11,527 幀）、其餘測試（2,892 幀）。訓練固定 150 輪、沒有驗證集、沒有早停；門檻在**測試集**上定在實際 PFA 1%（學長是用測試集從 36 組挑出 M36）。會議室沿用同一個門檻。

同一段錄製前後的幀幾乎一樣，所以這個切法量到的是「認不認得看過的錄製」。B 部分的目的是說明學長的 98.8% 怎麼來的，以及在這個切法下消融結論會怎麼變。''')
mdS(r'''## 學長的切法是什麼，為什麼要另外跑

學長的程式 `LSTM_norm.py` 第 87–91 行：每段走廊錄製取 `k = int(幀數 × 0.8)`，**前 k 幀拿來訓練、後面的幀拿來測試**。15 段錄製加起來，訓練 11,527 幀、測試 2,892 幀（論文 p.73 寫的就是 2,892）。

這個切法的問題：雷達一秒錄很多幀，**同一段錄製裡，人站的位置、房間的回波，前後幾乎一樣**。所以後 20% 的考題，模型在前 80% 已經看過幾乎一模一樣的題目，等於考古題。A 部分的依錄製段切法就是為了避開這件事：考試的錄製段整段沒看過。

B 部分照學長的做法再跑一次，有三個目的：
1. 確認學長的 98.8% 用我們的程式也算得出來（B1）。
2. 看 CFAR 在這個切法下表現如何（CFAR 沒有訓練，不會認得錄製段，所以換切法應該幾乎不變）。
3. 用同樣的 8 個變體重訓，看消融的結論在學長的切法下會不會不一樣（B2、B3）。

**B 部分和 A 部分不同的地方**（都照學長的做法）：
- 沒有驗證集、沒有早停：每個模型固定訓練 150 輪。
- **門檻在測試集上定**（測試集上實際 PFA = 1% 的那一點）。學長的 M36 也是看測試集從 36 組裡挑出來的。這樣做分數會偏高，但這正是學長論文的條件。
- 每個變體 1 個切法 × 5 個種子 = 5 個模型（A 部分是 5 折 × 5 種子 = 25 個）。
- 會議室 8 段錄製一樣從來不訓練，用同一個門檻去考。
''')

# ---- B1
mdW(r'''## B1. 學長切法下的 M36 vs CFAR（`ab_origsplit_cfar.py`）

M36 用學長的 `LSTM_norm_model36_epoch150.h5`；CFAR 網格和 A4 相同，設定和門檻在測試集上挑（T）。另外也算了「在前 80% 上挑，再套到後 20%」（V），CFAR 結果幾乎一樣。應該和 A100 相同。''')
mdS(r'''## B1. 學長切法下的 M36 vs CFAR

這一格執行 `ab_origsplit_cfar.py`：
- **M36**：直接用學長的模型檔 `LSTM_norm_model36_epoch150.h5`（第 0 步已經下載），在後 20% 上預測。
- **CFAR**：CA、GOCA、OS 三種，參數網格和 A4 相同。學長的固定 18／6 一列，調參後一列。
- **兩種挑法**：T＝設定和門檻都在測試集（後 20%）上挑，這是學長的做法；V＝在前 80% 上挑，再原封不動套到後 20%。CFAR 沒有訓練，前 80% 對它來說是乾淨的調參資料。
- **會議室**：CFAR 用 V 挑好的設定和門檻；M36 用 T 的門檻。
''')
step('B1 學長切法的 M36 vs CFAR', wait='約 2–10 分鐘。',
     see='開頭一行 `{\'train80\': 11527, \'test20\': 2892, \'sf736\': 6101}`，最後是 `和 A100 比對： 相同`，下面一張 7 列的表（M36 一列、三種 CFAR 各兩列）。',
     bad='比對結果是「有差異」時會印出差多少；差在 1e-6 以下是浮點誤差，可以忽略。更大的差異請截圖給負責人。')
code(r'''#@title B1：學長切法下的 M36 vs CFAR（約 2–10 分鐘）
(OUT_AB / 'origsplit' / 'table_origsplit.csv').unlink(missing_ok=True)
_ = ab('ab_origsplit_cfar.py', '--model', M36_H5, log='origsplit_cfar_stdout.log')
mine = pd.read_csv(OUT_AB / 'origsplit' / 'table_origsplit.csv'); ref = pd.read_csv(EXO / 'table_origsplit.csv')
num = [c for c in ref.columns if ref[c].dtype.kind == 'f']
diff = float(np.nanmax(np.abs(mine[num].values - ref[num].values)))
txt = [c for c in ref.columns if c not in num]
same_txt = mine[txt].fillna('').astype(str).equals(ref[txt].fillna('').astype(str))
print('\n和 A100 比對：', '相同' if diff == 0 and same_txt else f'有差異：數字最多差 {diff:.2e}；挑到的設定{"相同" if same_txt else "不同"}')''')
step('B1 結果表', see='一張 7 列的表。M36 的「測試集 PD」約 98.81，CA-CFAR 固定 18／6 約 28.54、調參約 51.71。')
code(r'''#@title B1 結果表（規則 a，PFA 1%）
o = pd.read_csv(OUT_AB / 'origsplit' / 'table_origsplit.csv')
pct = lambda s: (s * 100).round(2)
display(pd.DataFrame({'方法': o.method + ' ' + o.setting,
                      'T 挑到的設定': o.T_cfg.fillna('—'), '後20% PD（T，學長的做法）': pct(o.T_test_PD),
                      'V 挑到的設定': o.V_cfg, '後20% PD（V）': pct(o.V_test_PD), '後20% 實際PFA（V）': pct(o.V_test_PFA),
                      '會議室 PD': pct(o.sf736_PD_T.fillna(o.sf736_PD_V)), '會議室 實際PFA': pct(o.sf736_PFA_T.fillna(o.sf736_PFA_V))}))''')
md(r'''**看到什麼**：
- 學長的 M36 在後 20% 是 **98.81%**，和學長的結果一致；學長比較用的 CA-CFAR 固定 18／6 只有 28.54%。
- CFAR 只要調參數，CA 就到 51.71%（參考格 54、保護格 0），比固定 18／6 高 23 pp。
- CFAR 換切法幾乎不變（A 部分調參後 CA 是 56.89%）；M36 從 98.8% 掉到 54.3%。差別在於 M36 有訓練、會認得看過的錄製段。
- **會議室那一欄要小心**：測試集上定的門檻套到會議室後，M36 的實際 PFA 變成約 3.9%，CA-CFAR 只有約 1.3%。PFA 不同，PD 不能直接比。
''')

# ---- B2
mdW(r'''## B2. 學長切法：示範訓練 1 個模型（`ab_launch_orig.py` → `ab_train_orig.py`）

預設 B1a、種子 1（A100 上 7.7 分鐘）。訓練完用 `ab_compare_orig.py --ref` 和 A100 的同一個模型逐一比對 6 個數字；換一台 CPU 會分岔，「不同」是正常的。A1 的縮放參數只用前 80% 算。''')
mdS(r'''## B2. 學長切法的訓練（示範 1 個模型）

訓練用 `ab_train_orig.py`（`ab_launch_orig.py` 負責排程，已完成的會跳過）：
- 特徵、網路、種子、執行緒、確定性模式都和 A 部分的 `ab_train.py` 相同。
- 不同的只有切法和訓練長度：前 80% 訓練、**固定 150 輪、沒有驗證集、沒有早停**（照學長）。A1a、A1b 的縮放參數只用前 80% 算。
- 每個模型存下：模型檔、後 20% 和會議室的預測值、每一輪的 loss。

A100 上每個模型花多久（3 執行緒、同時 15 個）：下面先印出來。Colab 上預設只訓練 **B1a、種子 1**，最快的一個。
''')
step('A100 上學長切法每個模型花多久', see='一張 9 列的表，B1a 約 7.7 分鐘、M36（base）約 50 分鐘、B4b 約 100 分鐘。')
code(r'''#@title A100 上學長切法每個模型花多久（ablation_package/expected/origsplit/runs_origsplit_A100.csv）
ro = pd.read_csv(EXO / 'runs_origsplit_A100.csv')
display(ro.groupby('variant', sort=False).agg(模型數=('seed', 'size'), 參數=('params', 'first'), 平均分鐘=('train_seconds', lambda s: round(s.mean() / 60, 1)),
                                              最後一輪loss平均=('loss_last', 'mean')).reindex(list(NAMES)))''')
step('B2 示範訓練', press='先看右邊的表單，再按 ▶',
     change='預設（B1a_tddense、種子 1）就好。勾「存到Google雲端硬碟」的話，結果存在自己的雲端硬碟。',
     wait='Colab 上約 10–20 分鐘（固定 150 輪）。訓練時每一輪會寫進記錄檔，畫面上要到訓練完才會一次印出結果。',
     see='`這次要跑 1 個`、`完成 B1a_tddense_s1`、`ALL_DONE`；接著是 `和參考（A100）逐一比對`，最後一行 `0/1 個模型的數字和 A100 完全相同` 或 `1/1 …`，兩種都正常；再下一行「base 和變體還沒有在同一個種子都訓練完，先不彙整成表」也是正常的。',
     bad='出現 `HAS_FAILURES` 或紅色錯誤：打開 `out_ablation/logs/origsplit/B1a_tddense_s1.log` 看最後幾行，截圖給負責人。')
code(r'''#@title B2（示範）：學長切法訓練
要訓練的變體 = 'B1a_tddense'  #@param {type:"string"}
種子 = '1'  #@param {type:"string"}
存到Google雲端硬碟 = False  #@param {type:"boolean"}
use_drive(存到Google雲端硬碟)
_ = ab('ab_launch_orig.py', '--variants', 要訓練的變體, '--seeds', 種子, '--workers', 1, '--threads', 3)
_ = ab('ab_compare_orig.py', '--variants', 要訓練的變體, '--seeds', 種子, '--out', OUT_AB / 'origsplit_mine', '--ref', EXO / 'per_model_origsplit.csv')''')
step('畫出剛才那個模型的 loss', change='上一格改過變體、種子的話，這裡改成一樣的。',
     see='一條往下降的曲線（150 輪），紅點是 A100 同一個模型最後一輪的 loss。')
code(r'''#@title 學長切法：一個模型的訓練 loss，和 A100 比
變體 = 'B1a_tddense'  #@param {type:"string"}
種子 = 1  #@param {type:"integer"}
run = OUT_AB / 變體 / 'runs' / 'O' / f'f0_s{種子}_w1'
h = json.load(open(run / 'history.json')); man = json.load(open(run / 'manifest.json'))
r = ro[(ro.variant == 變體) & (ro.seed == 種子)]
fig, ax = plt.subplots(figsize=(8, 3.5))
ax.plot(np.arange(1, len(h['loss']) + 1), h['loss'], label='這台的訓練 loss')
if len(r):
    ax.plot(150, r.loss_last.iloc[0], 'ro', label=f'A100 最後一輪 {r.loss_last.iloc[0]:.5f}')
ax.set_yscale('log'); ax.set_xlabel('輪'); ax.legend(); plt.tight_layout(); plt.show()
print(f'這台最後一輪 loss {h["loss"][-1]:.5f}、{man["train_seconds"] / 60:.1f} 分鐘；幀數 {man["frames"]}')''')

# ---- B3
mdW(r'''## B3. 學長切法的結果表（45 個模型），兩種切法並排

用 A100 的每模型結果（`expected/origsplit/per_model_origsplit.csv`，9 個設定 × 5 種子）執行同一支 `ab_compare_orig.py` 重建表，確認和 A100 的表相同。門檻在測試集定，沒有重抽樣 CI（每次重抽都要重畫 ROC）。''')
mdS(r'''## B3. 學長切法的結果表，和兩種切法並排

A100 上已經把 9 個設定 × 5 個種子 = 45 個模型都訓練完（共 151 分鐘）。每個模型算出 6 個數字，存在 `expected/origsplit/per_model_origsplit.csv`：
- `PD_a`、`PD_c`：後 20% 在實際 PFA 1% 的 PD（規則 a、c），門檻在後 20% 上定。
- `SF_PD`、`SF_PFA`：同一個門檻套到會議室的 PD 和實際 PFA。
- `PD05`、`PFA05`：門檻固定 0.5（學長論文用的）的 PD 和 PFA。

這一格用**同一支** `ab_compare_orig.py` 把這 45 列彙整成表，並確認和 A100 的表每一格都相同。和 A 部分的不同：沒有重抽樣 CI（每重抽一次都要在測試集上重畫 ROC、重定門檻），只看種子之間的標準差和配對差。
''')
step('B3 重建學長切法的結果表', wait='幾秒鐘。', see='最後一行 `和 A100 的 table_origsplit_nn.csv： 每一格都相同`。', bad='「不同！」請截圖給負責人。')
code(r'''#@title B3：用 A100 的每模型結果重建學長切法的結果表
_ = ab('ab_compare_orig.py', '--from-per-model', EXO / 'per_model_origsplit.csv', '--out', OUT_AB / 'origsplit_A100')
on = pd.read_csv(OUT_AB / 'origsplit_A100' / 'table_origsplit_nn.csv'); ref = pd.read_csv(EXO / 'table_origsplit_nn.csv')
print('和 A100 的 table_origsplit_nn.csv：', '每一格都相同' if on.equals(ref) else '不同！')''')
step('兩種切法並排的表', see='一張 9 列的表加上 CA-CFAR 兩列。左邊三欄是學長切法，右邊兩欄是依錄製段切法（A 部分）。')
code(r'''#@title 兩種切法並排（規則 a，PFA 1%）
ra = pd.read_csv(EXP / 'table_ablation.csv'); ra = ra[ra.rule == 'a_per_cell'].set_index('variant')
o = on.set_index('variant')
tb = pd.DataFrame({'變體': [NAMES[v] for v in o.index],
                   '學長切法：走廊後20% PD': o.PD_a.map('{:.2f}'.format) + ' ± ' + o.PD_a_sd.map('{:.2f}'.format),
                   '學長切法：配對差 (pp)': o.diff_a, '學長切法：5種子中變好': o.seeds_better,
                   '學長切法：會議室 PD（實際PFA）': o.SF736_PD.map('{:.1f}'.format) + '（' + o.SF736_PFA.map('{:.1f}'.format) + '%）',
                   '依錄製段：走廊 PD': ra.loc[o.index, 'PD_pct'].values, '依錄製段：配對差 (pp)': ra.loc[o.index, 'diff_pp'].values,
                   '依錄製段：會議室 PD': ra.loc[o.index, 'SF736_PD_pct'].values})
ot = pd.read_csv(EXO / 'table_origsplit.csv'); ct = pd.read_csv(EXP / 'table_cfar_tuned.csv')
for st, lab, key in (('固定 18/6', 'CA-CFAR 固定 18／6', 'default_18_6'), ('調參', 'CA-CFAR 調參', 'tuned')):
    r = ot[(ot.method == 'CA-CFAR') & (ot.setting == st)].iloc[0]; c = ct[(ct.kind == 'CA') & (ct.setting == key)].iloc[0]
    tb.loc[len(tb)] = [lab, f'{r.T_test_PD * 100:.2f}', '—', '—', f'{r.sf736_PD_V * 100:.1f}（{r.sf736_PFA_V * 100:.1f}%）',
                       c.corridor_PD_pct, '—', c.sf736_PD_pct]
display(tb)''')
step('畫圖：兩種切法的配對差', see='一張橫向長條圖。灰色是學長切法、藍色是依錄製段；越往左代表拿掉那個零件掉越多。')
code(r'''#@title 圖：每個變體的配對差，兩種切法並排
v8 = [v for v in o.index if v != 'base']
y = np.arange(len(v8))
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.barh(y + 0.2, o.loc[v8, 'diff_a'], 0.4, color='gray', label='學長切法（後 20%）')
ax.barh(y - 0.2, ra.loc[v8, 'diff_pp'], 0.4, color='tab:blue', label='依錄製段 5 折')
ax.axvline(0, c='k', lw=0.8); ax.set_yticks(y); ax.set_yticklabels([NAMES[v] for v in v8]); ax.invert_yaxis()
ax.set_xlabel('配對差：變體 − M36（pp，走廊，規則 a）'); ax.legend(loc='lower left'); ax.set_title('同一個零件，換一種切法，重要性完全不同')
plt.tight_layout(); plt.show()''')
md(r'''### B 部分的結論（學長切法）

| | 學長切法 | 依錄製段切法 |
|---|---|---|
| M36 走廊 PD | 98.76 ± 0.16（重訓 5 種子；學長的模型 98.81） | 54.34 ± 2.59 |
| LSTM 換掉（B1a、B1b、B1c） | 差 0.1–0.3 pp | 差 −0.6～+0.7 pp，CI 包含 0 |
| Flatten＋全連接換成逐格輸出（B4、B4b） | **掉 5.3–5.6 pp**，5 個種子都比較差 | 走廊不變，會議室高 12–13 pp |
| Akhtar 逐格 MLP（B1d） | **掉 32.3 pp** | 掉 6.2 pp，會議室反而比較好 |
| 共用 min-max（A1a） | **掉 59 pp**，5 個種子之間差很多（標準差 16.5） | 掉 3.0 pp，CI 包含 0 |
| CA-CFAR 調參 | 51.71 | 56.89 |

1. **LSTM 在兩種切法下都不是效能的來源。**
2. **Flatten＋全連接和每幀縮放，只在學長的切法下顯得重要。** Flatten 讓每一格有自己的權重，可以記住「這段錄製的人站在哪幾格」；後 20% 和前 80% 是同一段錄製，這個記憶直接派上用場。換到沒看過的錄製段（依錄製段切法、會議室），就用不上了。所以「選 Flatten＋全連接」這個設計，是被有洩漏的切法挑出來的（這是推論，還沒有直接證明）。
3. **CFAR 換切法幾乎不變，M36 掉了 44 pp。** 學長「M36 遠勝 CFAR」的差距，主要來自切法和只有 M36 挑過設定。
4. **注意**：學長切法的會議室 PD，所有神經網路的實際 PFA 都在 1.8%–5.6%（遠高於 1%），不能直接當 PD 比；A1a 的 5 個種子之間差很多，這一列先不要拿來下結論。
''')
mdS(r'''**怎麼讀上面的圖和表**：同一個零件，在兩種切法下的「配對差」如果差很多，代表這個零件的重要性**取決於切法**。B4、B4b、A1a 在學長切法（灰色）掉很多，在依錄製段（藍色）掉得很少或沒掉（CI 都包含 0）；B1d 在學長切法掉 32 pp，依錄製段只掉 6 pp。這就是說「這些零件的好處，大部分只在考古題上才看得到」。

完整報告：`workspace/ablation/report_ablation_phase1.md` 和「消融實驗第 1 階段 結果說明」PDF（向負責人索取）。''')
mdW(r'''完整報告：`workspace/ablation/report_ablation_phase1.md`、「消融實驗第 1 階段 結果說明」PDF。''')

for who, (path, title) in OUTS.items():
    build([(k, t) for w, k, t in cells if who in w], path, title)
    print('寫入', path.name, sum(who in w for w, _, _ in cells), '格')
