"""產生 M36_消融實驗第1階段.ipynb：實驗室包 ablation_package/ 的 Colab 版（同一份程式、同樣的說明）。
執行：python tools/build_nb4.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nbbuild import SETUP, build          # noqa: E402

OUT = Path(__file__).resolve().parents[1] / 'M36_消融實驗第1階段.ipynb'
cells = []
md = lambda t: cells.append(('md', t))
code = lambda t: cells.append(('code', t))

# ---------------------------------------------------------------- 開頭
md(r'''# M36 消融實驗第 1 階段：程式、說明、在 Colab 上實際跑

**消融實驗**就是「一次只拿掉或換掉一個零件，看效能掉多少」。掉越多，代表那個零件越重要；沒掉，代表那個零件不是效能的來源，論文說它重要的理由就站不住。

這本筆記本是研究室 Windows 一鍵包（`消融實驗/一鍵跑完.bat`）的 Colab 版：
- **程式完全相同**：這裡執行的就是 `ablation_package/scripts/` 裡的那幾支 `.py`，沒有另外改寫。
- **環境相同**：另外建一個 Python 3.10 + TensorFlow 2.11 的環境（和研究室包、A100 一樣），只用 CPU。
- **步驟相同**：第 4～8 步對應研究室包的 4～8 號 `.bat`（第 1～3 步是裝 Ubuntu、下載資料、建 Python 環境，在 Colab 上由第 0 步代替）。
- **資料比較小**：只需要 23 段雷達 IQ 錄製（約 3 MB，跟著程式一起下載），不需要下載學長 8 GB 的資料包。學長存下的特徵和標籤檔，改用「內容指紋」比對（第 4 步）。

### 在 Colab 上能跑到哪裡

| 步驟 | 在 Colab 上 | 時間（Colab 免費版 CPU，推估） |
|---|---|---|
| 0 準備環境 | 全部 | 約 3–5 分鐘 |
| 4 檢查資料和程式 | 全部 | 約 1 分鐘 |
| 5、6 訓練 | **只跑幾個模型示範**（預設 1 個）。全部 45 個（快速版）或 225 個（完整版）在 Colab 免費版要好幾天，請用研究室包或 A100 | 每個模型約 5–40 分鐘 |
| 7 CFAR 調參 | 全部；結果應該和 A100 完全相同 | 約 2–10 分鐘（A100 上 1.7 分鐘） |
| 8 彙整 | 用 A100 跑完 225 個模型留下的「計數表」重建完整結果表（和報告的表每一格都相同）；你自己訓練的模型如果湊齊了，也會一起彙整 | 約 1–3 分鐘 |

### 怎麼用

從上往下按每一格左邊的 ▶。有表單的格子（右邊有輸入框）可以改設定再執行。

### 名詞

- **偵測率 PD**：真的有人的格子，被抓到的比例（越高越好）。**誤報率 PFA**：沒人的格子，被說成有人的比例（越低越好）。
- **門檻**：模型對每一格輸出 0～1 的機率，超過門檻就算有人。門檻越低，PD 越高、PFA 也越高，所以比較 PD 一定要在**同樣的 PFA** 下比。這裡一律在「驗證集上實際 PFA = 1%」的地方定門檻。
- **種子（seed）**：訓練開始時隨機數的起點。同樣的設定、不同的種子，訓練出來的模型會有點不同，所以每個設定訓練好幾個種子取平均。
- **走廊／會議室**：15 段走廊錄製用來訓練和考試；8 段會議室（SF736）錄製**從來不拿來訓練**，用來看模型換到新房間還準不準。
- **規則 a**：每一格分開算，偵測到的格子要**剛好**是標籤那一格。**規則 c**：相鄰的偵測合併成一個，離標籤 ±2 格內都算對。主要結果用規則 a。
''')
code(SETUP + r'''
# ---- 消融實驗用的設定 ----
from pathlib import Path
import json, shutil, time
import senior as S                                  # 借用它建立 Python 3.10 + TensorFlow 2.11 環境的函式
ROOT = Path(WORK).parent                            # 整個 m36-repro
AB = ROOT / 'ablation_package' / 'scripts'          # 研究室包的消融程式（就是這幾支）
EXP = ROOT / 'ablation_package' / 'expected'        # A100 的結果（對照用）
os.environ.update(RC=str(Path(WORK).parent), DATA_IQ=str(Path(WORK) / 'data' / 'iq'), DATA_PY=str(Path(WORK) / 'data' / 'no_mat'),
                  RT_SCRIPTS=str(AB), MPLBACKEND='Agg', PYTHONUNBUFFERED='1')
os.environ.setdefault('OUT_AB', '/content/out_ablation' if os.path.exists('/content') else str(Path(WORK).parent / 'out_ablation'))
OUT_AB = Path(os.environ['OUT_AB']); OUT_AB.mkdir(parents=True, exist_ok=True)
print('消融程式：', AB)
print('結果存在：', OUT_AB)

S.make_env()                                        # 第一次約 1–2 分鐘；版本全部寫死在 requirements_tf211.txt
PY = str(S.PY)


def ab(script, *args, log=None):
    """用 Python 3.10 + TensorFlow 2.11 環境執行一支消融程式，輸出即時顯示（研究室包第 4～8 步也是這樣執行同一支程式）。"""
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


sys.path.insert(0, str(AB))
import ab_common as A                               # 不訓練的部分（特徵、標籤、變體表）在這本筆記本裡直接用，畫圖說明
print('變體數：', len(A.VARIANTS))''')

# ---------------------------------------------------------------- 1. 總覽
md(r'''---
## 1. 第 1 階段要比哪些東西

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
| E1 | 傳統 CFAR 的參數也在驗證集上挑（不再固定 18／6） | 學長「M36 遠勝 CFAR」的比較公平嗎？ |

第 2 階段（視窗大小 A2、多幀 B2、tanh／BN 的 B3、標籤 C1／C2）還沒跑，這本不包含。

**程式在哪裡**（都在 `ablation_package/scripts/`；建議照這個順序看）：

| 檔案 | 做什麼 | 對應研究室包 |
|---|---|---|
| `ab_common.py` | 變體設定表 `VARIANTS`；從 IQ 算特徵和標籤；`build_model` 建各種網路（基準直接呼叫學長的 `create_model`） | 每一步都用 |
| `rt_common.py` | 5 折切法、CFAR、偵測評估、學長的 `create_model`（從 11/29 重新訓練包原樣複製，沒有改） | 每一步都用 |
| `ab_check0.py` | 檢查：重算的特徵和標籤和學長的檔案逐位元相同、每個變體建得出來 | 第 4 步 |
| `ab_train.py` | 訓練一個模型（一個變體、一折、一個種子） | 第 5、6 步 |
| `ab_launch.py` | 排很多個 `ab_train.py` 同時跑；已完成的自動跳過 | 第 5、6 步 |
| `ab_runs.py` | 粗估時間；訓練完和 A100 比對每個模型的訓練過程 | 第 5、6 步 |
| `ab_cfar_tune.py` | E1：CFAR 參數在驗證集上挑 | 第 7 步 |
| `ab_compare.py` | 彙整：配對差、5 種子中變好幾個、重抽樣 95% 信賴區間 | 第 8 步 |
| `ab_check_expected.py` | 和 A100 的結果逐項比對 | 第 8 步 |
''')
code(r'''#@title 變體設定表（ab_common.VARIANTS），第 1 階段的列標出來
P1 = ['base', 'B1a_tddense', 'B1b_rnn', 'B1c_gru', 'B1d_mlp', 'B4_cellhead', 'B4b_cellhead174', 'A1a_globalminmax', 'A1b_logstd']
params = json.load(open(EXP / 'params.json'))
rows = []
for v, c in A.VARIANTS.items():
    ch = {k: x for k, x in {**c['feat'], **c['arch']}.items() if (A.BASE_FEAT | A.BASE_ARCH).get(k) != x}
    rows.append(dict(變體=v, 第1階段='✓' if v in P1 else '', 和M36不同的設定=ch or '（無）', 參數量=params.get(v, ''), 說明=c['note']))
pd.set_option('display.max_colwidth', 90)
display(pd.DataFrame(rows))''')

# ---------------------------------------------------------------- 4. 檢查
md(r'''---
## 2. 第 4 步：訓練前先檢查資料和程式

消融實驗每次只改一個零件，所以「什麼都不改」的版本（base）必須和學長的 M36 **完全相同**，比較才有意義。這一步檢查三件事：

1. **特徵和標籤**：`ab_common` 從雷達 IQ 重新算出來的特徵（每格 19 個數）和標籤（哪一格有人），和學長用 MATLAB 存下的 `X_*_R18G6_norm.mat`、`y_*_R18G6.mat` 逐位元相同（23 段錄製每一個數字都一樣）。Colab 上沒有下載學長的 `.mat`，所以比對的是學長檔案內容的 **SHA-256 指紋**：指紋可以想成檔案內容的身分證號碼，差一個位元就完全不同。
2. **CFAR 視窗**：用學長的迴圈寫法再算一次，和向量化的寫法相同。
3. **20 個變體都建得出模型**，印出參數量（M36 應該是 35,976）。

研究室包是 `4_檢查資料和程式.bat`，執行的是同一支 `ab_check0.py`。最後應該印出 **ALL_OK**。
''')
code(r'''#@title 第 4 步：檢查（約 1 分鐘）
out = ab('ab_check0.py', log='check0_stdout.log')
assert out.strip().endswith('ALL_OK'), '檢查沒有通過'
print('\n第 4 步完成：ALL_OK')''')

md(r'''### 資料怎麼切：依錄製段 5 折交叉驗證

15 段走廊錄製分成 5 組。第 k 折：第 k 組考試（測試集）、第 k+1 組用來**挑門檻和決定何時停止訓練**（驗證集）、其餘 3 組訓練。輪 5 次，每段錄製都正好考一次試。

同一段錄製**不會**同時出現在訓練和考試。學長原本的做法是每段錄製前 80% 的幀訓練、後 20% 考試，同一段錄製前後的幀幾乎一樣，等於考古題，分數會虛高（M36 解說筆記本第 9 部分）。
''')
code(r'''for k in range(A.C.N_FOLDS):
    sp = A.C.fold_split(k)
    fr = {p: sum(len(A.recording(n)['P']) for n in names) for p, names in sp.items()}
    print(f'第 {k} 折　考試 {sp["test"]}（{fr["test"]} 幀）　驗證 {sp["val"]}（{fr["val"]} 幀）　訓練 {len(sp["train"])} 段（{fr["train"]} 幀）')
print('會議室 SF736（每一折都拿來考，從不訓練）：', A.C.SF736)''')

# ---------------------------------------------------------------- 變體的內容
md(r'''---
## 3. 每個變體到底改了什麼（看程式和圖）

### A1：縮放方式

M36 每一幀各自做 min-max：這一幀最小的格變 0、最大的變 1。好處是不管人離雷達多遠、訊號多強，峰都是 1；壞處是**丟掉了絕對強度**，而且沒人的幀也一定有一格是 1。
- **A1a**：整個訓練集共用一組最小值、最大值（只用訓練的錄製段算，避免偷看考試資料）。
- **A1b**：先取 log10(功率+1)，再用訓練集的平均和標準差標準化。

下面同一幀用三種方式縮放，看長什麼樣子。
''')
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

`ab_common.build_model` 依設定組出網路。設定和 M36 完全一樣時，直接呼叫學長的 `create_model(2, 10, 2, 50)`（從 `LSTM_norm.py` 原樣複製），保證基準就是 M36。下面印出程式，再印出幾個變體實際建出來的層。
- **逐格（per-cell）**：Keras 的 `Dense` 作用在最後一軸，輸入是 (56 格, 19 個數) 時，56 格**共用同一組權重**、各算各的。這就是 B1a（取代 LSTM）和 B4（取代 Flatten＋全連接）的做法。
- **Flatten＋全連接（M36）**：先把 56 格攤平成一排，每一格的輸出都看得到**全部** 56 格，而且每一格有自己的權重，所以模型可以學到「第 12 格常常有人」這種跟位置綁在一起的規則。錄製時人只站在少數固定距離，這可能讓模型換到新房間就不準，B4 就是在檢驗這件事。
''')
code(r'''import inspect
print(inspect.getsource(A.build_model))''')
code(r'''#@title 建出 M36、B1a、B4、B1d 看每一層（在 TensorFlow 2.11 環境裡建，和訓練時相同）
_ = ab('-c', """
import ab_common as A
for v in ['base', 'B1a_tddense', 'B4_cellhead', 'B1d_mlp']:
    c = A.VARIANTS[v]; m = A.build_model(c['arch'], A.n_features(c['feat']))
    print('=' * 20, v, '：', c['note']); m.summary(line_length=90)
""")''')

# ---------------------------------------------------------------- 訓練
md(r'''---
## 4. 第 5、6 步：訓練

每個模型的訓練設定和 11/29 重新訓練 M36 時完全相同（`ab_train.py`，流程照 `rt_train.py`）：
- Adam、學習率 0.001、批次 32、最多 150 輪（epoch：整個訓練集看過一次叫一輪）。
- **早停**：每一輪結束後，在驗證集上算「實際 PFA = 1% 時的 PD」，20 輪沒有進步就停，並且退回最好的那一輪。評分用的永遠是學長原本的標籤，不管變體改了什麼。
- 每個模型固定用 3 個執行緒，打開 TensorFlow 的「確定性模式」：同一台電腦重跑會得到完全相同的模型。**換一台 CPU 不同的電腦**，浮點運算的順序可能不同，訓練會從某一輪開始慢慢分岔，最後的數字會有一點不同（研究室包第 8 步有容許誤差）。

研究室包：第 5 步訓練 M36（`base`）、第 6 步訓練 8 個變體，快速版每個 5 個模型（1 個種子 × 5 折），完整版 25 個。下面是 A100 上每個模型的實際時間，用來估計要跑多久。
''')
code(r'''#@title A100 上每個模型花多久（ablation_package/expected/runs_A100.csv）
runs = pd.read_csv(EXP / 'runs_A100.csv')
t = runs.groupby('variant', sort=False).agg(模型數=('seed', 'size'), 平均分鐘=('train_seconds', lambda s: round(s.mean() / 60, 1)),
                                             最久分鐘=('train_seconds', lambda s: round(s.max() / 60, 1)),
                                             平均跑幾輪=('epochs_run', 'mean'), 平均最好在第幾輪=('best_epoch', 'mean')).round(1)
display(t)
print('A100（AMD EPYC 7352）每個模型 3 執行緒、同時 12 個（M36 基準是同時 3 個，所以比較快）。Colab 免費版只有 2 個 CPU 核心，一次只能跑 1 個，每個約是上表的 1–2 倍（推估）。')''')
md(r'''### 在 Colab 上訓練幾個模型

預設只訓練 **B1a、第 0 折、種子 1**（A100 上約 3 分鐘，Colab 上推估 5–10 分鐘）。想看 M36 本身就加上 `base`（A100 上約 15 分鐘）。

- 勾 `存到Google雲端硬碟`：結果存在你的 Google Drive，Colab 斷線後再執行這一格，**已完成的模型會自動跳過**。
- 訓練完會和 A100 的同一個模型比對：跑了幾輪、最好在第幾輪、驗證集 PD。三個都一樣代表這台電腦和 A100 算得一模一樣；不一樣也是正常的（見上面「換一台電腦」）。
- 想在第 8 步彙整自己訓練的模型，要湊齊「base 和變體 × 5 折 × 同樣的種子」，在 Colab 上不實際，請用研究室包或 A100。
''')
code(r'''#@title 第 5、6 步（示範）：訓練設定
要訓練的變體 = 'B1a_tddense'  #@param {type:"string"}
折 = '0'  #@param {type:"string"}
種子 = '1'  #@param {type:"string"}
存到Google雲端硬碟 = False  #@param {type:"boolean"}
if 存到Google雲端硬碟 and os.path.exists('/content'):
    from google.colab import drive
    drive.mount('/content/drive')
    OUT_AB = Path('/content/drive/MyDrive/m36_ablation'); OUT_AB.mkdir(parents=True, exist_ok=True)
    os.environ['OUT_AB'] = str(OUT_AB)
    print('結果存到：', OUT_AB)
_ = ab('ab_runs.py', 'estimate', '--variants', 要訓練的變體, '--folds', 折, '--seeds', 種子, '--workers', 1)
_ = ab('ab_launch.py', '--variants', 要訓練的變體, '--folds', 折, '--seeds', 種子, '--workers', 1, '--threads', 3, '--tag', 'colab')
_ = ab('ab_runs.py', 'compare', '--variants', 要訓練的變體, '--folds', 折, '--seeds', 種子)''')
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

# ---------------------------------------------------------------- CFAR
md(r'''---
## 5. 第 7 步：CFAR 也在驗證集上挑參數（E1）

**CFAR**（恆定虛警率偵測）是傳統的雷達偵測方法：判斷一格有沒有人時，拿這一格的功率，除以旁邊「參考格」的平均（CA）、兩側平均取大的（GOCA）、或排序後的第 k 個（OS），超過門檻就算有人。「保護格」是緊鄰受測格、不拿來當參考的格子（人的反射會擴散到隔壁格）。

**為什麼要做**：學長拿 M36 和 CFAR 比，CFAR 用的是固定的 18 個參考格、6 個保護格；但 M36 是從 36 組網路設定裡挑出來的。只讓一邊挑設定，比較不公平。這一步讓 CFAR 也挑：
- 參考格 8、12、18、24、32、40、48、54；保護格 0、2、4、6；OS 的排序位置是參考格數 × 0.5、0.625、0.75（另外加入原本的 18／6／14）。
- 每一折、每一種 CFAR：在**驗證集**上算每個設定在實際 PFA = 1% 時的 PD，挑最高的，再把那個設定和門檻**原封不動**套到考試的錄製段和會議室。考試資料完全沒有用來挑。

⚠️ **揭露**：參考格的範圍擴大過兩次。第一次只到 24，多數折挑在 24（邊界）；擴到 40，又多數挑在 40；最後擴到 54（56 格能放的上限）。挑設定只用驗證集，但「範圍要多大」是看了前一輪結果才決定的。

CFAR 沒有隨機性，所以結果應該和 A100 **完全相同**。研究室包是 `7_CFAR調參.bat`。
''')
code(r'''#@title 第 7 步：CFAR 調參（約 2–10 分鐘；不想等可以取消勾選，直接看 A100 的結果）
執行CFAR調參 = True  #@param {type:"boolean"}
if 執行CFAR調參:
    shutil.rmtree(OUT_AB / 'cfar_tune', ignore_errors=True)
    _ = ab('ab_cfar_tune.py', log='cfar_tune_stdout.log')
    mine = pd.read_csv(OUT_AB / 'cfar_tune' / 'table_cfar_tuned.csv')
    ref = pd.read_csv(EXP / 'table_cfar_tuned.csv')
    print('\n和 A100 比對：', '完全相同' if mine.equals(ref) else '不同（見下表）')
    display(mine.merge(ref, on=['kind', 'setting'], suffixes=('_Colab', '_A100')))''')
code(r'''#@title 每一折挑到的設定（A100 的結果；上一格有跑的話換成你的）
f = OUT_AB / 'cfar_tune' / 'table_cfar_tuned_per_fold.csv'
pf = pd.read_csv(f if f.exists() else EXP / 'table_cfar_tuned_per_fold.csv')
print('來源：', f if f.exists() else EXP / 'table_cfar_tuned_per_fold.csv')
display(pf[pf.setting == 'tuned'][['fold', 'kind', 'ref', 'guard', 'rank', 'val_PD_pct', 'test_PD_pct', 'test_PFA_pct', 'sf736_PD_pct']])''')
md(r'''**看到什麼**：CA 和 GOCA 幾乎每一折都挑到很多參考格（40–54）、保護格 0，也就是「用整條距離資料的平均當背景」。固定 18／6 是學長的設定，表現差很多。''')

# ---------------------------------------------------------------- 彙整
md(r'''---
## 6. 第 8 步：彙整成結果表

`ab_compare.py` 做的事：
1. **定門檻**：每個模型在**驗證集**上找實際 PFA = 1% 的門檻（規則 c 用 `rt_eval.py` 相同的抽樣門檻），套到考試的錄製段和會議室。
2. **走廊 PD**：每個種子把 5 折的考試結果加總，得到一個 PD；再對種子取平均 ± 標準差。
3. **配對差**：同一個種子，變體的 PD 減 M36 的 PD（同樣的資料切法、同樣的隨機起點，只差那個零件）。「5 種子中變好」是配對差 > 0 的個數。
4. **95% 信賴區間（CI）**：把 15 段考試錄製「抽出放回」重抽 2,000 次，每次重算配對差，取中間 95% 的範圍。**CI 包含 0，就代表看不出差別**。這個 CI 只反映「換一批錄製段」的變異，不含種子的變異。
5. **會議室 PD**：每折都考全部 8 段，先算每折的 PD 再對 5 折平均（和 `rt_eval.py` 相同），再對種子平均。

⚠️ 門檻是在驗證集定的，所以每個變體在考試資料上的**實際 PFA** 不一樣（約 1.06%–1.78%），PFA 比較高的變體 PD 會比較占便宜，表裡兩個一起看。

下面這格用 A100 訓練的 225 個模型留下的計數表（`expected/counts.csv`：每個模型、每段錄製的偵測數和誤報數），執行**同一支** `ab_compare.py` 重建結果表，並確認和 A100 的表每一格都相同。
''')
code(r'''#@title 用 A100 的計數重建完整結果表（約 1–3 分鐘）
V8 = 'B1a_tddense,B1b_rnn,B1c_gru,B1d_mlp,B4_cellhead,B4b_cellhead174,A1a_globalminmax,A1b_logstd'
_ = ab('ab_compare.py', '--variants', V8, '--seeds', '1-5', '--from-counts', EXP / 'counts.csv', '--out', OUT_AB / 'compare_A100')
mine = pd.read_csv(OUT_AB / 'compare_A100' / 'table_ablation.csv'); ref = pd.read_csv(EXP / 'table_ablation.csv')
key = ['rule', 'variant']
same = mine.sort_values(key).reset_index(drop=True).equals(ref.sort_values(key).reset_index(drop=True))
print('和 A100 的 table_ablation.csv（列的順序不算）：', '每一格都相同' if same else '不同！')''')
code(r'''#@title 結果表（規則 a，PFA 1%）
NAMES = {'base': 'M36（基準）', 'B1a_tddense': 'B1a LSTM→逐格 Dense', 'B1b_rnn': 'B1b LSTM→SimpleRNN', 'B1c_gru': 'B1c LSTM→GRU',
         'B1d_mlp': 'B1d Akhtar 逐格 MLP', 'B4_cellhead': 'B4 逐格輸出', 'B4b_cellhead174': 'B4b 逐格輸出（加寬）',
         'A1a_globalminmax': 'A1a 共用 min-max', 'A1b_logstd': 'A1b log 標準化'}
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
ax.set_ylabel('PD (%)，PFA 1%，規則 a'); ax.legend(fontsize=8, loc='lower right'); ax.set_title('消融實驗第 1 階段（誤差線：5 個種子的標準差）')
plt.tight_layout(); plt.show()''')
code(r'''#@title 規則 c（相鄰合併、±2 格都算對）的結果表
show_table(mine, 'c_merge_tol2')''')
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

# ---------------------------------------------------------------- 結論
md(r'''---
## 7. 第 1 階段的初步結論（寫進論文前還要再確認）

1. **LSTM 本身不是效能的來源。** 換成沒有記憶的逐格 Dense（B1a），走廊 PD 只差 −0.28 個百分點，CI [−2.08, 1.42] 包含 0；換成 SimpleRNN、GRU 也一樣看不出差別。論文「LSTM 能捕捉時序關係所以比較好」的說法，在這份資料上沒有證據支持（而且 M36 的 LSTM 是沿「距離格」讀，不是沿時間，見 M36 解說筆記本第 10 部分）。
2. **Flatten 確實讓模型比較難推廣到新房間。** 換成逐格輸出（B4、B4b），走廊 PD 不變，會議室 PD 從 32.0% 提高到 44–45%，而且會議室的實際 PFA 反而比較低（B4 1.30%、B4b 1.46%，M36 1.71%；從 `counts.csv` 算）。B4b 參數量和 M36 相同，排除了「只是模型變小」的解釋。走廊那邊 B4b 的實際 PFA 比較高（1.78% vs 1.37%）。
3. **最關鍵：CFAR 只要參數也調過，就和 M36 差不多。** CA-CFAR 調參後走廊 56.9%、會議室 39.0%；M36 是 54.3%、32.0%。走廊的差距（2.5 個百分點）比 M36 自己不同種子之間的標準差（2.59）還小，所以只能說兩者差不多，不能說 CA-CFAR 比較好。但論文原本「M36 遠勝 CFAR」的結論，在公平比較下不成立。
4. **每幀縮放**：A1a 稍差（−3.0 pp，CI 包含 0），A1b 沒有差別。目前看不出每幀縮放是關鍵。
5. Akhtar 的逐格 MLP（B1d，4,001 個參數）走廊比較差（−6.2 pp，5 個種子都比較差），會議室反而比 M36 好（37.6% vs 32.0%）。

完整報告：`workspace/ablation/report_ablation_phase1.md`（不在這個 GitHub 專案裡，向負責人索取）。
''')

build(cells, OUT, 'M36_消融實驗第1階段')
