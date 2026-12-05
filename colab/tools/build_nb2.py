"""產生筆記本 2：學長的 Python 程式（19 支）逐支解說與執行。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from nbbuild import SETUP, build          # noqa: E402
from cardmd import card_md, CARDS         # noqa: E402

OUT = Path(__file__).resolve().parents[1] / '學長程式_Python包_逐支解說與執行.ipynb'
cells = []
md = lambda t: cells.append(('md', t))
code = lambda t: cells.append(('code', t))


def show_cell(cid):
    f = CARDS[cid]['file']
    code(f"#@title 看 {f} 的原始碼（全部，含行號）\nS.show('python', {f!r})")


GPU_FIX = "if physical_devices: tf.config.experimental.set_memory_growth(physical_devices[0], True)   # Colab 加的：沒有 GPU 時跳過，不然這行會當掉"

# ---------------------------------------------------------------- 開頭
md('''# 學長的 Python 程式：19 支逐支解說，並在 Colab 上實際執行

這本筆記本把學長留下的 **Python 包（`python/` 資料夾）裡的 19 個程式檔**（17 支 `.py`、2 個 `.c`）一支一支拿出來：
先用白話說明它在做什麼、在整個論文流程裡的位置、直接執行會發生什麼、哪裡容易誤解；再**真的在 Colab 上把它跑一次**，看它印出什麼、寫出什麼檔。

另外兩本：
- 《M36 模型解說與消融實驗》：用圖一步一步解釋最終模型 M36，以及消融實驗怎麼跑。
- 《學長程式：MATLAB 包逐支解說與執行》：MATLAB 那 31 支。

### 這本筆記本的四個規則

1. **學長的原始檔一律不動。** 資料從 Google Drive 下載後解開在 `/content/senior/original/`；程式一律在複本 `/content/senior/work/` 裡跑。學長有好幾支程式一跑就會**覆寫**他自己存下的結果檔（例如 `training_loss.xlsx`），在複本裡跑就不會弄壞原始檔，跑完還可以拿新舊兩份來比。
2. **用學長當年的環境跑。** 學長的程式是 TensorFlow 2.11 寫的（例如 `from keras.wrappers.scikit_learn import KerasClassifier` 這一行，新版已經拿掉了），所以這裡另外建一個 Python 3.10 + TensorFlow 2.11 的環境專門跑學長的程式，版本全部寫死在 `requirements_tf211.txt`。Colab 本身的環境不受影響。
3. **非改不可才改，而且改了哪幾行會先印出來。** 例如有兩支程式在沒有 GPU 的電腦上會在設定 GPU 那一行當掉；有幾支訓練要跑 8 小時。這些地方會在**複本**上改一兩行，執行前印出「原本 → 改後」的差異。沒有印差異的，就是原封不動執行。
4. **跑不動的就讓你看它怎麼跑不動。** 有幾支程式缺檔案或有錯字，這裡照樣執行，讓你親眼看到錯誤訊息，並說明原因。

### 名詞（之後直接使用）

- **註解掉**：程式行最前面加 `#`，那一行就不會執行。學長習慣把跑過的區塊註解掉再寫下一段，所以**很多產生論文數字的程式行現在是關著的**，直接執行原檔不會重新產生那些數字。
- **最終流程／早期原型／放棄分支**：最終流程＝真的產生論文結果的程式；早期原型＝2024 年 4–6 月試做的 FNN、RNN、BiLSTM；放棄分支＝在 Python 裡做正規化的那一組，後來改成在 MATLAB 做，這一組就沒再用。
- **`.h5`**：Keras 存模型的檔（架構＋權重）。**`.tflite`**：給微控制器用的精簡模型檔。**`.mat`**：MATLAB 存資料的檔，Python 用 `scipy.io.loadmat` 讀。
- **X／y**：X 是餵給模型的特徵（每幀 56 格 × 19 個數），y 是標籤（每幀 56 格，有人的那格是 1）。
- **PD／PFA／PTA**：偵測率（有人的格子被抓到的比例）／誤報率（沒人的格子被誤判有人的比例）／整幀全對的比例。

每一節的文字說明整理自本研究室的《學長程式檔案說明書》（逐行對照學長原始碼寫成）。標【已查證】的是對照程式或檔案確認過的；【推論】是根據證據推出來、沒有直接證實的；【無法確認】是找不到證據的。

### 怎麼用

1. 上方選單 **執行階段 → 變更執行階段類型** 選 CPU 就可以（學長的環境是 CPU 版 TensorFlow，用不到 GPU）。
2. 依序執行第 0、1 步（約 5 分鐘：下載 2.8 GB 資料、建立環境）。
3. 之後每一節都可以**單獨執行**，不用照順序。整本全部跑完約 1 小時（快速設定下）。
''')

code(SETUP + "\nimport senior as S")
code('''#@title 第 1 步：下載學長的 Python 包、建立學長當年的環境（約 3–5 分鐘；只要做一次）
S.fetch('python')     # 從 Google Drive 下載 data_python.tar（2.8 GB），核對 SHA-256，解開，再複製一份給程式跑
S.make_env()          # 建立 Python 3.10 + TensorFlow 2.11 的環境''')
code('''#@title （需要時才用）把執行用的複本恢復成原始狀態
S.reset_work('python')''')

md('''## 總覽：19 支程式在流程裡的位置

論文的流程（代號 S0–S10 會在每一節的「位置」那段出現）：

| 步驟 | 做什麼 | 程式 |
|---|---|---|
| S0 | 雷達板韌體：Range FFT、背景相減 | 不在兩包內 |
| S1 | MATLAB 從序列埠收 IQ 資料存檔 | MATLAB `正式實驗/radar_IQ_data.m` |
| S2 | IQ → 功率 → 每幀正規化 → 特徵 X、標籤 y | MATLAB `正式實驗/Feature_Label.m`＋`FindTarget.m` |
| S3 | 訓練 36 種 LSTM 架構 | **P-08 `LSTM_norm.py`** |
| S4 | 組出測試集給 MATLAB 算傳統 CFAR | MATLAB `正式實驗/test_data.m` |
| S5 | 算三種傳統 CFAR 的門檻 | MATLAB `正式實驗/cfar_prob_th.m` |
| S6 | 評估 PD／PFA／PTA、門檻掃描、套用 CFAR 門檻 | **P-10 `LSTM_norm_performance.py`** |
| S7 | `.h5` → `.tflite`、量化成 Int8 | **P-13 `ConvertModel_norm.py`** |
| S8 | 在電腦上驗證 `.tflite`；產生給 MCU 的測試輸入 | **P-15 `LSTM_model_tflite_norm.py`**、**P-17 `test_sample500_norm.c`** |
| S9 | 加入會議室資料重新訓練與評估 | **P-19 `sf736_corridor.py`** |
| S10 | 放到 MCU 上跑、量推論時間 | 不在兩包內 |

19 支程式（依卡片編號；粗體是最終流程）：

| 卡片 | 檔案 | 類別 | 一句話 | 在 Colab 上 |
|---|---|---|---|---|
| P-01 | `ML_CFAR_FNN.py` | 早期原型 | FNN，一格一筆 | 改 1 行（GPU）後可跑 |
| P-02 | `ML_CFAR_FNN(odd).py` | 跑不動 | 要讀的 4 個檔只有 1 個存在 | 照跑，會看到缺檔錯誤 |
| P-03 | `ML_CFAR_RNN.py` | 早期原型 | SimpleRNN／LSTM 試作；訓練行是註解 | 改 1 行（GPU）後可跑 |
| P-04 | `ML_CFAR_LSTM.py` | 早期原型 | 第一版 LSTM 結構；訓練行是註解 | 原樣可跑 |
| P-05 | `predict.py` | 早期原型 | 用 BiLSTM 原型輸出預測值給 MATLAB | 原樣可跑 |
| P-06 | `BiLSTM.py` | 早期原型 | BiLSTM；第一次出現轉 TFLite | 原樣可跑（可選少跑幾個 epoch） |
| P-07 | `LSTM.py` | 放棄分支 | 36 種架構，Python 端正規化 | 原樣要 8 小時；預設只訓練 1 個、2 epoch |
| P-08 | **`LSTM_norm.py`** | 最終流程 S3 | 36 種架構（呼叫行被註解）／目前只訓練 1 個 3 層模型 | 預設 2 epoch，可改回 150 |
| P-09 | `LSTM_performance.py` | 放棄分支 | 評估 P-07 那 36 個模型 | 原樣可跑 |
| P-10 | **`LSTM_norm_performance.py`** | 最終流程 S6 | 表 4.4、套用 CFAR 門檻（計算行是註解） | 原樣可跑；可選解開註解重算表 4.4 |
| P-11 | `Post_training_quantization.py` | 跑不動 | 要讀的 SavedModel 不存在 | 照跑，會看到錯誤 |
| P-12 | `ConvertModel.py` | 早期原型 | P-13 的前一版（第 18 號模型） | 原樣可跑 |
| P-13 | **`ConvertModel_norm.py`** | 最終流程 S7 | M36 → SavedModel → 選擇性 Int8 `.tflite` | 原樣可跑；可選解開註解產生另外兩個 `.tflite` |
| P-14 | `LSTM_model_tflite.py` | 放棄分支 | 驗證第 18 號模型的 `.tflite` | 原樣可跑 |
| P-15 | **`LSTM_model_tflite_norm.py`** | 最終流程 S8 | 驗證 M36 的 `.tflite`（表 5.1） | 原樣可跑；可選換成 Int8 檔 |
| P-16 | `test_sample500.c` | 放棄分支 | sklearn 正規化版的測試輸入 | 資料檔，不能執行 |
| P-17 | **`test_sample500_norm.c`** | 最終流程 S8 | 給 MCU 的一幀測試輸入 | 用學長被註解的程式重新產生並比對 |
| P-18 | `SF736.py` | 放棄分支 | 走廊模型直接測會議室 | 原樣可跑 |
| P-19 | **`sf736_corridor.py`** | 最終流程 S9 | 合併資料集評估 | 原樣可跑（會覆寫一個 xlsx，在複本裡） |
''')

# ---------------------------------------------------------------- 早期原型
md('''# 第一部分：早期原型（P-01～P-06）

2024 年 4–6 月試做的模型：FNN（一次只看一格）→ SimpleRNN → LSTM → BiLSTM。用的是「室內」單人資料和第一版走廊資料（還沒有逐幀正規化）。**論文沒有這些模型的實驗數字**，但看得出 M36 的架構是怎麼一步步演變來的。''')

md(card_md('P-01'))
show_cell('P-01')
md('''**在 Colab 上怎麼跑：** 第 99 行在沒有 GPU 時一定當掉（對空清單取第 0 個），所以複本把它改成「有 GPU 才設定」。其他一字未改：會真的訓練 10 個 epoch（CPU 約 2–4 分鐘），然後覆寫複本裡的 `predict_result.txt`。
學長包裡那份 `predict_result.txt` 是**訓練 1000 個 epoch**的舊版程式產生的（見上面 d 欄），所以新跑出來的數字不會一樣；下一格把兩份畫在一起比較。''')
code(f'''S.run_py('ML_CFAR_FNN.py', patches=[(99, 'physical_devices[0]', {GPU_FIX!r})])''')
code('''#@title 比較：剛剛跑出的 predict_result.txt（10 epoch） vs 學長包裡的（1000 epoch）
new = np.loadtxt(S.WORK / 'python' / 'predict_result.txt'); old = np.loadtxt(S.ORIG / 'python' / 'predict_result.txt')
print('兩份的長度：', len(new), len(old), '（= 2 公尺那份資料 479 幀 × 56 格）')
fig, ax = plt.subplots(1, 2, figsize=(13, 3.5))
f = 100   # 看第 100 幀
ax[0].plot(old[f*56:(f+1)*56], 'o-', label='學長包裡的（1000 epoch）'); ax[0].plot(new[f*56:(f+1)*56], 's-', label='剛剛跑的（10 epoch）')
ax[0].set_xlabel('距離格'); ax[0].set_ylabel('有人的機率'); ax[0].set_title(f'第 {f} 幀每一格的預測'); ax[0].legend()
ax[1].scatter(old, new, s=2); ax[1].set_xlabel('學長的'); ax[1].set_ylabel('剛剛跑的'); ax[1].set_title('全部 26,824 個預測值')
plt.tight_layout(); plt.show()''')

md(card_md('P-02'))
show_cell('P-02')
md('''**在 Colab 上怎麼跑：** 原樣執行。預期第 9 行就因為找不到 `150cm_xcorr_corridor_0205.mat` 而停止（這個檔不在 Python 包；就算從 MATLAB 包補進來，另外 3 個檔也不存在）。''')
code("S.run_py('ML_CFAR_FNN(odd).py')")

md(card_md('P-03'))
show_cell('P-03')
md('''**在 Colab 上怎麼跑：** 和 P-01 一樣，第 9 行在沒有 GPU 時會當掉，複本改成「有 GPU 才設定」。這支的訓練行都被註解了，所以只會讀資料、印模型摘要就結束（不到 1 分鐘）。''')
code(f'''S.run_py('ML_CFAR_RNN.py', patches=[(9, 'physical_devices[0]', {GPU_FIX!r})])''')

md(card_md('P-04'))
show_cell('P-04')
md('**在 Colab 上怎麼跑：** 原樣執行（這支的 GPU 設定寫法沒有 GPU 也不會當）。只讀資料、印模型摘要，不訓練。')
code("S.run_py('ML_CFAR_LSTM.py')")

md(card_md('P-05'))
show_cell('P-05')
md('**在 Colab 上怎麼跑：** 原樣執行。它會覆寫複本裡的 `BiLSTM_no_one_predict_result.txt`；下一格和學長包裡的原檔比，應該幾乎一樣（同一個模型、同一份資料）。')
code("S.run_py('predict.py')")
code('''#@title 比較：剛剛跑出的 BiLSTM_no_one_predict_result.txt vs 學長包裡的
new = np.loadtxt(S.WORK / 'python' / 'BiLSTM_no_one_predict_result.txt'); old = np.loadtxt(S.ORIG / 'python' / 'BiLSTM_no_one_predict_result.txt')
print('形狀：', new.shape, old.shape, '；最大差異：', np.abs(new - old).max())''')

md(card_md('P-06'))
show_cell('P-06')
md('''**在 Colab 上怎麼跑：** 原樣會訓練 10 個 epoch，再轉成 SavedModel 和 `.tflite`。下面可以選少跑幾個 epoch 先看流程（選 10 就是原封不動）。
沒有設定亂數種子，所以每次訓練結果都不一樣。''')
code('''#@title 執行 BiLSTM.py
訓練幾個epoch = 2  #@param {type:"slider", min:1, max:10, step:1}
p = [] if 訓練幾個epoch == 10 else [(261, 'epochs=10', f'model.fit(X_rnn_training_set, y_rnn_training_set, epochs={訓練幾個epoch}, batch_size=64)   # Colab：原本 epochs=10')]
S.run_py('BiLSTM.py', patches=p)''')

# ---------------------------------------------------------------- 訓練
md('''# 第二部分：訓練 36 種 LSTM 架構（P-07、P-08）

論文表 4.4 比較了 36 種架構（LSTM 層數 × 每層單元數 × 全連接層數 × 每層大小），M36 是其中第 36 種。
P-07 是先做的版本（在 Python 裡做正規化，後來放棄）；P-08 是最終版（讀 MATLAB 已經逐幀正規化的特徵）。

**兩支都沒有驗證集、都沒有亂數種子**，訓練集和測試集是「每段錄製的前 80%／後 20%」，同一段錄製同時出現在訓練和測試裡（《M36 模型解說》第 9 節有圖說明這為什麼會讓分數虛高）。''')

md(card_md('P-07'))
show_cell('P-07')
md('''**在 Colab 上怎麼跑：** 原樣執行會依序訓練 36 個模型、每個 150 epoch，學長當時約 8 小時（Colab 的 CPU 更久），而且會覆寫 36 個 `LSTM_model{N}_epoch150.h5`（在複本裡，不影響原檔）。
預設只訓練前 1 個模型、每個 2 epoch，先看流程；兩個滑桿拉到 36、150 就是原封不動。''')
code('''#@title 執行 LSTM.py
訓練前幾個模型 = 1  #@param {type:"slider", min:1, max:36, step:1}
每個模型幾個epoch = 2  #@param {type:"slider", min:1, max:150, step:1}
p = []
if 訓練前幾個模型 < 36:
    p.append((342, 'param_combinations = list(', f'    param_combinations = list(itertools.product(LSTM_layers, LSTM_units, hidden_layers, hidden_sizes))[:{訓練前幾個模型}]   # Colab：只取前 {訓練前幾個模型} 組'))
if 每個模型幾個epoch < 150:
    p.append((347, 'epochs=150', f'        model.fit(X_rnn_training_set, y_rnn_training_set, epochs={每個模型幾個epoch}, batch_size=32, verbose=0)   # Colab：原本 epochs=150'))
S.run_py('LSTM.py', patches=p)''')

md(card_md('P-08'))
show_cell('P-08')
md('''**在 Colab 上怎麼跑：** 檔案「目前啟用」的部分是訓練**單一個 3 層** LSTM 模型 150 epoch，把每個 epoch 的訓練損失存成 `training_loss.xlsx`（論文圖 4.8 的資料）；這個模型本身不存檔。
訓練 36 種架構的那一行（第 353 行）被註解了。下面可以選：

- **目前啟用的部分**：原檔照跑（epoch 可以先調小）。
- **加上 36 組網格**：把第 353 行的註解拿掉（學長產生 36 個 `LSTM_norm_model{N}_epoch150.h5` 時應該就是這樣），可以選只跑前幾組。這樣程式會先跑網格、再跑單一模型。

全部照原樣（36 組 × 150 epoch）在 Colab 的 CPU 上要超過 8 小時，不建議。''')
code('''#@title 執行 LSTM_norm.py
要跑的部分 = "目前啟用的部分（單一 3 層模型）"  #@param ["目前啟用的部分（單一 3 層模型）", "加上 36 組網格（拿掉第 353 行的註解）"]
epoch數 = 2  #@param {type:"slider", min:1, max:150, step:1}
網格只跑前幾組 = 1  #@param {type:"slider", min:1, max:36, step:1}
p = []
if epoch數 < 150:
    p.append((358, 'epochs=150', f'          epochs={epoch數},   # Colab：原本 150'))
if 要跑的部分.startswith('加上'):
    p.append(S.uncomment(353, 353))
    if 網格只跑前幾組 < 36:
        p.append((343, 'param_combinations = list(', f'    param_combinations = list(itertools.product(LSTM_layers, LSTM_units, hidden_layers, hidden_sizes))[:{網格只跑前幾組}]   # Colab：只取前 {網格只跑前幾組} 組'))
    if epoch數 < 150:
        p.append((348, 'epochs=150', f'        model.fit(X_rnn_training_set, y_rnn_training_set, epochs={epoch數}, batch_size=32, verbose=0)   # Colab：原本 epochs=150'))
S.run_py('LSTM_norm.py', patches=p, head=60, tail=40)''')
code('''#@title 比較：剛剛跑出的 training_loss.xlsx vs 學長包裡的（論文圖 4.8 的資料）
new = pd.read_excel(S.WORK / 'python' / 'training_loss.xlsx')['loss'].values
old = pd.read_excel(S.ORIG / 'python' / 'training_loss.xlsx')['loss'].values
plt.figure(figsize=(8, 3.5))
plt.plot(np.arange(1, len(old) + 1), old, label=f'學長包裡的（{len(old)} epoch）')
plt.plot(np.arange(1, len(new) + 1), new, 'o-', label=f'剛剛跑的（{len(new)} epoch）')
plt.xlabel('epoch'); plt.ylabel('訓練損失'); plt.legend(); plt.title('training_loss.xlsx'); plt.show()
print('注意：論文圖 4.8 的縱軸是百分比（×100），檔案裡是小數。')''')

# ---------------------------------------------------------------- 評估
md('''# 第三部分：評估（P-09、P-10）

用測試集（每段錄製的後 20%，共 2,892 幀）算 PD／PFA／PTA。P-09 評估放棄分支的模型；P-10 是最終版，論文表 4.4、圖 4.9–4.14 的數字都出自它（但產生那些數字的程式行現在都是註解）。''')

md(card_md('P-09'))
show_cell('P-09')
md('**在 Colab 上怎麼跑：** 原樣執行。不訓練、不寫檔；載入 36 個模型各預測一次，印出每個模型的 PD／PFA／PTA（印兩遍）。約 3–5 分鐘。')
code("S.run_py('LSTM_performance.py', head=80, tail=80)")

md(card_md('P-10'))
show_cell('P-10')
md('''**在 Colab 上怎麼跑：** 原樣執行只會載入 M36、預測、讀三個 CFAR 門檻檔（約 1 GB）、印兩行形狀就結束，**不印任何指標**。
要看論文的數字從哪裡來，可以選擇拿掉某一段的註解（只改複本）：

- **第 349 行**：`LSTM_model_Pd_Pfa()` → 36 個模型、門檻 0.5 的 PD／PFA／PTA，就是**論文表 4.4 的效能欄**。M36 應該印出 PD 0.9427、PFA 0.00086、PTA 0.8949。
- **第 408–429 行**：把 CA-CFAR 的 999 組門檻套到 M36 的輸出上，寫出 `results(CA).xlsx`（論文圖 4.9–4.13 的「M36 (CFAR)」曲線）。跑完會和學長包裡的 `results(CA).xlsx` 比對。''')
code('''#@title 執行 LSTM_norm_performance.py
拿掉哪一段的註解 = "都不拿掉（原樣）"  #@param ["都不拿掉（原樣）", "第 349 行：重算表 4.4", "第 408–429 行：產生 results(CA).xlsx"]
p = []
if '349' in 拿掉哪一段的註解:
    p = [S.uncomment(349, 349)]
elif '408' in 拿掉哪一段的註解:
    p = [S.uncomment(408, 429)]
S.run_py('LSTM_norm_performance.py', patches=p, head=120, tail=60)''')
code('''#@title 比較：剛剛產生的 results(CA).xlsx vs 學長包裡的（只有選了「第 408–429 行」才有新檔）
new_f, old_f = S.WORK / 'python' / 'results(CA).xlsx', S.ORIG / 'python' / 'results(CA).xlsx'
if new_f.stat().st_mtime == old_f.stat().st_mtime:
    print('複本裡的 results(CA).xlsx 還是原檔（上一格沒有選第 408–429 行）')
else:
    a, b = pd.read_excel(new_f), pd.read_excel(old_f)
    print('欄位：', list(a.columns), '；列數：', len(a), len(b))
    print('每一欄的最大差異：', (a - b).abs().max().to_dict())
    plt.figure(figsize=(6, 4)); plt.plot(b['FPR'], b['TPR'], label='學長包裡的'); plt.plot(a['FPR'], a['TPR'], '--', label='剛剛跑的')
    plt.xscale('log'); plt.xlabel('PFA'); plt.ylabel('PD'); plt.legend(); plt.title('M36 套用 CA-CFAR 門檻'); plt.show()''')

# ---------------------------------------------------------------- 轉換
md('''# 第四部分：轉成 TFLite、量化（P-11～P-15）

**TFLite** 是給手機、微控制器用的精簡模型格式。**量化（Int8）** 是把模型裡的小數（32 位元浮點數）換成 8 位元整數，檔案變小、在微控制器上算得快，代價是精度可能下降。
學長的做法是「選擇性量化」：LSTM 層保持浮點數，只有其他層換成 Int8（論文沒有寫這件事，《M36 模型解說》第 16 節有說明）。

**TensorFlow 版本很重要：** 同一套量化設定在 TF 2.17 轉出的完整 Int8 模型是壞的（PD 只剩 5.77%），在 TF 2.11 才正常。這也是這本筆記本要另外建 TF 2.11 環境的原因之一。''')

md(card_md('P-11'))
show_cell('P-11')
md('**在 Colab 上怎麼跑：** 原樣執行。預期讀完資料後，在第 203 行因為 `LSTM_unit2x5_nn2x40` 這個 SavedModel 資料夾不存在而停止。')
code("S.run_py('Post_training_quantization.py')")

md(card_md('P-12'))
show_cell('P-12')
md('**在 Colab 上怎麼跑：** 原樣執行（約 2–3 分鐘）。會在複本裡覆寫第 18 號模型的 SavedModel、兩個 `.csv`（量化除錯紀錄）、選擇性量化 `.tflite`；畫兩張圖。')
code("S.run_py('ConvertModel.py', head=80, tail=40)")

md(card_md('P-13'))
show_cell('P-13')
md('''**在 Colab 上怎麼跑：** 原樣執行會重新產生 M36 的選擇性量化 `.tflite`（論文表 5.1 Int8 欄用的那個）。
存 Float32 `.tflite` 和完整 Int8 `.tflite` 的兩段被註解了；勾選下面的選項就把那兩段的註解拿掉，一次產生三個檔。跑完和學長包裡的三個 `.tflite` 比大小、比內容。''')
code('''#@title 執行 ConvertModel_norm.py
也產生Float32和完整Int8 = True  #@param {type:"boolean"}
p = [S.uncomment(224, 226), S.uncomment(247, 249)] if 也產生Float32和完整Int8 else []
S.run_py('ConvertModel_norm.py', patches=p, head=80, tail=40)''')
code('''#@title 比較：剛剛產生的 .tflite vs 學長包裡的
rows = []
for name in ['LSTM_norm_model36_epoch150.tflite', 'LSTM_norm_model36_epoch150_selective_quantized_model.tflite', 'LSTM_norm_model36_epoch150_quant.tflite']:
    n, o = S.WORK / 'python' / name, S.ORIG / 'python' / name
    rows.append({'檔案': name, '學長的大小': o.stat().st_size, '剛剛產生的大小': n.stat().st_size,
                 '是不是剛剛重新產生的': n.stat().st_mtime != o.stat().st_mtime, '內容逐位元組相同': S.same_file(n, o)})
pd.DataFrame(rows)''')
md('''看上表時要注意：`.tflite` 裡面除了權重，還記錄了轉換工具的版本等資訊，所以「大小相同但內容不完全相同」是可能的。真正要比的是**模型算出來的結果**：下一節 P-15 用這些檔重算表 5.1。''')

md(card_md('P-14'))
show_cell('P-14')
md('**在 Colab 上怎麼跑：** 原樣執行。不訓練、不寫檔；用第 18 號模型的 `.h5` 和選擇性量化 `.tflite` 逐幀推論 2,892 次，印出 PD／PFA／PTA。')
code("S.run_py('LSTM_model_tflite.py', head=80, tail=40)")

md(card_md('P-15'))
show_cell('P-15')
md('''**在 Colab 上怎麼跑：** 原樣執行會用 **Float32** 的 `.tflite` 算表 5.1 的 Float32 欄，預期印出 `Pd_h5` 0.94272、`Pd_tflite` 0.93799、`True_acc_h5` 0.89488、`True_acc_tflite` 0.88797。
論文表 5.1 的 Int8 欄（PD 93.42%）用的是哪個檔、怎麼跑，程式裡沒有留下來。下面的選項只改第 267 行的檔名（和選完整 Int8 時多改一行），讓你看三個檔各算出什麼：

- **選擇性 Int8**：輸入輸出還是浮點數，原本的推論函式可以直接用。**用這個檔、門檻 `> 0.5` 算出的 PD 93.42%、PFA 0.09%、PTA 88.24%，和論文表 5.1 的 Int8 欄一致**（《M36 模型解說》第 16 節）。
- **完整 Int8**：輸入輸出也是 Int8，要改用檔案裡已經寫好、但被註解掉的 `Inference_tflite_quan`（第 332 行）。

如果要用 P-13 剛剛重新產生的檔，先跑 P-13 再跑這格；沒跑 P-13 就是用學長包裡的檔。''')
code('''#@title 執行 LSTM_model_tflite_norm.py
用哪個檔 = "Float32（原樣）"  #@param ["Float32（原樣）", "選擇性 Int8", "完整 Int8"]
p = []
if 用哪個檔.startswith('選擇性'):
    p = [(267, "tf.lite.Interpreter('LSTM_norm_model36_epoch150.tflite')", "interpreter = tf.lite.Interpreter('LSTM_norm_model36_epoch150_selective_quantized_model.tflite')   # Colab：原本是 Float32 檔")]
elif 用哪個檔.startswith('完整'):
    p = [(267, "tf.lite.Interpreter('LSTM_norm_model36_epoch150.tflite')", "interpreter = tf.lite.Interpreter('LSTM_norm_model36_epoch150_quant.tflite')   # Colab：原本是 Float32 檔"),
         S.uncomment(332, 332),
         (333, 'y_pred_tflite = Inference_tflite(X_rnn_testing_set)', '# y_pred_tflite = Inference_tflite(X_rnn_testing_set)   # Colab：改用上一行的 Int8 推論')]
S.run_py('LSTM_model_tflite_norm.py', patches=p, head=80, tail=40)''')

# ---------------------------------------------------------------- .c
md('''# 第五部分：給微控制器的測試輸入（P-16、P-17）

這兩個 `.c` 檔不是程式，是一個 56 × 19 的陣列（一幀的特徵），燒進微控制器後拿來測試模型。產生它們的 Python 程式碼還留在評估程式裡，只是被註解了。''')
md(card_md('P-16'))
code('''#@title 看 test_sample500.c 的開頭
S.show('python', 'test_sample500.c', 1, 6)''')
md(card_md('P-17'))
code('''#@title 看 test_sample500_norm.c 的開頭
S.show('python', 'test_sample500_norm.c', 1, 6)''')
md('''**在 Colab 上重新產生 `test_sample500_norm.c`：** 產生它的程式碼在 P-10 `LSTM_norm_performance.py` 第 477–488 行（被註解）。下一格把這一段的註解拿掉、執行 P-10，然後和學長包裡的 `.c` 逐位元組比對。（P-10 其他部分照原樣跑，所以約 1–2 分鐘。）''')
code('''S.run_py('LSTM_norm_performance.py', patches=[S.uncomment(477, 488)], head=20, tail=20)
print('\\n和學長包裡的 test_sample500_norm.c 逐位元組相同嗎？', S.same_file(S.WORK / 'python' / 'test_sample500_norm.c', S.ORIG / 'python' / 'test_sample500_norm.c'))''')

# ---------------------------------------------------------------- 會議室
md('''# 第六部分：加入會議室資料（P-18、P-19）

2024 年 8 月在會議室（SF736）又錄了 8 段。P-18 試「走廊訓練的模型不重訓、直接測會議室」（PD 只有約 34%，論文沒有寫）；P-19 是走廊＋會議室合併重新訓練後的評估（論文 p.83）。''')
md(card_md('P-18'))
show_cell('P-18')
md('**在 Colab 上怎麼跑：** 原樣執行。不訓練、不寫檔；用 M36 預測會議室 6,101 幀，印出一行 PD／PFA／PTA。')
code("S.run_py('SF736.py')")

md(card_md('P-19'))
show_cell('P-19')
md('''**在 Colab 上怎麼跑：** 原樣執行（約 3–5 分鐘，記憶體約 3 GB）。訓練段被註解了，所以是載入學長存的 `M36_sf736_corridor.h5` 來評估；會覆寫複本裡的 `results(GOCA)_corridor_sf736.xlsx`，下一格和原檔比。
螢幕會印 999 行，這裡只顯示頭尾。''')
code("S.run_py('sf736_corridor.py', head=60, tail=30)")
code('''#@title 比較：剛剛產生的 results(GOCA)_corridor_sf736.xlsx vs 學長包裡的
a = pd.read_excel(S.WORK / 'python' / 'results(GOCA)_corridor_sf736.xlsx'); b = pd.read_excel(S.ORIG / 'python' / 'results(GOCA)_corridor_sf736.xlsx')
print('列數：', len(a), len(b)); print('每一欄的最大差異：', (a - b).abs().max().to_dict())''')

md('''# 結尾：這本筆記本實際驗證了什麼

跑完之後，你應該親眼看到：

1. 19 支程式裡，**2 支（P-02、P-11）照現況跑不動**，原因是缺檔案；2 個 `.c` 檔是資料不是程式。
2. 產生論文數字的程式行大多是註解：直接執行 P-10 不會印出任何指標；拿掉第 349 行的註解才會印出表 4.4。
3. 「M36」在程式裡有不同的意思：P-08 目前啟用的是 3 層模型（沒有存檔），真正被評估、被部署的 `LSTM_norm_model36_epoch150.h5` 是 2 層、35,976 個參數。
4. 表 5.1 的 Int8 欄可以用「選擇性 Int8」檔重算出來；這個「LSTM 層沒有量化」的做法論文沒有寫。
5. 訓練程式沒有驗證集、沒有亂數種子、訓練和測試來自同一段錄製；改成「整段錄製只放一邊」的公平切法之後效能大幅下降（《M36 模型解說》第 9 節與消融實驗）。
''')

build(cells, OUT, '學長程式 Python 包：逐支解說與執行')
