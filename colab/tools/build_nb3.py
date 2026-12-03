"""產生筆記本 3：學長的 MATLAB 程式（31 支）逐支解說，能跑的在 Colab 用 Octave 實際執行。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from nbbuild import SETUP, build          # noqa: E402
from cardmd import card_md, CARDS         # noqa: E402

OUT = Path(__file__).resolve().parents[1] / '學長程式_MATLAB包_逐支解說與執行.ipynb'
cells = []
md = lambda t: cells.append(('md', t))
code = lambda t: cells.append(('code', t))


def show_cell(cid, a=None, b=None):
    f = CARDS[cid]['file']
    rng = f', {a}, {b}' if a else ''
    what = f'第 {a}–{b} 行' if a else '全部，含行號'
    code(f"#@title 看 {f} 的原始碼（{what}）\nS.show('matlab', {f!r}{rng})")


def how(text):
    md('**在 Colab 上怎麼跑：** ' + text)


ONE = "% Colab：Colab 沒有螢幕看動畫，只畫一幀；原本逐幀播放全部"

# ---------------------------------------------------------------- 開頭
md('''# 學長的 MATLAB 程式：31 支逐支解說，能跑的在 Colab 上實際執行

這本筆記本把學長留下的 **MATLAB 包（`matlab/` 資料夾）裡的 31 個程式檔**（29 支 `.m`、2 個 MATLAB 自動備份 `.asv`）一支一支拿出來說明，並且**能跑的就在 Colab 上真的跑一次**。

另外兩本：《M36 模型解說與消融實驗》、《學長程式：Python 包逐支解說與執行》。

### Colab 沒有 MATLAB，怎麼跑？

MATLAB 要付費授權，Colab 上沒有。這裡用 **Octave**：一套免費、語法和 MATLAB 幾乎一樣的軟體，大部分 `.m` 檔可以直接執行。但有三件事 Octave 做不到，這本筆記本的處理方式如下，**每一處都會印出來給你看**：

| 學長用到的 MATLAB 功能 | Octave 的情況 | 這裡怎麼處理 |
|---|---|---|
| `serialport`：從 USB 序列埠讀雷達板資料 | 沒有，而且 Colab 也接不到雷達 | **錄製的部分無法執行**，只做說明；改用學長錄好的資料檔跑後面的步驟 |
| `phased.CFARDetector`：傳統 CFAR 偵測器（需要另外買的 Phased Array System Toolbox） | 沒有 | 用一個「相容檔」代替（`octave_shims/+phased/CFARDetector.m`，60 行，可以打開看）。**它算出的門檻已經和學長用 MATLAB 算出、存在包裡的門檻檔比對過：CA、GOCA、OS 三種、5 個 PFA、3 個幀，最大相對誤差小於 1e-7**（就是 32 位元浮點數的捨入誤差），下面第 0.5 節會當場再比一次 |
| `findpeaks`（找峰值）、`xline`（畫垂直線） | `findpeaks` 有，但預設規則和 MATLAB 不同；`xline` 沒有 | 照 MATLAB 的規則寫相容檔。`findpeaks` 相容檔算出的標籤已經和學長存下的標籤檔逐位元比對過 |

另外兩個小差異會**自動改寫並印出差異**：MATLAB 可以寫 `"Frame: " + i` 把字串和數字接起來，Octave 要寫成 `["Frame: " num2str(i)]`；`pause` 在 Colab 上不停（沒有視窗可以看動畫）。

### 這本筆記本的規則（和 Python 那本相同）

1. **學長的原始檔一律不動。** 資料解開在 `/content/senior/original/matlab/`，程式一律在複本 `/content/senior/work/matlab/` 裡跑。
2. **非改不可才改，改了哪幾行先印出來。** 最常見的是：學長的程式很多是「逐幀播放動畫」，Colab 看不到動畫，所以改成只畫一幀；有的程式第一行要求工作區裡先有某個變數（學長是先手動 `load` 再按執行），這裡會在執行前先下那個 `load` 指令並印出來。
3. **跑不動的就讓你看它怎麼跑不動**，並說明原因。

### 名詞

- **`.m` 檔有兩種**：「腳本」從上往下執行；「函式」要由別的程式帶參數呼叫（第一行是 `function ...`），直接按執行會因為缺參數而出錯。
- **工作區**：MATLAB 記住目前所有變數的地方。學長的很多腳本不自己讀檔，而是假設你已經先 `load` 好資料。
- **`%%`**：MATLAB 把程式分成「節」，可以一節一節執行（Run Section）。學長常常只執行其中幾節。
- **IQ、功率、range profile、CFAR、PFA**：見《M36 模型解說》第 1–7 節。簡單說：雷達每一幀給 56 格距離，每格一對 (I, Q) 數字；I² + Q² 是那一格的回波強度（功率）；把 56 格的功率畫成一條線就是 range profile；CFAR 是傳統的「這格比鄰居強多少才算有人」的判斷法；PFA 是允許的誤報率。

每一節的文字說明整理自本研究室的《學長程式檔案說明書》（逐行對照學長原始碼寫成）。【已查證】＝對照程式或檔案確認過；【推論】＝根據證據推出、沒有直接證實；【無法確認】＝找不到證據。

### 怎麼用

1. **執行階段**選 CPU 即可。
2. 依序執行第 0、1 步（下載 5.1 GB 資料、安裝 Octave，約 5 分鐘）。
3. 之後每一節都可以單獨執行。整本跑完約 20–30 分鐘。
''')

code(SETUP + "\nimport senior as S")
code('''#@title 第 1 步：下載學長的 MATLAB 包、安裝 Octave（約 5 分鐘；只要做一次）
S.fetch('matlab')     # 從 Google Drive 下載 data_matlab.tar（5.1 GB），核對 SHA-256，解開，再複製一份給程式跑
S.make_octave()       # 安裝 Octave 和 signal、communications 套件''')
code('''#@title （需要時才用）把執行用的複本恢復成原始狀態
S.reset_work('matlab')''')

md('''## 第 0.5 節：先檢查相容檔算得對不對

下面這格用 Octave 的 `phased.CFARDetector` 相容檔，對走廊測試集（`正式實驗/test_X.mat`）重算三種 CFAR 的門檻，和學長**用真正的 MATLAB 算出來、存在包裡**的門檻檔（`CACFAR_th_log.mat` 等三個，每個 57 列 × 2,889,108 欄 = 999 個 PFA × 2,892 幀）逐一比對。
同時用 `findpeaks` 相容檔重做一段錄製（1 m 一個人）的標籤，和學長存的 `y_1m_R18G6.mat` 比。約 1 分鐘。''')
code('''S.octave_eval(r"""
load('test_X.mat'); P = (sqrt(double(test_X(1:2:end,:)).^2 + double(test_X(2:2:end,:)).^2)).^2;
names = {'CA','GOCA','OS'};
for m = 1:3
  T = load([names{m} 'CFAR_th_log.mat']); fn = fieldnames(T); T = T.(fn{1});
  worst = 0;
  for k = [1 10 100 500 999]          % PFA = k × 0.001
    pfa = k * 0.001;
    if m == 3
      det = phased.CFARDetector('Method','OS','Rank',14,'NumTrainingCells',18,'NumGuardCells',0,'ProbabilityFalseAlarm',pfa,'ThresholdOutputPort',true);
    else
      det = phased.CFARDetector('Method',names{m},'NumTrainingCells',18,'NumGuardCells',6,'ProbabilityFalseAlarm',pfa,'ThresholdOutputPort',true);
    end
    for f = [1 500 2892]
      [r, th] = det(P(:,f), 1:56);
      ref = double(T(1:56, (k-1)*2892 + f));
      worst = max(worst, max(abs(th - ref) ./ max(abs(ref), 1e-9)));
    end
  end
  printf('%-4s-CFAR：和學長 MATLAB 算出的門檻相比，最大相對誤差 %.1e\\n', names{m}, worst);
  clear T
end
load('Rx1_bg_IQ_1m.mat'); P = IQ2Power(Rx1_bg_IQ); d = load('y_1m_R18G6.mat'); Y = d.y_label_matrix; nbad = 0;
for f = 1:size(P, 2)
  [X, y] = FindTarget(P(:, f), [1], 18, 6);
  nbad = nbad + any(y(:).' ~= Y(f, :));
end
printf('findpeaks 相容檔：1 m 那段錄製 %d 幀，標籤和學長存的檔不同的幀數 = %d\\n', size(P, 2), nbad);
""", cwd=S.WORK / 'matlab' / '正式實驗')''')

md('''## 總覽：31 支程式

| 資料夾 | 是什麼 |
|---|---|
| `matlab/`（根目錄） | 2024 年 4–5 月的早期程式：序列埠擷取（舊格式）、第一版資料集產生、示意圖小工具 |
| `實驗/`、`Rx1&Rx2_bg/` | 2024 年 5 月 21 日的多人錄製與第一版「找峰值標記」程式；兩個資料夾大部分是同一批東西的副本 |
| `正式實驗/` | **論文實際用的程式都在這裡**：IQ 擷取（S1）、特徵與標籤（S2）、測試集（S4）、傳統 CFAR 門檻（S5）、評估與畫圖（S6） |
| `正式實驗/IQ資料/` | 走廊 16 段錄製的 IQ、平均功率曲線、3 支畫圖小工具 |

| 卡片 | 檔案 | 類別 | 在 Colab 上 |
|---|---|---|---|
| M-01 | `radar_data.m` | 早期原型（擷取） | 錄製部分不能跑；用錄好的資料跑「CFAR 標記＋產生資料集」那一節，並和學長存的 `X_indoor_2m.mat` 比對 |
| M-02 | `FFT.m` | 示意小工具 | 原樣執行 |
| M-03 | `window_function.m` | 示意小工具 | 原樣執行 |
| M-04 | `data_set_generate.m` | 早期原型（函式） | 由 M-01 那一格呼叫 |
| M-05 | `range_profile.m` | 示意圖草稿 | 原樣執行（用 CFAR 相容檔） |
| M-06 | `實驗/radar_data.m` | 早期原型（擷取） | 錄製部分不能跑；播放錄好的資料（畫一幀） |
| M-07 | `實驗/FindTarget.m` | 早期原型（函式） | 由 M-08 呼叫 |
| M-08 | `實驗/label.m` | 早期原型 | 跑（畫一幀） |
| M-09 | `Rx1&Rx2_bg/radar_data.m` | 早期原型（擷取） | 同 M-06 |
| M-10 | `Rx1&Rx2_bg/FindTarget.m` | 空殼函式 | 呼叫一次給你看 |
| M-11 | `Rx1&Rx2_bg/label.m` | 早期原型 | 跑（畫一幀） |
| M-12 | **`正式實驗/radar_IQ_data.m`** | 最終流程 S1 | **不能跑**（要接雷達板）；照跑讓你看錯誤 |
| M-13 | **`正式實驗/IQ2Power.m`** | 最終流程（函式） | 呼叫一次，和 Python 算的功率比對 |
| M-14 | **`正式實驗/Feature_Label.m`** | 最終流程 S2 | 跑一段錄製，和學長存的 X、y 逐位元比對 |
| M-15 | **`正式實驗/FindTarget.m`** | 最終流程 S2（函式） | 由 M-14 呼叫 |
| M-16 | `正式實驗/avg.m` | 論文圖 3.5 | 跑 |
| M-17 | `正式實驗/Plot_label.m` | 輔助函式 | 呼叫一次 |
| M-18 | `正式實驗/threshold.m` | 示意圖 | 原樣執行 |
| M-19 | `正式實驗/CFAR_detection.m` | 輔助函式 | 由 M-20 呼叫 |
| M-20 | `正式實驗/IQ資料/PlotData.m` | 放棄分支 | 跑（畫一幀） |
| M-21 | `正式實驗/IQ資料/xcorr.m` | 放棄分支（函式） | 由 M-20 呼叫 |
| M-22 | `正式實驗/IQ資料/SignalPreprocessing.m` | 論文 3.2 節配圖 | 跑 |
| M-23 | **`正式實驗/test_data.m`** | 最終流程 S4 | 跑，和學長的 `test_X.mat` 比對 |
| M-24 | **`正式實驗/test_data2.m`** | 最終流程 S4（合併資料集） | 跑，和學長的檔比對 |
| M-25 | **`正式實驗/cfar_prob_th.m`** | 最終流程 S5 | 原樣要跑幾小時；預設只算 5 個 PFA，和學長的門檻檔比對 |
| M-26 | `正式實驗/Performance_evaluation.m` | 最終流程（函式） | 用小例子呼叫 |
| M-27 | `正式實驗/Performance.m` | 現存版跑不動 | 照跑讓你看錯誤 |
| M-28 | `正式實驗/Performance.asv` | 自動備份 | 照跑讓你看錯誤 |
| M-29 | `正式實驗/predict.m` | 早期原型、跑不動 | 照跑讓你看錯誤 |
| M-30 | **`正式實驗/Three_frame.m`** | 最終流程 S6（論文圖 4.6） | 跑，停在論文那一幀 |
| M-31 | `正式實驗/Three_frame.asv` | 自動備份 | 和 M-30 比差異 |
''')

# ---------------------------------------------------------------- 根目錄
md('''# 第一部分：根目錄的早期程式（M-01～M-05）

2024 年 4–5 月。那時雷達板送的是「功率」，還不是 IQ；標籤是用傳統 CFAR（OS-CFAR）偵測結果來標的，不是後來的「量測距離附近找峰值」。''')

md(card_md('M-01'))
show_cell('M-01')
how('''第 55–128 行要開 `COM6` 序列埠接雷達板、進入不會自己結束的迴圈，Colab 上不能做。依卡片 h 欄的「不接雷達、只看既有資料」做法：先 `load('ABS_rx1_sqr_indoor_2m.mat')`（學長錄好的室內 2 公尺資料），只執行第 3–52 行（常數與 CFAR 偵測器）和第 172–193 行（用 OS-CFAR 標記、呼叫 `data_set_generate` 產生資料集），並把第 177 行的距離從 3 改成這份資料的 2。
跑完把結果和學長存的 `X_indoor_2m.mat`、`y_indoor_2m.mat`（給 P-01 FNN 用的訓練資料）比對。''')
code('''S.run_m('radar_data.m', pre="load('ABS_rx1_sqr_indoor_2m.mat');",
        patches=[S.keep_only((3, 52), (172, 193)),
                 (177, 'target_range = 3;', 'target_range = 2;   % Colab：這份資料是 2 m（原本寫 3）')],
        post="""a = load('X_indoor_2m.mat'); b = load('y_indoor_2m.mat');
printf('X_feature 形狀 %s；和學長的 X_indoor_2m.mat 一樣嗎？ %d（1 = 完全一樣）\\n', mat2str(size(X_feature)), isequal(X_feature, a.X_feature));
printf('y_label 形狀 %s；和學長的 y_indoor_2m.mat 一樣嗎？ %d\\n', mat2str(size(y_label)), isequal(double(y_label), double(b.y_label)));
printf('X 最大差異 %g；y 不同的筆數 %d\\n', max(abs(X_feature(:) - a.X_feature(:))), sum(double(y_label(:)) ~= double(b.y_label(:))));""")''')

md(card_md('M-02'))
show_cell('M-02')
how('原樣執行。')
code("S.run_m('FFT.m')")

md(card_md('M-03'))
show_cell('M-03')
how('原樣執行（雜訊是亂數，每次的圖略有不同）。')
code("S.run_m('window_function.m')")

md(card_md('M-04'))
show_cell('M-04')
how('這是函式，直接執行會因為沒有 `target_range` 而出錯（下一格讓你看）。實際用法在上面 M-01 那格：由 `radar_data.m` 第 193 行呼叫，結果已經和學長存的 `X_indoor_2m.mat` 比對過。')
code("S.run_m('data_set_generate.m')")

md(card_md('M-05'))
show_cell('M-05')
how('原樣執行。用到 `awgn`、`hann`（Octave 的 communications、signal 套件有）和 `phased.CFARDetector`（相容檔）。注意它會把字級設成 40，這裡每次執行都是新的 Octave，所以不會影響其他格。')
code("S.run_m('range_profile.m')")

# ---------------------------------------------------------------- 實驗/、Rx1&Rx2_bg/
md('''# 第二部分：2024 年 5 月 21 日的多人錄製（M-06～M-11）

`實驗/` 和 `Rx1&Rx2_bg/` 兩個資料夾放的是同一批多人錄製（功率檔逐位元相同）和第一版「找峰值標記」程式。這一版的標記方式（在量測距離附近找最高峰）後來發展成 `正式實驗/FindTarget.m`。''')

md(card_md('M-06'))
show_cell('M-06')
how('''錄製部分（第 55–128 行）不能跑。依卡片 h 欄的「播放既有資料」：先 `load('rx1_bg_1m_2m_2_1m_2_9m.mat')`，只執行第 3–6 行（常數）和第 153–170 行（播放動畫）；動畫只畫第 300 幀。''')
code(f'''S.run_m('實驗/radar_data.m', pre="load('rx1_bg_1m_2m_2_1m_2_9m.mat');",
        patches=[S.keep_only((3, 6), (153, 170)), (158, 'for i=1:frame_num', 'for i = 300   {ONE}')])''')

md(card_md('M-07'))
show_cell('M-07')
how('函式，由下一支 `label.m` 第 35 行每幀呼叫。')

md(card_md('M-08'))
show_cell('M-08')
how('先 `load` 一段多人錄製，再執行；動畫只畫第 300 幀（原本逐幀播放，每幀停 0.2 秒）。')
code(f'''S.run_m('實驗/label.m', pre="load('rx1_bg_1m_2m_2_1m_2_9m.mat');",
        patches=[(21, 'for i = 1:frame_num', 'for i = 300   {ONE}')])''')

md(card_md('M-09'))
show_cell('M-09')
how('同 M-06（這一版第 131 行是 `if 0`，存檔那段被跳過）。')
code(f'''S.run_m('Rx1&Rx2_bg/radar_data.m', pre="load('rx1_bg_2m_3_2m.mat');",
        patches=[S.keep_only((3, 6), (153, 170)), (158, 'for i=1:frame_num', 'for i = 300   {ONE}')])''')

md(card_md('M-10'))
show_cell('M-10')
how('只有函式外殼。呼叫一次 `FindTarget([], 3)`，它什麼都沒算，直接把第二個參數傳回來。')
code("S.octave_eval(\"r = FindTarget([], 3)\", cwd=S.WORK / 'matlab' / 'Rx1&Rx2_bg')")

md(card_md('M-11'))
show_cell('M-11')
how('先 `load` 一段錄製，再執行；只畫第 300 幀。')
code(f'''S.run_m('Rx1&Rx2_bg/label.m', pre="load('rx1_bg_2m_3_2m.mat');",
        patches=[(9, 'for i = 1:frame_num', 'for i = 300   {ONE}')])''')

# ---------------------------------------------------------------- 正式實驗 S1–S2
md('''# 第三部分：正式實驗——擷取 IQ、產生特徵與標籤（M-12～M-15，流程 S1–S2）

這是論文實際用的資料處理。S1 從雷達板收資料（Colab 做不到）；S2 把 IQ 變成 M36 的輸入 X（每幀 56 格 × 19 個數）和標籤 y。''')

md(card_md('M-12'))
show_cell('M-12')
how('''**不能在 Colab 跑**：第 59 行要開 Windows 的 `COM6` 序列埠、接上正在送資料的雷達板。下一格照原樣執行，你會看到它在開序列埠那一行就停了（Octave 沒有 `serialport`；就算有，Colab 也沒有雷達板）。
它收到的資料格式、存成的 `Rx1_bg_IQ_*.mat`（112 列 × 幀數，I、Q 交錯）在《M36 模型解說》第 1–4 節有圖。''')
code("S.run_m('正式實驗/radar_IQ_data.m')")

md(card_md('M-13'))
show_cell('M-13')
how('呼叫一次，把 1 m 那段錄製的 IQ 轉成功率，和 Python（`m36lab.power`，《M36 模型解說》用的）算的結果比。')
code('''S.octave_eval("load('Rx1_bg_IQ_1m.mat'); P = IQ2Power(Rx1_bg_IQ); disp(size(P)); save('-v7', '/tmp/P_octave.mat', 'P');", cwd=S.WORK / 'matlab' / '正式實驗')
import scipy.io as sio
P_oct = sio.loadmat('/tmp/P_octave.mat')['P']
P_py = M.power(M.load_iq('1m'))          # (幀數, 56)
print('Octave：', P_oct.shape, '　Python：', P_py.shape, '　兩者逐位元相同：', np.array_equal(P_oct.T, P_py))''')

md(card_md('M-14'))
show_cell('M-14')
how('''照卡片 h 欄的做法處理走廊 1 m 那段錄製：先 `load('Rx1_bg_IQ_1m.mat')`；把第 23 行的距離改成 `[1]`、第 78–79 行的檔名改成這段的檔名（所以會覆寫複本裡的 `X_1m_R18G6_norm.mat`、`y_1m_R18G6.mat`）。
原程式每一幀都重畫一次圖（給人用眼睛檢查標籤），Colab 上很慢又看不到，所以改成只在最後一幀畫圖（第 50 行加上 `if`、第 74 行加上 `end`）。計算的部分一字未改。
跑完拿新存的檔和學長包裡的原檔比，應該**逐位元相同**。''')
code('''#@title 執行 Feature_Label.m
錄製段 = "1m"  #@param ["0_5m", "1m", "1_5m", "2m", "2_5m", "3m", "1_3m_1_7m", "1_5m_2_3m", "1m_1_9m", "1m_2_13m", "1m_2_95m", "0_85m_1_45m_2_32m", "1_32m_2_4m_2_8m", "1_3m_1_7m_2_28m"]
import re
dist = [float(x.replace('_', '.')) for x in re.findall(r'(\\d+(?:_\\d+)?)m', 錄製段)]
S.run_m('正式實驗/Feature_Label.m', pre=f"load('Rx1_bg_IQ_{錄製段}.mat');",
        patches=[(23, 'TargetRange = [0.75 2.86];', f'TargetRange = {dist};   % Colab：這段錄製的距離'.replace(',', '')),
                 (50, 'clf;', '    if i == frame_num, clf;   % Colab：只畫最後一幀（原本每幀重畫）'),
                 (74, '', '    end   % Colab：對應第 50 行的 if'),
                 (78, 'save(', f"save('-v7', 'X_{錄製段}_R18G6_norm.mat', 'X_feature_matrix')   % Colab：改成這段錄製的檔名"),
                 (79, 'save(', f"save('-v7', 'y_{錄製段}_R18G6.mat', 'y_label_matrix')")])
import scipy.io as sio
for f, v in [(f'X_{錄製段}_R18G6_norm.mat', 'X_feature_matrix'), (f'y_{錄製段}_R18G6.mat', 'y_label_matrix')]:
    a = sio.loadmat(S.WORK / 'matlab' / '正式實驗' / f)[v]; b = sio.loadmat(S.ORIG / 'matlab' / '正式實驗' / f)[v]
    print(f'{f}：形狀 {a.shape}；和學長的原檔數值完全相同：{a.shape == b.shape and np.array_equal(a.astype(float), b.astype(float))}')''')
md('上面兩行都印 `True`，就表示：**學長的 S2 程式在 Octave 上（加上 `findpeaks` 相容檔）跑出的特徵和標籤，和他當年用 MATLAB 存下、拿去訓練 M36 的檔案完全一樣。** 換一段錄製（上面的下拉選單）可以再驗證一次。')

md(card_md('M-15'))
show_cell('M-15')
how('函式，由上面的 `Feature_Label.m` 第 45 行每幀呼叫；上面的比對已經驗證過它。下面單獨呼叫一次，看一幀的輸出長什麼樣子。')
code('''S.octave_eval("""load('Rx1_bg_IQ_1m.mat'); P = IQ2Power(Rx1_bg_IQ);
[X, y, idx, e] = FindTarget(P(:,1), [1], 18, 6);
printf('X 的形狀 %s（56 格 × 19 個數）\\n', mat2str(size(X)));
printf('標為 1 的格子（從 1 數）：%s；找到的峰值位置：%s\\n', mat2str(find(y)), mat2str(idx));""", cwd=S.WORK / 'matlab' / '正式實驗')''')

# ---------------------------------------------------------------- 論文配圖、小工具
md('''# 第四部分：論文第 3 章配圖與小工具（M-16～M-22）''')

md(card_md('M-16'))
show_cell('M-16')
how('依卡片 h 欄：先 `load` 2.5 m 那段 IQ 和 `IQ資料/rx1_bg_3m_mean.mat`，再執行。它會在複本的 `正式實驗/` 寫出 `rx1_bg_2_5m_mean.mat`；跑完和 `IQ資料/` 裡學長存的同名檔比。')
code('''S.run_m('正式實驗/avg.m', pre="load('Rx1_bg_IQ_2_5m.mat'); load('IQ資料/rx1_bg_3m_mean.mat');",
        post="""a = load('rx1_bg_2_5m_mean.mat'); b = load('IQ資料/rx1_bg_2_5m_mean.mat');
printf('剛剛算的 rx1_bg_2_5m_mean 和學長 IQ資料/ 裡的同名檔最大差異：%g\\n', max(abs(a.rx1_bg_2_5m_mean - b.rx1_bg_2_5m_mean)));""")''')

md(card_md('M-17'))
show_cell('M-17')
how('輔助函式（`Performance.m` 用來在圖上畫標籤位置）。下面畫一條假的 range profile，再呼叫它標出第 13、23 格。')
code('''S.octave_eval("""figure; plot((0:55)*0.0833, rand(56,1)); hold on; y = zeros(1,56); y([13 23]) = 1;
Plot_label(y, 0.0833, 56); print(gcf, '/tmp/plot_label.png', '-dpng', '-r70'); disp('畫好了');""", cwd=S.WORK / 'matlab' / '正式實驗')
from IPython.display import Image, display; display(Image('/tmp/plot_label.png', width=500))''')

md(card_md('M-18'))
show_cell('M-18')
how('原樣執行。')
code("S.run_m('正式實驗/threshold.m')")

md(card_md('M-19'))
show_cell('M-19')
how('輔助函式，由下面的 `PlotData.m` 第 57、66 行呼叫。')

md(card_md('M-20'))
show_cell('M-20')
how('依卡片 h 欄：在 `IQ資料/` 先 `load` 1 m 那段兩支天線的 IQ，再執行；動畫只畫第 300 幀。第 11 行的 `xcorr` 叫到的是同資料夾學長自己寫的 `xcorr.m`（M-21），不是內建的互相關函式。')
code(f'''S.run_m('正式實驗/IQ資料/PlotData.m', pre="load('Rx1_bg_IQ_1m.mat'); load('Rx2_bg_IQ_1m.mat');",
        patches=[(51, 'for frame = 1:data_col', 'for frame = 300   {ONE}')])''')

md(card_md('M-21'))
show_cell('M-21')
how('由上面的 `PlotData.m` 呼叫。檔名和 MATLAB／Octave 內建的 `xcorr`（互相關）一樣，在 `IQ資料/` 裡執行時會蓋掉內建的那個。')

md(card_md('M-22'))
show_cell('M-22')
how("依卡片 h 欄：在 `IQ資料/` 先 `load('Rx1_IQ_1m.mat')` 和 `load('rx1_bg_3_5m_mean.mat')`，再執行。不寫檔。")
code('''S.run_m('正式實驗/IQ資料/SignalPreprocessing.m', pre="load('Rx1_IQ_1m.mat'); load('rx1_bg_3_5m_mean.mat');")''')

# ---------------------------------------------------------------- S4、S5
md('''# 第五部分：測試集與傳統 CFAR 門檻（M-23～M-25，流程 S4–S5）

S4 把每段錄製最後 20% 的 IQ 接起來（走廊 2,892 幀），和 Python 訓練程式切出的測試集是同一批幀；S5 對每一幀、999 個 PFA 算三種傳統 CFAR 的門檻，再縮放到 0–0.8，好套到 M36 輸出的機率上（論文圖 4.9–4.13 的「M36 (CFAR)」曲線）。''')

md(card_md('M-23'))
show_cell('M-23')
how('原樣執行（存檔行是註解，不寫檔）。執行後在同一個 Octave 裡把它算出的 `test_X`、`test_label` 和學長存的 `test_X.mat`、`test_label.mat` 比。')
code('''S.run_m('正式實驗/test_data.m',
        post="""a = load('test_X.mat'); b = load('test_label.mat');
printf('test_X 形狀 %s，和學長的 test_X.mat 相同：%d\\n', mat2str(size(test_X)), isequal(test_X, a.test_X));
printf('test_label 形狀 %s，和學長的 test_label.mat 相同：%d\\n', mat2str(size(test_label)), isequal(double(test_label), double(b.test_label)));""")''')

md(card_md('M-24'))
show_cell('M-24')
how('原樣執行；它會在複本裡覆寫 `test_X_corridor_sf736.mat`、`test_label_corridor_sf736.mat`。下一格和原檔比內容。')
code('''S.run_m('正式實驗/test_data2.m')
S.octave_eval("""a = load('test_X_corridor_sf736.mat'); b = load('""" + str(S.ORIG / 'matlab' / '正式實驗' / 'test_X_corridor_sf736.mat') + """');
printf('test_X_corridor_sf736：形狀 %s，和學長的原檔內容相同：%d\\n', mat2str(size(a.test_X)), isequal(a.test_X, b.test_X));""", cwd=S.WORK / 'matlab' / '正式實驗')''')

md(card_md('M-25'))
show_cell('M-25')
how('''原樣執行要對 999 個 PFA × 4,116 幀 × 3 種 CFAR 呼叫 1,233 萬次偵測器，學長當時最多約 4 小時 43 分（卡片 g 欄），之後還有一段要跑很久的畫圖迴圈。
預設只算 5 個 PFA（0.001、0.01、0.1、0.5、0.999；只改第 22 行），並且不跑最後的畫圖迴圈（第 148–160 行）。程式照樣會存出 6 個門檻檔（在複本裡，只有 5 個 PFA），然後和學長的檔逐一比對。
（正規化那一步是除以「這一幀所有 PFA 裡最大的門檻」，最大的門檻一定出現在最小的 PFA＝0.001，所以只要 0.001 在裡面，正規化的結果就和 999 個 PFA 時一樣。）''')
code('''#@title 執行 cfar_prob_th.m
全部999個PFA = False  #@param {type:"boolean"}
p = [S.keep_only((1, 147))]
if not 全部999個PFA:
    p.append((22, 'for cfar_pfa = 0.001:0.001:0.999', 'for cfar_pfa = [0.001 0.01 0.1 0.5 0.999]   % Colab：只算 5 個 PFA（原本 0.001:0.001:0.999，999 個）'))
S.run_m('正式實驗/cfar_prob_th.m', patches=p, head=40, tail=20)''')
code('''#@title 比對：剛剛存的門檻檔 vs 學長包裡的（只比剛剛算的那幾個 PFA）
S.octave_eval(r"""
names = {'CACFAR', 'GOCACFAR', 'OSCFAR'}; nf = 4116;
for m = 1:3
  for suf = {'', '_norm'}
    fn = [names{m} '_th_log_corridor_sf736' suf{1} '.mat'];
    A = load(fn); a = A.(fieldnames(A){1});
    B = load(['""" + str(S.ORIG / 'matlab' / '正式實驗') + r"""/' fn]); b = B.(fieldnames(B){1});
    worst = 0;
    for k = 1:size(a, 2) / nf
      pfa = double(a(57, (k-1)*nf + 1)); kb = round(pfa * 1000);
      d = abs(double(a(1:56, (k-1)*nf + (1:nf))) - double(b(1:56, (kb-1)*nf + (1:nf))));
      r = d ./ max(abs(double(b(1:56, (kb-1)*nf + (1:nf)))), 1e-9);
      worst = max(worst, max(r(:)));
    end
    printf('%-45s 比了 %d 個 PFA，最大相對誤差 %.1e\n', fn, size(a, 2) / nf, worst);
    clear A B a b
  end
end""", cwd=S.WORK / 'matlab' / '正式實驗')''')

# ---------------------------------------------------------------- S6
md('''# 第六部分：評估與論文圖（M-26～M-31，流程 S6）''')

md(card_md('M-26'))
show_cell('M-26')
how('函式，直接執行會缺參數。下面用一個小例子呼叫：56 格裡標籤在第 13、23 格，偵測結果在第 13、40 格。')
code('''S.octave_eval("""y = zeros(1,56); y([13 23]) = 1; det = zeros(1,56); det([13 40]) = 1;
[pd, pfa, ta] = Performance_evaluation(det, y, 56)""", cwd=S.WORK / 'matlab' / '正式實驗')''')

md(card_md('M-27'))
show_cell('M-27')
how('照原樣執行。預期在第 50 行因為 `RNN_predict_result` 沒有定義而停止（卡片 g 欄）。')
code("S.run_m('正式實驗/Performance.m')")

md(card_md('M-28'))
show_cell('M-28')
how('`.asv` 是 MATLAB 的自動備份，要改成 `.m` 才能執行（複本改名成 `colab_Performance_asv.m`）。預期在第 18 行 `disp` 沒有參數而停止。')
code("S.run_m('正式實驗/Performance.asv', out_name='colab_Performance_asv.m')")

md(card_md('M-29'))
show_cell('M-29')
how('照原樣執行。預期第 7 行就因為 `Rx1_bg_IQ` 沒有定義而停止。卡片 g 欄說：就算先載入資料，也會在第 69 行因為 `ca_th` 沒有定義而停止。')
code("S.run_m('正式實驗/predict.m')")

md(card_md('M-30'))
show_cell('M-30')
how('''原樣執行會從第 1816 幀一路畫到第 2892 幀，最後停在第 2892 幀（不是論文那一幀）。依卡片 h 欄，論文圖 4.6 要停在第 1816 幀，所以把第 171 行的迴圈改成只畫第 1816 幀。其他一字未改。
**看圖時注意：(b)(c) 兩個子圖裡的「Prediction result」是第 199–200 行寫死的 0／1（第 13、23 格設成 1），不是 M36 真正算出的輸出。** 論文圖 4.6 (b)(c) 是用這種方式畫的。''')
code('''S.run_m('正式實驗/Three_frame.m', patches=[(171, 'for frame_idx = 1816:length(ABS_rx1_bg_sqr)', 'for frame_idx = 1816   % Colab：停在論文圖 4.6 那一幀（原本一路畫到最後一幀）')], head=30, tail=10)''')

md(card_md('M-31'))
code('''#@title 比較 Three_frame.asv（備份）和 Three_frame.m 的差異
import difflib
a = S.source('matlab', '正式實驗/Three_frame.asv').split('\\n'); b = S.source('matlab', '正式實驗/Three_frame.m').split('\\n')
for d in difflib.unified_diff(a, b, 'Three_frame.asv（較舊）', 'Three_frame.m（較新）', n=0, lineterm=''):
    print(d)''')

md('''# 結尾：這本筆記本實際驗證了什麼

1. **S2（特徵與標籤）**：學長的 `Feature_Label.m`＋`FindTarget.m` 在 Octave 上跑出的 X、y，和他存下、拿去訓練 M36 的檔逐位元相同（M-14）。
2. **S4（測試集）**：`test_data.m` 組出的測試集和學長的 `test_X.mat`、`test_label.mat` 相同（M-23）。
3. **S5（傳統 CFAR 門檻）**：`cfar_prob_th.m` 加上 CFAR 相容檔算出的門檻，和學長用 MATLAB 算的門檻檔相差小於 1e-7（M-25）。注意 OS-CFAR 的保護格是 0，和論文寫的 6 不同。
4. **S1（擷取）**：需要雷達板，Colab 無法執行；包裡也沒有雷達板韌體（S0）和微控制器程式（S10）。
5. **論文圖 4.6**：(b)(c) 的神經網路輸出是寫死的數字，不是模型的實際輸出（M-30）。
6. 31 支裡有 4 支照現況跑不動（`Performance.m`、`Performance.asv`、`predict.m` 有錯字或未定義變數；`radar_IQ_data.m` 等擷取程式要接雷達）。
''')

build(cells, OUT, '學長程式 MATLAB 包：逐支解說與執行')
