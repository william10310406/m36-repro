"""筆記本 1：M36 逐段解說 ＋ 消融實驗。執行：python tools/build_nb1.py（在 colab/ 底下）"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from nbbuild import SETUP, build

cells = []
md = lambda t: cells.append(('md', t))
code = lambda t: cells.append(('code', t))

md(r'''
# M36 模型逐段解說（從雷達訊號到微控制器）＋ 消融實驗

這本筆記本把學長碩士論文最後採用的模型 **M36** 從頭到尾拆開來看：雷達送出來的數字長什麼樣子、每一步怎麼處理、模型每一層在做什麼、最後怎麼評分、怎麼縮小放進晶片。每一步都用**真的資料**跑一次、畫出來。

後半（第二篇）是**消融實驗**：一次換掉模型的一個零件，看效能掉多少。每個實驗都是一個開關，大家可以自己挑、自己跑。

**怎麼用**
1. 第一次打開：上方選單「執行階段 → 全部執行」（Runtime → Run all）。第一篇大約 3–5 分鐘跑完，不需要 GPU。
2. 要跑第二篇的消融實驗：先到「執行階段 → 變更執行階段類型」選 **T4 GPU**，再從第二篇開始執行。
3. 不需要在自己電腦裝任何東西；資料和程式會在第 0 步自動下載。

**這本筆記本裡的數字從哪裡來**
- 會在這裡**當場算出來**的數字（例如 M36 的偵測率），每次執行都會重算，不是抄的。
- 沒辦法在這裡算的數字（例如晶片上的推論時間、在學校 A100 上跑了好幾個小時的結果），會寫明出處：論文頁碼（論文頁碼一律指**印在頁面下方的頁碼**）或報告檔名。
- 學長論文和程式**不一致**的地方，用 ⚠️ 標出來，最後第 18 部分有總表。

**名詞先講好**
- **幀（frame）**：雷達掃描一次得到的一組數字，像影片的一格畫面。這台雷達每秒 15 幀。
- **距離格（range bin / cell）**：雷達把前方的距離切成一格一格，每格 0.0833 公尺；每一幀對每一格各給一個數字。
- **偵測率 PD**：真的有人的格子，被模型抓到的比例（越高越好）。**誤報率 PFA**：沒人的格子，被說成有人的比例（越低越好）。
''')
code(SETUP)

# ------------------------------------------------------------------ 第一篇
md(r'''
---
# 第一篇　M36 從頭到尾

整條流程（括號是本筆記本的部分編號）：

```
雷達板（韌體，程式不在學長的檔案裡）
  │  發射/接收 → 距離 FFT → 只留前 56 格 (3) → 減掉背景、負的截成 0 (4)
  ▼
電腦（MATLAB：radar_IQ_data.m 收資料；Feature_Label.m + FindTarget.m 做特徵和標籤）
  │  只用 Rx1 天線 (2) → 功率 I²+Q² (5) → 每幀 min-max (6) → 每格取 19 個數 (7) → 標籤 (8)
  ▼
電腦（Python：LSTM_norm.py 訓練、LSTM_norm_performance.py 評分）
  │  切訓練/測試 (9) → LSTM×2 (10–11) → BN+tanh (12) → Dropout (13) → Flatten+Dense×2 (14) → 56 個機率 (15)
  │  訓練設定與挑模型 (16)
  ▼
ConvertModel_norm.py：轉成 TFLite、Int8 量化 → 放進 Cortex-M4 晶片 (17)
```
''')

md(r'''
## 1. 雷達量到的是什麼

**白話**：這是一台 FMCW 雷達。它發出頻率一直往上掃的電磁波，碰到人或牆反射回來；回波和發出去的波「差了多少頻率」就代表距離多遠。雷達板把這個頻率差做 FFT（把訊號拆成各種頻率的成分），每個頻率對應一個**距離格**。每一格得到一個複數 I + jQ（I、Q 是同一個訊號的兩個分量，可以想成平面上一個箭頭的 x、y 座標），箭頭越長代表那個距離反射越強。

論文表 4.1（p.71）的設定：起始頻率 61.25 GHz、頻寬 1.8 GHz → 距離解析度 c/(2B) = 0.0833 m；每秒 15 幀；FFT 256 點但只用前 56 點。

學長存下來的每個檔是一個 **112 × 幀數** 的整數表：112 = 56 格 × (I, Q)，第 1、3、5… 列是 I，第 2、4、6… 列是 Q（`radar_IQ_data.m` 存檔前的解析方式）。下面打開「一個人站在 1 公尺」那一段錄製看看。
''')
code(r'''
raw = M.load_iq('1m', 'raw')      # 原始（還沒減背景）
bg  = M.load_iq('1m', 'bg')       # 雷達板減完背景後送出來的
print('原始 IQ 的形狀：', raw.shape, '型態：', raw.dtype, '→ 共', raw.shape[1], '幀，約', round(raw.shape[1] / M.FPS), '秒')
print('第 1 幀的前 6 列（格 0 的 I、Q，格 1 的 I、Q，格 2 的 I、Q）：', raw[:6, 0])
f = 500
I, Q = raw[0::2, f].astype(float), raw[1::2, f].astype(float)
r = np.arange(56) * M.CELL_M
fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))
ax[0].plot(r, I, '.-', label='I'); ax[0].plot(r, Q, '.-', label='Q'); ax[0].set_title(f'第 {f} 幀的 I 和 Q（原始）')
ax[0].set_xlabel('距離 (m)'); ax[0].legend()
ax[1].plot(r, np.sqrt(I**2 + Q**2), '.-k'); ax[1].set_title('箭頭長度 √(I²+Q²)'); ax[1].set_xlabel('距離 (m)')
ax[1].axvline(1.0, color='r', ls='--', label='測距儀量的 1 m'); ax[1].legend()
plt.tight_layout(); plt.show()''')
md(r'''
**看到什麼**：原始訊號在離雷達很近的地方（0–0.3 m）非常大，那是發射端直接漏到接收端的訊號，和牆壁、天花板的反射一起蓋過了人（論文 p.60–61 也這麼說）。所以下一步要減掉背景。
''')

md(r'''
## 2. 只用一支接收天線（Rx1）

**白話**：這片雷達有 1 支發射天線、4 支接收天線（論文 p.71）。多支天線可以用來判斷方向，但這篇論文**只用 1 支（Rx1）**，所以模型只知道「多遠」，不知道「在左邊還是右邊」。

- 學長的 `radar_IQ_data.m` 其實同時收了 Rx1 和 Rx2，`Feature_Label.m:2-5` 把 Rx2 那幾行註解掉，只算 Rx1。
- 學長試過兩支天線的互相關（`正式實驗/IQ資料/PlotData.m`、`xcorr.m`，2024-05-31），後來沒有用（`report_file_guide.md` 1.3 節）。
- 本筆記本的資料包只放了 Rx1。
''')

md(r'''
## 3. 只用前 56 個距離格（約 4.6 公尺內）

**白話**：FFT 256 點理論上可以看到 (256/2 − 1) × 0.0833 ≈ 10.58 m，但室內遠處的人訊號太弱，所以只留前 56 格：最遠 55 × 0.0833 ≈ 4.58 m（論文式 4.1、p.71）。這一步在**雷達板上**就做了，送到電腦的每幀只有 56 格。
''')
code(r'''
print('格 0 =', 0, 'm；格 55 =', round(55 * M.CELL_M, 3), 'm；資料每幀的格數：', raw.shape[0] // 2)
print('每一格對應的距離（前 10 格）：', np.round(np.arange(10) * M.CELL_M, 3))''')

md(r'''
## 4. 減掉背景，負的截成 0　⚠️ 論文沒有寫截斷

**白話**：開機時先讓雷達前面沒有人，把那一幀記下來當「背景」（牆、天花板、漏訊號），之後每一幀都減掉背景，剩下的就是「多出來的東西」，也就是人（論文 p.61）。

這一步在**雷達板的韌體**裡做，程式不在學長的檔案中。但學長同時存了「原始」和「減完背景」兩份資料，所以可以反推它到底做了什麼。下面的程式：
1. 每個 I／Q 分量，在「減完背景後 > 0」的幀裡，算「原始 − 減完背景」最常出現的值，當作背景 B。
2. 檢查「減完背景」是不是剛好等於 **max(原始 − B, 0)**，也就是「減完之後，負的一律變成 0」。
''')
code(r'''
def check_clip(name):
    raw = M.load_iq(name, 'raw').astype(int); bg = M.load_iq(name).astype(int)
    D, ok = raw - bg, bg > 0
    B = np.full(112, np.nan)
    for r_ in range(112):
        v = D[r_][ok[r_]]
        if len(v):
            vals, cnt = np.unique(v, return_counts=True); B[r_] = vals[np.argmax(cnt)]
    rows = ~np.isnan(B)
    pred = np.maximum(raw[rows] - B[rows, None], 0)
    return dict(錄製段=name, 幀數=raw.shape[1], 原始為負的比例=f'{(raw < 0).mean():.0%}', 減完是0的比例=f'{(bg == 0).mean():.0%}',
                能反推背景的分量=f'{rows.sum()}/112', 符合max原始減B和0=f'{(pred == bg[rows]).mean():.4%}'), B

rows_, Bs = [], {}
for n in C.CORRIDOR:
    d_, Bs[n] = check_clip(n); rows_.append(d_)
display(pd.DataFrame(rows_))''')
code(r'''
raw = M.load_iq('1m', 'raw').astype(float); bg = M.load_iq('1m').astype(float); B = Bs['1m']
f = 500; r = np.arange(56) * M.CELL_M
fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))
ax[0].plot(r, raw[0::2, f], '.-', label='原始 I'); ax[0].plot(r, raw[0::2, f] - np.nan_to_num(B[0::2]), '.-', label='原始 I − 背景（不截斷）')
ax[0].plot(r, bg[0::2, f], '.-k', label='雷達板送出的（截斷後）'); ax[0].axhline(0, color='gray', lw=.5)
ax[0].set_title('I 分量：負的部分全部變成 0'); ax[0].set_xlabel('距離 (m)'); ax[0].legend(fontsize=8)
P_noclip = (raw[0::2, f] - np.nan_to_num(B[0::2]))**2 + (raw[1::2, f] - np.nan_to_num(B[1::2]))**2
ax[1].plot(r, P_noclip, '.-', label='不截斷的功率'); ax[1].plot(r, bg[0::2, f]**2 + bg[1::2, f]**2, '.-k', label='截斷後的功率（學長用的）')
ax[1].axvline(1.0, color='r', ls='--'); ax[1].set_title('功率：截斷會讓功率變小、形狀改變'); ax[1].set_xlabel('距離 (m)'); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.show()''')
md(r'''
**看到什麼**：每一段錄製，「減完背景」都 **100% 等於 max(原始 − B, 0)**，而且是 I、Q **各自**截斷。這不是一般的背景相減（一般是複數直接相減，不截斷）。

⚠️ **論文和實際做法不一致**：論文 p.60–61 只寫「每一幀減去背景、再取絕對值平方」，沒有提到把負值截成 0（`ERRATA.md` E4、`report_raw_inventory.md` 第 26 行）。截斷會讓功率變小、峰的形狀改變；投稿時要把這一步寫進方法，或說明它是韌體的限制。韌體原始碼不在學長檔案裡，「為什麼要截斷」**無法確認**。
''')

md(r'''
## 5. 功率：I² + Q²

**白話**：箭頭長度的平方就是「功率」，代表這個距離反射回來的能量。學長的寫法是先開根號再平方（`Feature_Label.m:2,7`），結果和 I²+Q² 一樣，只差在電腦的小數誤差；本筆記本照學長的寫法，才能和他存的檔**逐位元**相同。

下面把一整段錄製畫成「距離 × 時間」的圖：橫軸是時間（幀），縱軸是距離，顏色是功率（取 log 才看得清楚）。
''')
code(r'''
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
for a, n in zip(ax, ['1m', '1_5m_2_3m', '0_85m_1_45m_2_32m']):
    P = M.get_power(n)
    im = a.imshow(np.log10(P.T + 1), aspect='auto', origin='lower', extent=[0, len(P), 0, 55 * M.CELL_M], cmap='magma')
    for rr in C.ranges_of(n): a.axhline(rr, color='cyan', ls='--', lw=.8)
    a.set_title(f'錄製段 {n}（虛線＝測距儀距離）'); a.set_xlabel('幀'); a.set_ylabel('距離 (m)')
plt.colorbar(im, ax=ax, label='log10(功率+1)'); plt.show()
P = M.get_power('1m')
print('功率的範圍：最小', P.min(), '、最大', P.max(), '；有', f'{(P == 0).mean():.0%}', '的格子功率剛好是 0（第 4 部分截斷造成的）')''')
md(r'''
**看到什麼**：人站的距離附近有一條亮帶，但亮帶不是一直線（人會晃、呼吸），也不一定剛好在測距儀量的位置。距離越遠的人越暗。
''')

md(r'''
## 6. 每一幀各自做 min-max 縮放

**白話**：神經網路喜歡 0 到 1 之間的數字。學長的做法是**每一幀自己**找最大和最小值，把這一幀縮到 0–1（論文式 3.2，p.64；`FindTarget.m:9-11`）：

  縮放後 = (功率 − 這幀的最小值) ÷ (這幀的最大值 − 這幀的最小值)

這樣每一幀最亮的那格一定是 1。好處是近的人、遠的人看起來一樣亮；壞處是**絕對強度的資訊不見了**：沒有人的幀，最亮的雜訊也會被放大成 1。
''')
code(r'''
fig, ax = plt.subplots(2, 3, figsize=(15, 6))
for j, n in enumerate(['0_5m', '3m', 'no_one']):
    P = M.get_power(n); d = M.frame_minmax(P); f = len(P) // 2
    ax[0, j].plot(np.arange(56) * M.CELL_M, P[f], '.-'); ax[0, j].set_title(f'{n}：第 {f} 幀的功率（最大 {P[f].max():,.0f}）')
    ax[1, j].plot(np.arange(56) * M.CELL_M, d[f], '.-k'); ax[1, j].set_title('每幀 min-max 之後（最大一定是 1）')
    for rr in C.ranges_of(n):
        ax[0, j].axvline(rr, color='r', ls='--'); ax[1, j].axvline(rr, color='r', ls='--')
    ax[1, j].set_xlabel('距離 (m)')
plt.tight_layout(); plt.show()
med = {n: np.median(M.get_power(n).max(1)) for n in ['0_5m', '1m', '1_5m', '2m', '2_5m', '3m', 'no_one']}
print('每段錄製「每幀最大功率」的中位數：', {k: f'{v:,.0f}' for k, v in med.items()})
print(f'3 m 的人 ÷ 0.5 m 的人 ≈ 1/{med["0_5m"] / med["3m"]:.0f}；沒有人的錄製，每幀最大功率的中位數 {med["no_one"]:,.0f}')''')
md(r'''
**看到什麼**：0.5 m 和 3 m 的人，原始功率差好幾百倍；縮放後兩個峰都變成 1。沒有人的幀，縮放後也一定有一格是 1。模型只能靠「形狀」判斷，不能靠「強度」。

這一步可能是 M36 比傳統 CFAR 好的原因，也可能是在丟資訊；論文只說「收斂比較快」。第二篇的消融實驗 **A1** 就是在檢驗它。
''')

md(r'''
## 7. 每一格取 19 個數字當特徵（CFAR 視窗）

**白話**：傳統 CFAR 判斷某一格有沒有人時，會拿它和「周圍的格子」比。學長沿用這個想法（參考文獻 [18] Akhtar 的做法，論文 p.64）：對每一格，取
- 左邊 9 個「參考格」＋ 自己（受測格）＋ 右邊 9 個參考格 ＝ **19 個數字**
- 受測格左右各跳過 3 格（**保護格**，共 6 格），避免人的訊號太寬、把自己算進背景
- 超出 0–55 格範圍的地方補 0

所以一幀變成 **56 格 × 19 個數字** 的表，這就是模型的輸入。參考格 18、保護格 6 寫在 `Feature_Label.m:15-16`；論文沒有說明為什麼選這兩個數字。
''')
code(r'''
P = M.get_power('1_5m_2_3m'); d = M.frame_minmax(P); f = 400
X = M.window_features(d)                 # (幀數, 56, 19)
print('特徵的形狀：', X.shape, '＝ (幀數, 56 格, 19 個數字)')
cell = 20
fig, ax = plt.subplots(1, 2, figsize=(14, 3.8))
ax[0].bar(np.arange(56), d[f], color='lightgray')
lag = list(range(cell - 3 - 9, cell - 3)); lead = list(range(cell + 4, cell + 4 + 9))
ax[0].bar(lag + lead, d[f, lag + lead], color='tab:blue', label='參考格（18）')
ax[0].bar(list(range(cell - 3, cell)) + list(range(cell + 1, cell + 4)), d[f, list(range(cell - 3, cell)) + list(range(cell + 1, cell + 4))], color='tab:orange', label='保護格（6，不用）')
ax[0].bar([cell], d[f, cell], color='red', label=f'受測格（第 {cell} 格）')
ax[0].set_title(f'第 {f} 幀：第 {cell} 格的 19 個特徵怎麼取'); ax[0].set_xlabel('距離格'); ax[0].legend(fontsize=8)
im = ax[1].imshow(X[f].T, aspect='auto', origin='lower', cmap='viridis')
ax[1].set_title('這一幀的整張輸入：每一欄是一格的 19 個數字'); ax[1].set_xlabel('距離格（0–55）'); ax[1].set_ylabel('19 個特徵（第 9 個＝受測格）')
plt.colorbar(im, ax=ax[1]); plt.tight_layout(); plt.show()
print('第 2 格的特徵（左邊超出範圍的地方補 0）：', np.round(X[f, 2], 3))''')
md(r'''
**驗證：和學長存下的檔一模一樣嗎？** 學長用 MATLAB 算好的特徵存成 `X_*_R18G6_norm.mat`。下面把本筆記本從 IQ 算出來的特徵和標籤，跟學長檔案內容的 SHA-256 指紋（事先從學長的檔案算好）逐段比對。指紋一樣＝每一個數字都一樣。
''')
code(r'''
# 學長 X_*_R18G6_norm.mat（X_feature_matrix，float64）與 y_*_R18G6.mat（y_label_matrix）內容的 SHA-256 前 16 碼
SENIOR = {
 'no_one': ('60a796d7382ca020', 'abde067de2090502'), '0_5m': ('8b050dba4d2903ae', '52da44860ee84a27'),
 '1m': ('d0a477079ded9936', '09b45546357cc8d1'), '1_5m': ('e3a02be49a7b1c88', '71af4e6758b9a01b'),
 '2m': ('55c2f948f94c3ca6', '0b2077efbf055b2c'), '2_5m': ('38d5d253a86bb86a', 'f98df3a0a16e6ae9'),
 '3m': ('2ed7b5a691069b8a', '1bdf2ed36f94f113'), '1_3m_1_7m': ('4b525a536fb07a53', '6ff47884fa3b6635'),
 '1_5m_2_3m': ('5c4a9ddd50dd0178', 'db6680e4b3648986'), '1m_1_9m': ('b50a057c432762d4', '854ea247764a32af'),
 '1m_2_13m': ('4295bed659af17e1', '8b5a085e87917273'), '1m_2_95m': ('207b3c4d3b154613', 'bc1e14186d8d6768'),
 '0_85m_1_45m_2_32m': ('66d319f68c993e69', '3626ec8323d621f4'), '1_32m_2_4m_2_8m': ('37bdea6bf19e2ca7', '3bda37f6f6544ba3'),
 '1_3m_1_7m_2_28m': ('a1848acff7154fd2', 'e520ec91eefc295a'),
 'SF736_no_one': ('ec1ba92ffd61a9c5', '802a0b44b0335e55'), 'SF736_1_86m': ('abe26468bb70e892', 'a0aec626caa9cdb0'),
 'SF736_2_76m': ('aca233870608d7d5', 'baf081cbdbe3e3f0'), 'SF736_1_24m_1_9m': ('31947d68374b16c7', '1b43d2be10b32d13'),
 'SF736_0_75m_2_86m': ('d02cd7eada0fa6be', '6b98fe46ee3c4b89'), 'SF736_0_53m_1_17m_2_07m': ('1bf39018e828c017', 'e6a4f4342d215ceb'),
 'SF736_0_7m_1_16m_2_11m': ('31ec23344b805843', 'b12da9bfa554b4fc'), 'SF736_0_7m_1_16m_1_88m_2_63m': ('bdc512a2d846f13f', '5027a792a1d9af35'),
}
ok = 0
for n, (hx, hy) in SENIOR.items():
    P = M.get_power(n); X = M.window_features(M.frame_minmax(P)).reshape(-1, 19); y = M.eval_labels(n)
    same = (M.sha(X.astype(np.float64)) == hx, M.sha(y.astype(np.float64)) == hy)
    ok += all(same)
    if not all(same): print('不同：', n, same)
print(f'{ok}/{len(SENIOR)} 段錄製的特徵和標籤，和學長的檔案逐位元相同（走廊 15 段＋會議室 SF736 8 段）')''')

md(r'''
## 8. 標籤：人在哪一格　⚠️ 程式用 ±3 格，論文寫 ±2 格

**白話**：模型要學「哪一格有人」，所以每一幀要有答案（標籤）：56 個 0 或 1。學長的做法（`FindTarget.m:45-80`）：
1. 錄製時用紅外線測距儀量人的距離 r，換算成格子：t = round(r / 0.0833)。
2. 測距儀和雷達量到的位置不會剛好一樣（人會晃、量的位置不同），所以在 t 的**前後幾格**內（感興趣區域 ROI）找**最高的局部峰值**，那一格標 1。
3. 找不到峰（ROI 內是單調上升或下降），這一幀這個人就沒有標籤。

⚠️ 論文 p.69 寫 ROI 是「前後各兩個距離點」（共 5 格），但 `FindTarget.m:47` 實際用前後各 **3** 格（共 7 格）。有趣的是 `Feature_Label.m:29` 畫圖時畫的是 ±2 的框線，標籤卻是 ±3 找的，這可能是論文寫成 ±2 的原因（推論）。下面直接算：如果照論文改成 ±2，有多少標籤會不一樣。
''')
code(r'''
rows_ = []
for n in C.CORRIDOR:
    d = M.frame_minmax(M.get_power(n)); rng_ = C.ranges_of(n)
    if not rng_: continue
    y3 = M.eval_labels(n); y2 = M.roi_labels(d, rng_, roi=2)
    rows_.append(dict(錄製段=n, 人數=len(rng_), 幀數=len(d), 應有標籤數=len(d) * len(rng_), ROI3的標籤數=int(y3.sum()),
                      ROI2的標籤數=int(y2.sum()), 位置不同的幀=int((y3 != y2).any(1).sum())))
t = pd.DataFrame(rows_); display(t)
print(f'走廊 14 段有人的錄製：±3 共 {t.ROI3的標籤數.sum():,} 個標籤，±2 共 {t.ROI2的標籤數.sum():,} 個；'
      f'{t.位置不同的幀.sum():,} / {t.幀數.sum():,} 幀的標籤會因此不同')''')
code(r'''
n = '1_5m_2_3m'; d = M.frame_minmax(M.get_power(n)); y = M.eval_labels(n); f = 300
r = np.arange(56) * M.CELL_M
plt.figure(figsize=(10, 3.5)); plt.plot(r, d[f], '.-k', label='縮放後的功率')
for rr, c in zip(C.ranges_of(n), ['tab:blue', 'tab:green']):
    t_ = int(np.floor(rr / M.CELL_M + 0.5))
    plt.axvspan((t_ - 3) * M.CELL_M, (t_ + 3) * M.CELL_M, color=c, alpha=.15, label=f'ROI ±3（程式）：{rr} m')
    plt.axvspan((t_ - 2) * M.CELL_M, (t_ + 2) * M.CELL_M, color=c, alpha=.25)
    plt.axvline(rr, color=c, ls='--')
plt.plot(r[y[f] == 1], d[f][y[f] == 1], 'ro', ms=10, label='標籤＝1 的格')
plt.title(f'{n} 第 {f} 幀：深色＝±2（論文寫的）、淺色＝±3（程式用的）'); plt.xlabel('距離 (m)'); plt.legend(fontsize=8); plt.show()''')
md(r'''
**要注意的地方**
- 標籤本身是「在測距儀附近找最亮的峰」，所以模型學的其實是「找最亮的峰」，標籤不是獨立量到的真相。
- 第二篇消融實驗 **C2** 用 ±2 重新訓練，看這個不一致會不會影響結論；**C1** 乾脆不找峰、直接用測距儀那一格。不管結果如何，論文都要改成和程式一致。
''')

md(r'''
## 9. 切訓練集和測試集　⚠️ 同一段錄製同時出現在訓練和測試

**白話**：模型要用「沒看過的資料」考試，分數才有意義。學長的做法（`LSTM_norm.py:87-91`）：**每一段錄製**的前 80% 幀拿來訓練、後 20% 拿來考試。15 段加起來是 11,527 幀訓練、2,892 幀測試（和論文 p.78 相同）。

問題是：同一段錄製裡，人站在同一個位置、背景也一樣，前 80% 和後 20% 的幀長得幾乎一樣。這等於考試題目在練習時看過了（**資料洩漏**）。下面量化它：對每一個測試幀，找訓練集裡和它最像的幀，看差多少。
''')
code(r'''
def split_leaky(names):
    tr, te, s_tr, s_te = [], [], [], []
    for n in names:
        d = M.frame_minmax(M.get_power(n)); k = int(len(d) * 0.8)
        tr.append(d[:k]); te.append(d[k:]); s_tr += [n] * k; s_te += [n] * (len(d) - k)
    return np.concatenate(tr), np.concatenate(te), np.array(s_tr), np.array(s_te)
Dtr, Dte, Str, Ste = split_leaky(C.CORRIDOR)
print('訓練幀', len(Dtr), '、測試幀', len(Dte), '（論文 p.78：11,527 和 2,892）')
# 每個測試幀到訓練幀的最近距離：(a) 允許同一段錄製（學長的切法）(b) 只能找別的錄製（依錄製段切）
d2 = (Dte**2).sum(1)[:, None] + (Dtr**2).sum(1)[None] - 2 * Dte @ Dtr.T
same = Ste[:, None] == Str[None]
nn_any = np.sqrt(np.maximum(d2, 0)).min(1)
nn_other = np.sqrt(np.maximum(np.where(same, np.inf, d2), 0)).min(1)
plt.figure(figsize=(8, 3.5))
plt.hist(nn_any, 60, alpha=.6, label=f'可以找同一段錄製（學長的切法）：中位數 {np.median(nn_any):.2f}')
plt.hist(nn_other, 60, alpha=.6, label=f'只能找別段錄製：中位數 {np.median(nn_other):.2f}')
plt.xlabel('測試幀和「最像的訓練幀」的距離（越小越像）'); plt.ylabel('幀數'); plt.legend(fontsize=8); plt.show()
print(f'{(Ste[:, None] == Str[np.argmin(d2, 1)][:, None]).mean():.0%} 的測試幀，最像的訓練幀來自同一段錄製')''')
md(r'''
**看到什麼**：學長的切法下，幾乎每個測試幀都能在訓練集裡找到同一段錄製、幾乎一模一樣的幀。

這個問題有多嚴重，之前已經實驗過（`report_7_T3_T6.md` §3，A100）：同樣的模型和設定，
- 學長的切法：實際誤報率 1% 時，偵測率 **98.7% ± 0.2%**
- 改成「整段錄製只放一邊」：只剩 **39.3% ± 5.0%**

所以論文裡 94.27% 這種數字，**不能代表模型遇到新場景的表現**。之後所有比較（包括第二篇的消融實驗）都改用**依錄製段的 5 折交叉驗證**：15 段分成 5 組，每次 1 組測試、1 組驗證（用來挑門檻、決定何時停止訓練）、其餘 3 組訓練，輪流 5 次。
''')
code(r'''
for k in range(C.N_FOLDS):
    sp = C.fold_split(k)
    print(f'第 {k} 折　測試：{sp["test"]}　驗證：{sp["val"]}')''')

md(r'''
## 10. LSTM 讀的方向是「距離」，不是「時間」　⚠️ 和論文的說法不同

**白話**：LSTM 是一種「一次讀一個、邊讀邊記」的神經網路，常用在句子、聲音這種有順序的資料。它有一個內部記憶，讀到第 k 個時，會記得前面讀過什麼。

M36 的輸入是 **一幀** 的 (56 格, 19 個數字)。Keras 的 LSTM 會把第一個維度當成「順序」，所以 M36 的 LSTM 是**從第 0 格讀到第 55 格**，沿著距離讀；**每一幀是分開判斷的，幀和幀之間沒有任何連結**。

⚠️ 論文中文摘要說 LSTM「能夠更好地捕捉目標訊號和背景雜訊之間的**時序**關係」，p.63 也說「雷達的資料是一種有順序的一維訊號」。後者是對的（距離有順序），但 M36 裡**沒有時間**。投稿時這句話要改，或者真的把時間放進來（消融實驗 **B2**）。

下面載入學長訓練好的 M36（`LSTM_norm_model36_epoch150.h5`），看它的結構。
''')
code(r'''
m36 = M.load_senior_h5(str(M.DATA / 'models' / 'LSTM_norm_model36_epoch150.h5'))
m36.summary()''')
md(r'''
> 說明：學長的檔是用 TensorFlow 2.11 存的，Colab 的新版 Keras 讀不了裡面的一個舊設定（`time_major`），所以 `load_senior_h5` 先建一個一樣的結構，再把檔案裡的權重原封不動放進去。第 16 部分會用它重算論文的分數，證明這樣讀進來的模型和學長的一樣。
''')

md(r'''
## 11. 兩層 LSTM，每層 10 個單元

**白話**：每一層 LSTM 讀完 56 格後，每一格會輸出 10 個數字（10 個單元），代表「讀到這一格時，記憶裡的 10 種特徵」。第二層再讀第一層的輸出一次。下面把一幀資料丟進去，畫出每一層真的算出來的數字。
''')
code(r'''
import tensorflow as tf
probe = tf.keras.Model(m36.inputs, [l.output for l in m36.layers])
n = '1_5m_2_3m'; P = M.get_power(n); d = M.frame_minmax(P); X = M.window_features(d).astype(np.float32); f = 300
outs = [o[0] if o.ndim > 1 else o for o in probe(X[f:f + 1], training=False)]
names = [l.name for l in m36.layers]
fig, ax = plt.subplots(1, 3, figsize=(15, 3.5))
ax[0].plot(np.arange(56), d[f], '.-k'); ax[0].set_title('輸入：這一幀縮放後的功率（受測格）'); ax[0].set_xlabel('距離格')
for rr in C.ranges_of(n): ax[0].axvline(rr / M.CELL_M, color='r', ls='--')
for a, i, t in [(ax[1], 0, '第 1 層 LSTM 的輸出（10 個單元 × 56 格）'), (ax[2], 4, '第 2 層 LSTM 的輸出')]:
    im = a.imshow(np.array(outs[i]).T, aspect='auto', origin='lower', cmap='coolwarm'); a.set_title(t); a.set_xlabel('距離格（LSTM 由左讀到右）'); a.set_ylabel('單元')
    plt.colorbar(im, ax=a)
plt.tight_layout(); plt.show()
print('各層名稱：', names)''')
md(r'''
**怎麼看**：LSTM 的輸出沿著距離變化，在人所在的格子附近會有明顯的反應；而且因為它是從左讀到右，第 k 格的輸出也受到第 0～k−1 格的影響（不受右邊的影響）。
''')

md(r'''
## 12. 批次正規化（BN）＋ 再接一個 tanh

**白話**：
- **批次正規化（Batch Normalization, BN）**：訓練時把一層的輸出調成平均 0、標準差 1 左右，讓訓練比較穩、收斂比較快（論文 p.68 引用 [28]）。
- **tanh**：把數字壓到 −1 到 1 之間的函數。

M36 在每一層 LSTM 後面都接了 BN，**再接一個 tanh**。LSTM 本身的輸出已經經過 tanh（論文式 3.10），所以這是第二次；論文沒有說為什麼要多這一個。消融實驗 **B3** 會把它拿掉看看。
''')
code(r'''
fig, ax = plt.subplots(1, 3, figsize=(15, 3))
for a, i in zip(ax, [0, 1, 2]):
    v = np.array(outs[i]).ravel(); a.hist(v, 40); a.set_title(f'{names[i]}：範圍 {v.min():.2f} ～ {v.max():.2f}')
plt.tight_layout(); plt.show()''')

md(r'''
## 13. Dropout：程式是 0.2，論文寫「一半」　⚠️

**白話**：Dropout 是訓練時**隨機關掉一部分神經元**，逼模型不要太依賴某幾個，減少「只會背答案」（過擬合）。只在訓練時作用，使用時全部打開。

⚠️ 論文 p.68 寫「Dropout 技術是在訓練時隨機省略**一半**的神經元」，但程式（`LSTM_norm.py:266,271` 等）每一處都是 `Dropout(0.2)`，也就是 20%。論文那句是在介紹 Dropout 的原始論文 [29]，但讀者會以為 M36 用 0.5。投稿時要寫清楚是 0.2。
''')
code(r'''
print('M36 裡每個 Dropout 層的比例：', [l.rate for l in m36.layers if l.__class__.__name__ == 'Dropout'])''')

md(r'''
## 14. Flatten ＋ 兩層全連接（各 50 個神經元）：模型大部分的參數在這裡

**白話**：
- **Flatten**：把 (56 格 × 10 個數字) 攤平成一排 560 個數字。
- **全連接層（Dense）**：每個輸出都看全部的輸入，各乘一個權重再加總。

這代表**每一格的最後判斷，都看得到整條 56 格的資料**，而且每一格有自己專屬的權重。下面數參數（模型要學的數字）在哪裡：
''')
code(r'''
rows_ = [dict(層=l.name, 類型=l.__class__.__name__, 參數=l.count_params()) for l in m36.layers if l.count_params()]
t = pd.DataFrame(rows_); t['佔全部'] = (t.參數 / t.參數.sum()).map('{:.1%}'.format); display(t)
lstm = t[t.類型 == 'LSTM'].參數.sum(); first_dense = t[t.類型 == 'Dense'].參數.iloc[0]
print(f'全部 {t.參數.sum():,} 個參數；兩層 LSTM 只有 {lstm:,} 個（{lstm / t.參數.sum():.1%}）；Flatten 後第一層 Dense 就有 {first_dense:,} 個（{first_dense / t.參數.sum():.1%}）')''')
md(r'''
**這代表什麼**：論文的主角是 LSTM，但 LSTM 只佔不到 6% 的參數，接近 80% 在 Flatten 後面的全連接層。模型的能力有可能主要來自全連接層，而不是 LSTM。另外，錄製時人只站在少數幾個固定距離，全連接層可能學到「人常站在哪幾格」。這兩件事分別是消融實驗 **B1**（把 LSTM 換掉）和 **B4**（把 Flatten 換成每格共用的輸出頭）要回答的。
''')

md(r'''
## 15. 輸出：56 個機率，超過門檻就算有人

**白話**：最後一層是 56 個神經元，各接一個 **sigmoid**（把任何數字壓到 0–1，可以當成機率）。每一格各自判斷「有人的機率」，所以可以同時有好幾個人（**多標籤分類**，論文 p.68）。學長用 **0.5** 當門檻：機率 ≥ 0.5 就說那一格有人。
''')
code(r'''
fig, ax = plt.subplots(1, 3, figsize=(15, 3.5))
for a, (n, f) in zip(ax, [('1m', 1000), ('1_5m_2_3m', 300), ('no_one', 500)]):
    d = M.frame_minmax(M.get_power(n)); X = M.window_features(d).astype(np.float32); y = M.eval_labels(n)
    p = m36.predict(X[f:f + 1], verbose=0)[0]; r = np.arange(56) * M.CELL_M
    a.plot(r, d[f], color='lightgray', label='輸入（縮放後功率）'); a.plot(r, p, '.-b', label='M36 輸出的機率')
    a.axhline(0.5, color='orange', ls='--', label='門檻 0.5'); a.plot(r[y[f] == 1], np.ones(int(y[f].sum())), 'rv', ms=10, label='標籤')
    a.set_title(f'{n} 第 {f} 幀'); a.set_xlabel('距離 (m)'); a.legend(fontsize=7)
plt.tight_layout(); plt.show()''')
md(r'''
注意：第 1 部分到第 15 部分的圖只用了**少數幾幀**，而且這些幀所在的錄製段，有 80% 是 M36 訓練時看過的。這只是讓大家看懂模型在做什麼，**不能拿來說模型好不好**；好不好要看下一部分。
''')

md(r'''
## 16. 訓練設定、怎麼挑出 M36、分數　⚠️ 挑模型用的是測試集

**訓練設定**（論文表 4.3，p.73；`LSTM_norm.py:348` 網格訓練那一行）：Adam 最佳化器、學習率 0.001、損失函數 BCE（二元交叉熵，衡量機率和 0/1 答案差多少）、150 個 epoch（整個訓練集看 150 遍）、每批 32 幀、**沒有**驗證集、**沒有**提早停止。

**怎麼挑出 M36**：學長訓練了 36 種大小不同的模型（LSTM 1–2 層 × 單元 1/5/10 × 全連接 1–2 層 × 神經元 10/30/50，`LSTM_norm.py:338-349`），在**測試集**上比分數，挑最好的 M36（論文 p.78–79、表 4.4）。

⚠️ 三個問題：
1. **用測試集挑模型**：測試集應該只用來最後報分數。用它挑，等於偷看答案，分數會偏高。
2. **表 4.4 的結構欄抄錯**：表 4.4 寫 M36 是 **3 層** LSTM、**36,856** 個參數；但產生這些分數的檔（`LSTM_norm_model36_epoch150.h5`）是 **2 層、35,976** 個參數（上面第 14 部分算的）。表 4.4 的層數和參數欄來自 2024-06-14 另一批舊模型（`report_m36_identity.md` §2；`report_file_guide.md` 3.2.3）。程式的網格只有 1–2 層（`LSTM_norm.py:338`）。
3. 論文 p.88 有兩處把 M36 寫成「M18」（`ERRATA.md` E8）。

下面用學長的切法（每段後 20%）和門檻 0.5，重算論文表 4.4 的 M36 分數。PD、PFA、PTA 用的是學長程式的定義（`LSTM_norm_performance.py:257-311`）：PD 是「每一幀抓到幾成的人」再平均；PFA 是「每一幀沒人的格有幾成被誤報」再平均；PTA 是「56 格全部判斷正確的幀」的比例。
''')
code(r'''
Xte, yte = [], []
for n in C.CORRIDOR:
    d = M.frame_minmax(M.get_power(n)); X = M.window_features(d); y = M.eval_labels(n); k = int(len(d) * 0.8)
    Xte.append(X[k:]); yte.append(y[k:])
Xte = np.concatenate(Xte).astype(np.float32); yte = np.concatenate(yte)
p_te = m36.predict(Xte, verbose=0, batch_size=512)
pd_, pfa_, pta_ = C.metrics_thesis(yte, (p_te >= 0.5).astype(int))
display(pd.DataFrame({'': ['PD (%)', 'PFA (%)', 'PTA (%)'], '論文表 4.4（p.79）': [94.27, 0.09, 89.49],
                      '這裡當場重算': [round(100 * pd_, 2), round(100 * pfa_, 2), round(100 * pta_, 2)]}))
print('測試幀數：', len(Xte))''')
md(r'''
**分數對上了**，代表我們讀進來的模型、資料、評分方式都和學長一樣。但記得第 9 部分：這是有洩漏的分數。

**比較公平的分數**（不是在這裡算的，出處 `retrain_package/a100_run_2026-11-29/results/table_corridor.csv`）：2026-11-29 在 A100 上用依錄製段 5 折、5 個種子重新訓練 M36 架構，門檻在驗證集上決定（讓實際誤報率 1%），測試集的偵測率（逐格）：

| 方法 | 測試集 PD (%) | 測試集實際 PFA (%) |
|---|---|---|
| M36（重新訓練） | 54.34 ± 2.59 | 1.37 |
| OS-CFAR | 34.30 | 1.25 |
| CA-CFAR | 28.62 | 1.05 |
| GOCA-CFAR | 25.78 | 1.06 |

M36 在公平的條件下仍然比三種傳統 CFAR 好，但偵測率是 54% 左右，不是 94%。

下面當場重算表中三種 CFAR 的那三列（CFAR 不用訓練，幾秒就算完），確認這本筆記本的評分程式和 A100 那次相同。CFAR 的參數固定為參考格 18、保護格 6、OS 排序第 14（論文 p.79）。
''')
code(r'''
rows_ = []
for kind in C.CFAR_KINDS:
    res = [M.cfar_fold_result(kind, k) for k in range(C.N_FOLDS)]
    tp = sum(r[0] for r in res); nt = sum(r[1] for r in res); fp = sum(r[2] for r in res); neg = sum(r[3] for r in res)
    rows_.append({'方法': f'{kind}-CFAR', '測試集 PD (%)': round(100 * tp / nt, 2), '實際 PFA (%)': round(100 * fp / neg, 2)})
display(pd.DataFrame(rows_))''')

md(r'''
## 17. 縮小放進晶片：TFLite 與 Int8 量化　⚠️ 實際用的是「選擇性」量化；推論比一幀還慢

**白話**：
- **TFLite**：TensorFlow 給手機和微控制器用的模型格式。
- **Int8 量化**：原本每個參數用 32 位元的小數（float32）存，量化後改用 8 位元整數存，檔案大約變成 1/4，運算也比較快，但會有一點誤差。

學長的 `ConvertModel_norm.py` 做了三個檔，都在資料包裡。下面用 Colab 的 TFLite 直譯器，在第 16 部分同一份測試集上重算論文表 5.1（p.88）：
''')
code(r'''
def run_tflite(path, X):
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        Interpreter = tf.lite.Interpreter
    it = Interpreter(model_path=str(path)); it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    out = []
    for x in X:
        xi = x[None]
        if i['dtype'] == np.int8:
            s, z = i['quantization']; xi = np.clip(np.round(xi / s + z), -128, 127).astype(np.int8)
        it.set_tensor(i['index'], xi); it.invoke(); r = it.get_tensor(o['index'])
        if o['dtype'] == np.int8:
            s, z = o['quantization']; r = (r.astype(np.float32) - z) * s
        out.append(r[0])
    return np.array(out), i['dtype']

rows_ = []
for fn, label, paper in [('LSTM_norm_model36_epoch150.tflite', 'Float32', '93.8 / 0.09 / 88.8 / 149.37 kB'),
                         ('LSTM_norm_model36_epoch150_selective_quantized_model.tflite', '選擇性 Int8（論文的 Int8 欄用這個）', '93.42 / 0.09 / 88.24 / 51.52 kB'),
                         ('LSTM_norm_model36_epoch150_quant.tflite', '完整 Int8（論文沒有報）', '—')]:
    path = M.DATA / 'models' / fn; p, dt = run_tflite(path, Xte)
    v = [round(100 * x, 2) for x in C.metrics_thesis(yte, (p > 0.5).astype(int))]
    rows_.append({'檔案': label, '大小 (bytes)': path.stat().st_size, '輸入型態': np.dtype(dt).name,
                  '這裡算的 PD / PFA / PTA（%，門檻 > 0.5）': ' / '.join(map(str, v)), '論文表 5.1（p.88）': paper,
                  '輸出有幾種不同的值': len(np.unique(p))})
display(pd.DataFrame(rows_))''')
md(r'''
**看到什麼、要注意什麼**
1. **論文的 Int8 欄（93.42 / 0.09 / 88.24、51.52 kB）用的是「選擇性量化」檔**：學長先做一次完整量化、用量化除錯工具找出誤差大的層，再把**兩層 LSTM 排除、保持浮點數**，只量化其他層（`ConvertModel_norm.py`；除錯紀錄 `LSTM_norm_model36_epoch150.csv`；`repro_package/expected_values.csv` S7-06）。⚠️ 論文只寫「Int8 量化」，**沒有說 LSTM 沒有量化**。審稿人會問：模型最主要的部分沒有量化，還能叫 Int8 模型嗎？
2. **門檻用 `>` 還是 `>=` 會改變結果**：量化後輸出只剩約 50 種值，剛好等於 0.5 的格子不少。學長評估 TFLite 的程式用 `>`（`LSTM_model_tflite_norm.py:335-336`），表 4.4 的程式用 `>=`。改成 `>=`，選擇性 Int8 的 PD 會從 93.42% 變成約 93.82%（`ERRATA.md` E7）。
3. Float32 的 PFA 這裡算出 0.08%，論文寫 0.09%（已知不符，`expected_values.csv` S8-02）。
4. **完整 Int8 檔在新版直譯器上其實表現不差**；之前 TF 2.11 直譯器算出約 44% 是舊版直譯器處理 int8 LSTM 的錯誤（`ERRATA.md` E2、`report_int8.md`）。但在**依錄製段重新訓練**的模型上，完整 Int8 的 PD 會掉到約 16%（選擇性約 52%；`retrain_package/a100_run_2026-11-29_selective/results/table_thesis_metrics.csv`）。
5. ⚠️ **推論時間**：論文 p.91 量到晶片上每跑一次 Float32 要 150.8 ms、Int8 要 120.8 ms。但雷達每秒 15 幀，每幀只有 1000 ÷ 15 ≈ **66.7 ms**。也就是說，**晶片跟不上雷達的速度**，大約每兩幀只能處理一幀。論文沒有討論這一點。晶片上的程式不在學長的檔案裡，這個時間**無法在這裡驗證**。
''')
code(r'''
print(f'每幀時間 = 1000 / {M.FPS} = {1000 / M.FPS:.1f} ms；論文 p.91：Float32 150.8 ms、Int8 120.8 ms → Int8 是一幀時間的 {120.8 / (1000 / M.FPS):.1f} 倍')''')

md(r'''
## 18. 總表：論文和程式不一致、或審稿人會挑的地方

| # | 項目 | 論文寫的 | 程式／資料實際的 | 出處 |
|---|---|---|---|---|
| 1 | 背景相減 | 減去背景、取絕對值平方（p.60–61） | I、Q 各自減完後**負的截成 0**（第 4 部分 100% 吻合） | `ERRATA.md` E4 |
| 2 | ROI 寬度 | 前後各 2 格（p.69） | 前後各 **3** 格（`FindTarget.m:47`） | 第 8 部分 |
| 3 | LSTM 的作用 | 捕捉**時序**關係（摘要） | 沿**距離**讀，一次一幀，沒有時間 | 第 10 部分 |
| 4 | Dropout | 隨機省略**一半**（p.68） | **0.2** | 第 13 部分 |
| 5 | M36 結構 | 表 4.4：3 層 LSTM、36,856 參數（p.79） | 2 層、**35,976** 參數 | 第 14、16 部分；`report_m36_identity.md` |
| 6 | 挑模型 | 在測試集比 36 個模型（p.78） | 應該用驗證集 | 第 16 部分 |
| 7 | 資料切分 | 每段前 80% 訓練、後 20% 測試（p.78） | 同一段錄製兩邊都有 → 洩漏；依錄製段切分後 PD 98.7% → 39.3% | 第 9 部分；`report_7_T3_T6.md` §3 |
| 8 | Int8 | 「Int8 量化」（p.88） | **選擇性**量化，兩層 LSTM 沒量化 | 第 17 部分 |
| 9 | 即時性 | 推論 120.8 ms（p.91） | 比一幀 66.7 ms 還慢 | 第 17 部分 |
| 10 | 名稱 | p.88 兩處「M18」 | 應為 M36 | `ERRATA.md` E8 |
| 11 | 每幀 min-max | 只說收斂較快（p.64） | 丟掉絕對強度；沒人的幀也會有一格是 1 | 第 6 部分 |
| 12 | 參考格 18／保護格 6 | 沒有說明原因 | — | 第 7 部分 |
| 13 | 多出來的 tanh | 沒有說明原因 | — | 第 12 部分 |
| 14 | CFAR 的參數 | 固定 18/6，沒有調 | 神經網路調過 36 組，CFAR 沒調 → 比較不對等 | 第二篇 E1 |
''')

# ------------------------------------------------------------------ 第二篇
md(r'''
---
# 第二篇　消融實驗（大家可以自己跑）

**白話**：消融實驗就是「一次只拿掉或換掉一個零件，看效能掉多少」。掉越多，代表那個零件越重要；沒掉，代表論文說它重要的理由站不住，或者可以拿掉來省晶片的資源。完整計畫見 `workspace/ablation/report_ablation_plan.md`。

**共同規則**（所有變體都一樣，這是公平比較的前提）
- 依錄製段的 5 折交叉驗證（第 9 部分印出來的分組）；測試集不拿來選任何東西。
- 訓練：Adam 0.001、batch 32、最多 150 epoch；**早停**：每個 epoch 在驗證集上量「實際誤報率 1% 時的偵測率」，連續 20 個 epoch 沒變好就停，退回最好的那一次（和 `retrain_package/scripts/rt_train.py` 相同）。
- 評分：每一折在**驗證集**上找出「實際誤報率 1%」的門檻，原封不動套到測試集；5 折的測試結果加總（剛好每段錄製各測一次），得到走廊的偵測率。**評分用的標準答案一律是學長原本的標籤**（C1、C2 只改訓練用的標籤）。
- 和基準 E0 做**配對比較**：同一折、同一個種子，變體減基準。

**和 A100 結果的差別**：Colab 用 GPU、新版 TensorFlow，和 A100 上的 TF 2.11 CPU 數值不會逐位元相同，所以**一定要在同一個環境裡同時跑 E0**，變體只和同環境的 E0 比，不要拿去和上面 A100 的 54.34% 直接比。

**時間**：先用 1 個種子、5 折 × 2 個變體（E0 + 一個）試跑，看每個模型要多久，再決定要跑幾個種子。完整的計畫是每個變體 5 種子 × 5 折 = 25 個模型。
''')
code(r'''
display(pd.DataFrame([dict(代號=k, 說明=v['desc']) for k, v in M.VARIANTS.items()]))''')
md(r'''
### 設定這次要跑什麼

在下面這格改完設定後執行。`RESULTS` 是存結果的資料夾：勾 `存到Google雲端硬碟` 會要求登入 Google Drive，好處是 Colab 斷線或關掉後結果還在，再跑一次同一格會**自動跳過已完成的模型**接著跑。
''')
code(r'''
#@title 實驗設定
要跑的變體 = 'E0, B1a'  #@param {type:"string"}
種子 = '1'  #@param {type:"string"}
折 = '0,1,2,3,4'  #@param {type:"string"}
最多epoch = 150  #@param {type:"integer"}
早停耐心 = 20  #@param {type:"integer"}
存到Google雲端硬碟 = False  #@param {type:"boolean"}
快速測試_每段只取幾幀 = 0  #@param {type:"integer"}
# 「快速測試」> 0 時，每段錄製只用前 N 幀，幾分鐘就跑完，只用來確認程式能跑，結果沒有意義。

VARS = [v.strip() for v in 要跑的變體.split(',') if v.strip()]
SEEDS = C.parse_list(種子); FOLDS = C.parse_list(折)
bad = [v for v in VARS if v not in M.VARIANTS]; assert not bad, f'沒有這些變體：{bad}'
if 存到Google雲端硬碟:
    from google.colab import drive
    drive.mount('/content/drive')
    RESULTS = '/content/drive/MyDrive/m36_ablation'
else:
    RESULTS = os.environ.get('M36_RESULTS', '/content/m36_ablation' if os.path.isdir('/content') else 'm36_ablation')
os.makedirs(RESULTS, exist_ok=True)
print('GPU：', tf.config.list_physical_devices('GPU') or '沒有（會很慢，建議改用 T4 GPU）')
print(f'變體 {VARS}、種子 {SEEDS}、折 {FOLDS} → 共 {len(VARS) * len(SEEDS) * len(FOLDS)} 個模型；結果存在 {RESULTS}')''')
code(r'''
#@title 開始訓練（每個模型完成就存檔；中斷後重跑這一格會接著跑）
import time
T0 = time.time()
for v in VARS:
    for s in SEEDS:
        for f_ in FOLDS:
            M.train_one(M.cfg_of(v), f_, s, RESULTS, epochs=最多epoch, patience=早停耐心, max_frames=快速測試_每段只取幾幀)
print(f'全部完成，共 {(time.time() - T0) / 60:.1f} 分鐘')''')
code(r'''
#@title 結果表（只有 5 折都跑完的種子才會算進去）
table = M.summarize(RESULTS)
display(table)
if len(table) and table['測試集 PD (%)'].notna().any():
    t = table.dropna(subset=['測試集 PD (%)'])
    plt.figure(figsize=(max(6, len(t) * 1.2), 3.5))
    plt.bar(t.變體, t['測試集 PD (%)'], yerr=t['PD 標準差'].fillna(0), capsize=4, color=['gray' if v == 'E0' else 'tab:blue' for v in t.變體])
    plt.ylabel('測試集 PD (%)，實際 PFA≈1%'); plt.title('各變體（灰色＝基準 E0）'); plt.show()
table.to_csv(os.path.join(RESULTS, 'summary.csv'), index=False, encoding='utf-8-sig')
print('表格也存成', os.path.join(RESULTS, 'summary.csv'))''')
code(r'''
#@title 每個模型的訓練過程（驗證集 PD 隨 epoch 的變化）
import json, glob
runs = sorted(glob.glob(os.path.join(RESULTS, '*', 'f*_s*', 'manifest.json')))
if runs:
    plt.figure(figsize=(9, 3.5))
    for r_ in runs:
        m_ = json.load(open(r_)); plt.plot(m_['history']['val_pd1'], lw=1, label=f"{m_['cfg']['variant']} f{m_['fold']} s{m_['seed']}")
    plt.xlabel('epoch'); plt.ylabel('驗證集 PD@PFA1%'); plt.legend(fontsize=6, ncol=3); plt.show()
    display(pd.DataFrame([{k: json.load(open(r_))[k] for k in ('fold', 'seed', 'epochs_run', 'best_epoch', 'best_val_pd1', 'params', 'minutes')}
                          | {'variant': json.load(open(r_))['cfg']['variant']} for r_ in runs]))''')

md(r'''
### E1：CFAR 的參數也在驗證集上調（不用訓練，幾分鐘）

**為什麼要做**：神經網路挑過 36 種結構，CFAR 卻固定用參考格 18、保護格 6。審稿人會說這樣對 CFAR 不公平。這裡讓 CFAR 也挑：每一折只看**驗證集**，挑偵測率最高的參數組合，再套到測試集。
''')
code(r'''
#@title E1：CFAR 參數網格（參考格 × 保護格 × OS 排序）
import itertools
REFS, GUARDS = [8, 12, 18, 24], [0, 2, 4, 6]
rows_ = []
for kind in C.CFAR_KINDS:
    tp = nt = fp = neg = 0; picks = []
    for k in range(C.N_FOLDS):
        best = None
        for ref, g in itertools.product(REFS, GUARDS):
            ranks = sorted({int(round(ref * q)) for q in (0.5, 0.625, 0.75)}) if kind == 'OS' else [None]
            for rk in ranks:
                sp = C.fold_split(k)
                Pv = np.concatenate([M.get_power(n) for n in sp['val']]); sv = np.concatenate([[n] * len(M.get_power(n)) for n in sp['val']])
                sc = C.cfar_score(Pv, kind, guard=g, ref=ref, rank=rk or 14)
                tg, _ = M._targets(sv)
                cnt, a_, b_ = C.evaluate_counts(sc, tg, C.cfar_alphas(kind), Pv, '>', rules=('a_per_cell',))
                cv = C.curve_from_counts(cnt['a_per_cell'], a_, b_); vpd = C.pd_at_pfa(cv, 0.01)
                if vpd is not None and (best is None or vpd > best[0]):
                    best = (vpd, ref, g, rk)
        _, ref, g, rk = best; picks.append(f'{ref}/{g}' + (f'/r{rk}' if rk else ''))
        r_ = M.cfar_fold_result(kind, k, ref=ref, guard=g, rank=rk or 14)
        tp += r_[0]; nt += r_[1]; fp += r_[2]; neg += r_[3]
    rows_.append({'方法': f'{kind}-CFAR（驗證集調參）', '測試集 PD (%)': round(100 * tp / nt, 2), '實際 PFA (%)': round(100 * fp / neg, 2),
                  '每折挑到的 參考/保護(/排序)': ', '.join(picks)})
display(pd.DataFrame(rows_))''')

md(r'''
### D1：量化（這裡只能做一部分）

Float32、選擇性 Int8、完整 Int8 的比較，已經在 A100 上對 25 個重新訓練的模型做過（第 17 部分第 4 點的數字）。要在 Colab 重做「選擇性量化」，必須用學長當年的 TensorFlow 2.11 轉檔；新版 TensorFlow 轉出的選擇性量化檔不能用（`report_int8.md`：新版轉出的檔 PD 只剩約 5.8%）。TF 2.11 版的轉檔在另一本筆記本「學長程式逐支解說」的 `ConvertModel_norm.py` 那一節可以實際執行。
**晶片上的推論時間**一定要接板子量，Colab 做不到。
''')

md(r'''
---
## 附錄：這本筆記本用到的檔案

- `m36lab.py`：本筆記本的共用程式（特徵、標籤、模型變體、訓練、評分）。
- `ft_port.py`：學長 `FindTarget.m` 的 Python 改寫（第 7 部分驗證和學長的檔逐位元相同）。
- `rt_common.py`：依錄製段重訓的共用程式，從 `retrain_package/scripts/` 原樣複製。
- `data/iq/`：23 段錄製（走廊 15、會議室 8）雷達板送出的 Rx1 IQ（背景相減後）；`data/raw/`：走廊 16 段原始 IQ；`data/models/`：學長的 M36 `.h5` 和三個 `.tflite`。全部從學長的檔案原樣複製。
''')

if __name__ == '__main__':
    out = Path(__file__).resolve().parents[1] / 'M36_模型解說與消融實驗.ipynb'
    build(cells, out, 'M36_模型解說與消融實驗.ipynb', gpu=False)
