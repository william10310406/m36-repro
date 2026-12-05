"""產生 消融實驗/一鍵跑完.bat 和 消融實驗/分步執行/ 裡的 11 個 .bat（在 Mac/Linux 上執行：python3 tools/make_bat_ablation.py）。

寫法和 make_bat.py 相同：每個 .bat 只有前五行會執行，都是英文字元；中文說明放在 exit /b 之後。
說明內容取自各步驟腳本開頭 #: 的那幾行（視窗裡印的也是同一段）。第 2、3 步和 M36 重現共用 tools/steps/ 的腳本。
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS = ROOT / 'tools' / 'steps'
ASTEPS = ROOT / 'tools' / 'ablation' / 'steps'
OUT = ROOT / '消融實驗'

NAMES = {1: '安裝Ubuntu', 2: '下載資料', 3: '建立Python環境', 4: '檢查資料和程式', 5: '訓練基準模型M36',
         6: '訓練8個變體', 7: 'CFAR調參', 8: '彙整與對答案', 9: '學長切法_M36與CFAR', 10: '學長切法_重訓9個設定',
         11: '學長切法_彙整與對答案'}
STEP1 = ['確認這台電腦有 Ubuntu（在 Windows 裡跑 Linux 的方式，叫 WSL）。後面每一步都在 Ubuntu 裡執行。',
         '沒有的話會自動安裝：跳出「是否允許變更」按「是」；要求重開機就重開，然後再雙擊一次這個檔。',
         'Ubuntu 第一次打開會要你設帳號和密碼，密碼打字時畫面不會動，是正常的。',
         '已經跑過 M36 重現（上一層的 一鍵重現.bat）的電腦，第 1～3 步都做過了，會很快跑完。']
SHARED = {2: '和 M36 重現共用同一份資料（~/repro_check/original），已經下載過就不會再下載。',
          3: '和 M36 重現共用同一個 Python 環境（~/repro_check/venv）。'}


def explain(n):
    if n == 1:
        return STEP1
    f = next((STEPS if n in (2, 3) else ASTEPS).glob(f'step{n}_*.sh'))
    lines = [re.sub(r'^#: ?', '', l) for l in f.read_text(encoding='utf-8').splitlines() if l.startswith('#:')]
    return lines + ([SHARED[n]] if n in SHARED else [])


def bat(launcher, step, title, body):
    head = ['@echo off', 'chcp 65001 >nul',
            f'powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0{launcher}" -Step {step}',
            'pause', 'exit /b', '',
            '------------------------------------------------------------------',
            '以上是程式，以下是說明（Windows 不會執行這一段，只是給人看的）',
            '------------------------------------------------------------------', '', title, '']
    return '\r\n'.join(head + body) + '\r\n'


sub = OUT / '分步執行'
sub.mkdir(parents=True, exist_ok=True)
for old in sub.glob('*.bat'):
    old.unlink()
for n, name in NAMES.items():
    body = explain(n)
    if n in (5, 6, 10):
        body += ['', '雙擊後會先問要跑快速版（輸入 1：1 個種子）還是完整版（輸入 5：5 個種子）；第 5、6、10 步要選同一個。']
    if n < 11:
        body += ['', f'跑完後接著雙擊 {n + 1}_{NAMES[n + 1]}.bat。']
    body += ['', '視窗裡每一步印出的「應該：…」，可以和 消融實驗/消融實驗執行步驟.md 對照。']
    (sub / f'{n}_{name}.bat').write_bytes(
        bat(r'..\..\tools\ablation_launcher.ps1', n, f'M36 消融實驗第 1 階段　第 {n} 步（共 11 步）：{name}', body).encode('utf-8'))

body = ['雙擊後會先問要跑快速版還是完整版，然後從第 1 步依序跑到第 11 步，中間不用操作，視窗不要關、電腦不要睡眠。',
        '第 1～8 步是依錄製段切法（主要結果）；第 9～11 步是學長的切法（每段錄製前 80% 訓練、後 20% 測試）。',
        '  快速版（輸入 1）：1 個種子，依錄製段 45 個模型＋學長切法 9 個。16 執行緒的桌機粗估 3～7 小時。',
        '  完整版（輸入 5）：5 個種子，依錄製段 225 個模型＋學長切法 45 個，和報告的表一樣。粗估 13～30 小時。',
        '  （時間是用 A100 的實測換算的，研究室電腦還沒實測。）',
        '中途關掉的話，再雙擊一次會從沒做完的模型接著跑；想全部重來，在 Ubuntu 執行 rm -rf ~/repro_check/out_ablation。', '',
        '每一步在做什麼：', '']
for n, name in NAMES.items():
    body += [f'第 {n} 步：{name}'] + ['    ' + l for l in explain(n)] + ['']
body += ['想一步一步跑、看清楚每一步的結果，就改用 分步執行 資料夾裡的 1～11 號檔，照號碼順序雙擊。']
(OUT / '一鍵跑完.bat').write_bytes(
    bat(r'..\tools\ablation_launcher.ps1', 'all', 'M36 消融實驗第 1 階段　一鍵跑完：第 1～11 步全部自動跑完', body).encode('utf-8'))
print('ok')
