"""產生 一鍵重現.bat 和 分步執行/ 裡的 8 個 .bat（在 Mac/Linux 上執行：python3 tools/make_bat.py）。

每個 .bat 只有前五行會執行，都是英文字元；中文說明放在 exit /b 之後，Windows 不會去讀它，
所以不受 cmd 編碼問題影響。說明內容取自 tools/steps/ 各腳本開頭 #: 的那幾行（視窗裡印的也是同一段）。
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS = ROOT / 'tools' / 'steps'

NAMES = {1: '安裝Ubuntu', 2: '下載資料', 3: '建立Python環境', 4: '準備資料', 5: '評估偵測效果',
         6: '量化成TFLite', 7: '重新訓練模型', 8: '總比對'}
STEP1 = ['確認這台電腦有 Ubuntu（在 Windows 裡跑 Linux 的方式，叫 WSL）。後面每一步都在 Ubuntu 裡執行。',
         '沒有的話會自動安裝：跳出「是否允許變更」按「是」；要求重開機就重開，然後再雙擊一次這個檔。',
         'Ubuntu 第一次打開會要你設帳號和密碼，密碼打字時畫面不會動，是正常的。']


def explain(n):
    if n == 1:
        return STEP1
    f = next(STEPS.glob(f'step{n}_*.sh'))
    return [re.sub(r'^#: ?', '', l) for l in f.read_text(encoding='utf-8').splitlines() if l.startswith('#:')]


def bat(launcher, step, title, body):
    head = ['@echo off', 'chcp 65001 >nul',
            f'powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0{launcher}" -Step {step}',
            'pause', 'exit /b', '',
            '------------------------------------------------------------------',
            '以上是程式，以下是說明（Windows 不會執行這一段，只是給人看的）',
            '------------------------------------------------------------------', '', title, '']
    return '\r\n'.join(head + body) + '\r\n'


out = ROOT / '分步執行'
out.mkdir(exist_ok=True)
for old in out.glob('*.bat'):
    old.unlink()
for n, name in NAMES.items():
    body = explain(n)
    if n < 8:
        body += ['', f'跑完後接著雙擊 {n + 1}_{NAMES[n + 1]}.bat。']
    body += ['', '視窗裡每一步印出的「應該：…」，可以和 對照/說明.md、對照/執行紀錄_範例.log 對照。']
    (out / f'{n}_{name}.bat').write_bytes(bat(r'..\tools\windows_launcher.ps1', n, f'第 {n} 步（共 8 步）：{name}', body).encode('utf-8'))

body = ['雙擊後會從第 1 步依序跑到第 8 步，中間不用操作，視窗不要關。每一步在做什麼：', '']
for n, name in NAMES.items():
    body += [f'第 {n} 步：{name}'] + ['    ' + l for l in explain(n)] + ['']
body += ['想一步一步跑、看清楚每一步的結果，就改用 分步執行 資料夾裡的 1～8 號檔，照號碼順序雙擊。',
         '每次雙擊這個檔都會把結果清掉從頭跑；已下載的資料和裝好的 Python 環境會保留。']
(ROOT / '一鍵重現.bat').write_bytes(bat(r'tools\windows_launcher.ps1', 'all', '一鍵重現：第 1～8 步全部自動跑完', body).encode('utf-8'))
print('ok')
