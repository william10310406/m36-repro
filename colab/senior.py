"""執行「學長原始程式」用的小工具（筆記本 2：Python 包、筆記本 3：MATLAB 包）。

設計原則（筆記本裡也會再說一次）：
1. 原始檔一律不動：資料下載解開到 ORIG，執行一律在複本 WORK 裡做。
2. 學長的 Python 程式用「學長當年的環境」跑：Python 3.10 + TensorFlow 2.11（另建一個虛擬環境，不影響 Colab 本身）。
3. 真的要改程式才能跑時（例如沒有 GPU 會當掉的那一行），改的是複本，改了哪幾行會先印出來給你看。
4. 每次執行後列出「這支程式新寫出或改動了哪些檔案」。
"""
import difflib
import hashlib
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

try:  # 比較 .xlsx 結果要用；Colab 內建，其他環境沒有就自動裝
    import openpyxl  # noqa: F401
except ImportError:
    if subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'openpyxl']).returncode:
        subprocess.run(['uv', 'pip', 'install', '-q', '--python', sys.executable, 'openpyxl'])

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('SENIOR_DIR', '/content/senior'))
ORIG = ROOT / 'original'            # 解開的原始資料（不要在這裡跑）
WORK = ROOT / 'work'                # 執行用的複本
VENV = Path(os.environ.get('SENIOR_VENV', '/content/venv_tf211'))
PY = VENV / 'bin' / 'python'

DRIVE = {  # Google Drive 檔案 ID 與 SHA-256（和 m36-repro 的 tools/data_sources.txt 相同）
    'python': ('1AseHoQaNU1K4qWGx6aPlwy7JyeW21jy2', 'data_python.tar',
               '5dd1e8cdb4008609956504de832a58f2c283cd426d1724b379a433f75f1ae7be', 2.84),
    'matlab': ('1BXuR5X8Zy45_L7EfrjrHxxd1M4Ymh2e4', 'data_matlab.tar',
               'b75e6402431fbe42a9b7a41db17e83bc8ed72fb07aab0317431263ca7667e265', 5.07),
}


def _sh(cmd, **kw):
    return subprocess.run(cmd, shell=isinstance(cmd, str), check=True, **kw)


def sha256(path, bs=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(bs), b''):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- 資料
def fetch(pack):
    """下載並解開學長的資料包（pack = 'python' 或 'matlab'），再複製一份到 WORK 給程式跑。"""
    fid, name, digest, gb = DRIVE[pack]
    ok = ROOT / f'.ok_{pack}'
    if not ok.exists():
        ROOT.mkdir(parents=True, exist_ok=True)
        tar = Path(os.environ.get('SENIOR_TAR_DIR', ROOT)) / name
        if not tar.exists():
            try:
                import gdown  # noqa: F401
            except ImportError:
                _sh([sys.executable, '-m', 'pip', 'install', '-q', 'gdown'])
            print(f'從 Google Drive 下載 {name}（{gb} GB，Colab 上約 1–2 分鐘）…', flush=True)
            _sh([sys.executable, '-m', 'gdown', fid, '-O', str(tar)])
        print('核對 SHA-256（確認檔案沒有下載壞）…', end=' ', flush=True)
        got = sha256(tar)
        if got != digest:
            raise RuntimeError(f'SHA-256 不符：{got}，請刪掉 {tar} 再跑一次這一格')
        print('正確')
        print('解開中…', flush=True)
        _sh(['tar', '-xf', str(tar), '-C', str(ROOT)])
        if tar.parent == ROOT:
            tar.unlink()          # 省磁碟空間
        ok.touch()
    reset_work(pack, quiet=True)
    n = sum(1 for p in (ORIG / pack).rglob('*') if p.is_file())
    print(f'學長的 {pack} 包：{n} 個檔，原始檔在 {ORIG / pack}，執行用的複本在 {WORK / pack}')


def reset_work(pack, quiet=False):
    """把執行用的複本恢復成和原始檔一模一樣（之前跑過的輸出會被清掉）。"""
    dst = WORK / pack
    if dst.exists():
        shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(ORIG / pack, dst, symlinks=True)
    if not quiet:
        print('複本已恢復成原始狀態：', dst)


# ---------------------------------------------------------------- 學長當年的 Python 環境
def make_env():
    """建立 Python 3.10 + TensorFlow 2.11 的虛擬環境（約 1–2 分鐘；只做一次）。"""
    if PY.exists():
        out = subprocess.run([str(PY), '-c', 'import tensorflow as tf, sys; print(sys.version.split()[0], tf.__version__)'],
                             capture_output=True, text=True)
        if out.returncode == 0:
            print('學長當年的環境已經在了：Python %s、TensorFlow %s' % tuple(out.stdout.split()[-2:]))
            return
    if shutil.which('uv') is None:
        _sh([sys.executable, '-m', 'pip', 'install', '-q', 'uv'])
    print('建立 Python 3.10 環境並安裝 TensorFlow 2.11 等套件（版本全部寫死，見 requirements_tf211.txt）…', flush=True)
    _sh(['uv', 'venv', '-q', '-p', '3.10', str(VENV)])
    _sh(['uv', 'pip', 'install', '-q', '-p', str(PY), '-r', str(HERE / 'requirements_tf211.txt')])
    out = subprocess.run([str(PY), '-c', 'import tensorflow as tf, sys; print(sys.version.split()[0], tf.__version__)'],
                         capture_output=True, text=True, check=True)
    print('完成：Python %s、TensorFlow %s' % tuple(out.stdout.split()[-2:]))


# ---------------------------------------------------------------- 看原始碼
def _read(path):
    raw = Path(path).read_bytes()
    for enc in ('utf-8', 'big5', 'cp950', 'latin-1'):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue


def source(pack, rel):
    return _read(ORIG / pack / rel).replace('\r\n', '\n').replace('\r', '\n')


def show(pack, rel, a=None, b=None):
    """印出學長原始碼（含行號）。a、b 是要看的起訖行（從 1 數，含頭含尾）；不給就印整個檔。"""
    lines = source(pack, rel).split('\n')
    if lines and lines[-1] == '':
        lines = lines[:-1]
    a = a or 1
    b = min(b or len(lines), len(lines))
    print(f'── {rel}：第 {a}–{b} 行（全檔 {len(lines)} 行）──')
    w = len(str(b))
    for i in range(a, b + 1):
        print(f'{i:>{w}} │ {lines[i - 1]}')


# ---------------------------------------------------------------- 改複本（只在必要時）
def patch_text(text, patches):
    """patches：[(行號, 原本那一行要含有的字, 換成的新內容), ...]。新內容可以是多行。
    行號以原始檔為準；先檢查原本那一行真的含有指定文字，確保改的是對的地方。"""
    lines = text.split('\n')
    for ln, must, new in sorted(patches, key=lambda p: -p[0]):
        old = lines[ln - 1]
        if must not in old:
            raise ValueError(f'第 {ln} 行不含「{must}」：{old!r}')
        lines[ln - 1:ln] = new.split('\n')
    return '\n'.join(lines)


def uncomment(ln_from, ln_to):
    """產生「把第 ln_from–ln_to 行的註解拿掉」的 patch（只拿掉每行最前面的一個 # 或 %）。"""
    def f(text):
        lines = text.split('\n')
        for i in range(ln_from - 1, ln_to):
            lines[i] = re.sub(r'^(\s*)(#|%) ?', r'\1', lines[i], count=1)
        return '\n'.join(lines)
    f.desc = f'拿掉第 {ln_from}–{ln_to} 行的註解'
    return f


def prepare(pack, rel, patches=(), out_name=None):
    """把要跑的程式準備好（放在複本資料夾）；有 patch 就套用並印出差異。回傳複本裡的檔名。"""
    text = source(pack, rel)
    new = text
    for p in patches:
        new = p(new) if callable(p) else patch_text(new, [p])
    wd = (WORK / pack / rel).parent
    name = Path(rel).name
    if new != text:
        name = out_name or ('colab_' + name)
        diff = difflib.unified_diff(text.split('\n'), new.split('\n'), f'原始 {rel}', f'改過的複本 {name}', n=0, lineterm='')
        print('為了能在 Colab 上跑，複本改了下面這幾行（- 是原本，+ 是改後；其他行一字未改）：')
        for d in diff:
            print('   ', d)
        print()
    (wd / name).write_text(new, encoding='utf-8')
    return wd, name


def _snapshot(d):
    snap = {}
    for p in Path(d).rglob('*'):
        if p.is_file():
            st = p.stat()
            snap[p] = (st.st_size, st.st_mtime_ns)
    return snap


def _changes(before, after, root):
    new = sorted(p for p in after if p not in before)
    mod = sorted(p for p in after if p in before and after[p] != before[p])
    fmt = lambda p: f'{p.relative_to(root)}（{after[p][0]:,} bytes）'
    return [fmt(p) for p in new], [fmt(p) for p in mod]


def _stream(cmd, cwd, env, timeout, head, tail, log):
    t0 = time.time()
    proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, errors='replace', bufsize=1)
    n, buf = 0, []
    noise = re.compile(r'(cuda_dnn|cuda_blas|cuda_fft|computation_placer|absl::InitializeLog|oneDNN custom|'
                       r'rebuild TensorFlow with the appropriate|cpu_feature_guard|TF-TRT Warning|could not open file to read NUMA)')
    with open(log, 'w', encoding='utf-8') as lf:
        try:
            for line in proc.stdout:
                lf.write(line)
                if noise.search(line):
                    continue
                n += 1
                if n <= head:
                    print(line, end='', flush=True)
                else:
                    buf.append(line)
                    if len(buf) > tail:
                        buf.pop(0)
                if time.time() - t0 > timeout:
                    proc.kill()
                    print(f'\n（超過 {timeout} 秒，強制停止）')
                    break
        except KeyboardInterrupt:
            proc.kill()
            print('\n（你按了停止）')
    proc.wait()
    if n > head:
        print(f'\n…（中間省略 {n - head - len(buf)} 行；完整輸出在 {log}）…\n')
        print(''.join(buf), end='')
    return proc.returncode, time.time() - t0


def _show_figs(figdir):
    figs = sorted(Path(figdir).glob('*.png'))
    if not figs:
        return
    try:
        from IPython.display import Image, display
        print(f'程式畫了 {len(figs)} 張圖：')
        for f in figs:
            display(Image(filename=str(f), width=700))
    except Exception:
        print('圖存在：', figdir)


def run_py(rel, patches=(), timeout=3600, head=150, tail=60, args=()):
    """用學長當年的環境（Python 3.10 + TF 2.11）在複本資料夾裡執行學長的 .py。"""
    wd, name = prepare('python', rel, patches)
    figdir = WORK / '_figs' / Path(rel).stem
    if figdir.exists():
        shutil.rmtree(figdir)
    figdir.mkdir(parents=True)
    env = dict(os.environ, MPLBACKEND='Agg', TF_CPP_MIN_LOG_LEVEL='2', PYTHONUNBUFFERED='1',
               PYTHONPATH=str(HERE / 'runtime'), SENIOR_FIG_DIR=str(figdir), CUDA_VISIBLE_DEVICES='')
    env.pop('MPLCONFIGDIR', None)
    before = _snapshot(wd)
    print(f'▶ 執行：python {name}（工作資料夾 {wd}；Python 3.10 + TensorFlow 2.11）\n', flush=True)
    rc, sec = _stream([str(PY), name, *args], wd, env, timeout, head, tail, WORK / f'_log_{Path(rel).stem}.txt')
    after = _snapshot(wd)
    new, mod = _changes(before, after, wd)
    if name != Path(rel).name:
        new = [x for x in new if not x.startswith(name)]
    print(f'\n■ 結束代碼 {rc}（0 = 正常結束，其他 = 中途出錯）；花了 {sec / 60:.1f} 分鐘')
    print('  新寫出的檔：', '、'.join(new) if new else '沒有')
    print('  被覆寫的檔：', '、'.join(mod) if mod else '沒有')
    _show_figs(figdir)
    return rc


# ---------------------------------------------------------------- Octave（給 MATLAB 包用）
def make_octave():
    """安裝 Octave（MATLAB 的免費相容軟體）和 signal、communications 套件（約 2–3 分鐘；只做一次）。"""
    if shutil.which('octave-cli') is None:
        print('安裝 Octave…（約 2–3 分鐘）', flush=True)
        _sh('apt-get -qq update && DEBIAN_FRONTEND=noninteractive apt-get -qq install -y octave octave-signal octave-communications gnuplot-nox > /dev/null')
    v = subprocess.run(['octave-cli', '--version'], capture_output=True, text=True).stdout.split('\n')[0]
    print(v)


def octave_compat(text):
    """MATLAB 可以寫 "Frame: " + i 把字串和數字接起來，Octave 不行；改成 Octave 也懂的 ["Frame: " num2str(i)]。"""
    return re.sub(r'"([^"\n]*)"\s*\+\s*([A-Za-z_]\w*(?:\([^()]*\))?)', r'["\1" num2str(\2)]', text)


def keep_only(*ranges):
    """產生「只執行指定的幾段行、其他行先當成註解」的 patch（行號不變，錯誤訊息的行號仍對得上原檔）。"""
    def f(text):
        lines = text.split('\n')
        keep = set()
        for a, b in ranges:
            keep.update(range(a, b + 1))
        return '\n'.join(l if (i + 1) in keep or not l.strip() else '% [Colab 這次不執行] ' + l for i, l in enumerate(lines))
    return f


def run_m(rel, pre='', post='', patches=(), timeout=3600, head=150, tail=60, cwd=None, shims=True, out_name=None):
    """在複本資料夾用 Octave 執行學長的 .m。pre／post 是執行前後另外下的 Octave 指令（會印出來）。
    MATLAB 和 Octave 有一處寫法不同（字串 + 數字），會自動改成 Octave 的寫法並印出差異。"""
    wd, name = prepare('matlab', rel, list(patches) + [octave_compat], out_name=out_name)
    if cwd:
        wd = WORK / 'matlab' / cwd
    figdir = WORK / '_figs' / re.sub(r'[^\w]', '_', rel)
    if figdir.exists():
        shutil.rmtree(figdir)
    figdir.mkdir(parents=True)
    script_path = (WORK / 'matlab' / rel).parent / name
    shim = f"addpath('{HERE / 'octave_shims'}');" if shims else ''
    code = f"""
pkg load signal; pkg load communications;
warning('off', 'all'); graphics_toolkit('gnuplot'); set(0, 'defaultfigurevisible', 'off');
{shim}
{pre}
try
  run('{script_path}');
catch err
  fprintf(2, '\\n[Octave 錯誤] %s\\n', err.message);
  for k = 1:numel(err.stack)
    fprintf(2, '  在 %s 第 %d 行\\n', err.stack(k).name, err.stack(k).line);
  end
end
{post}
figs = sort(get(0, 'children'));
for k = 1:numel(figs)
  try, print(figs(k), sprintf('{figdir}/fig%02d.png', k), '-dpng', '-r70'); end
end
"""
    if pre.strip():
        print('執行前先下的指令：', pre.strip())
    if post.strip():
        print('執行後另外下的指令：', post.strip())
    env = dict(os.environ)
    before = _snapshot(wd)
    print(f'▶ 執行：Octave 跑 {name}（工作資料夾 {wd}）\n', flush=True)
    driver = WORK / '_octave_driver.m'
    driver.write_text(code, encoding='utf-8')
    rc, sec = _stream(['octave-cli', '--no-gui', '--quiet', '--no-window-system', str(driver)], wd, env, timeout, head, tail,
                      WORK / f'_log_{re.sub(r"[^\w]", "_", rel)}.txt')
    after = _snapshot(wd)
    new, mod = _changes(before, after, wd)
    new = [x for x in new if not x.startswith(name)]
    print(f'\n■ 花了 {sec / 60:.1f} 分鐘')
    print('  新寫出的檔：', '、'.join(new) if new else '沒有')
    print('  被覆寫的檔：', '、'.join(mod) if mod else '沒有')
    _show_figs(figdir)
    return rc


def octave_eval(code, cwd=None, timeout=600):
    """跑一小段 Octave 指令並印出結果（用來檢查、比對）。"""
    shim = f"addpath('{HERE / 'octave_shims'}');"
    full = f"pkg load signal; pkg load communications; warning('off', 'all'); set(0,'defaultfigurevisible','off'); {shim}\n{code}\n"
    r = subprocess.run(['octave-cli', '--no-gui', '--quiet', '--no-window-system', '--eval', full],
                       cwd=str(cwd or WORK / 'matlab'), capture_output=True, text=True, timeout=timeout)
    print(r.stdout + r.stderr)


# ---------------------------------------------------------------- 比對
def same_file(a, b):
    """兩個檔逐位元組相同嗎？"""
    return Path(a).read_bytes() == Path(b).read_bytes()
