"""在本機（非 Colab）整本執行筆記本做測試：python run_nb_test.py 筆記本.ipynb 輸出.ipynb [取代字串 舊=>新 ...]"""
import sys, time
import nbformat
from nbclient import NotebookClient

src, dst = sys.argv[1], sys.argv[2]
nb = nbformat.read(src, as_version=4)
for rep in sys.argv[3:]:
    old, new = rep.split('=>', 1)
    hit = 0
    for c in nb.cells:
        if c.cell_type == 'code' and old in c.source:
            c.source = c.source.replace(old, new); hit += 1
    print('取代', repr(old), '→', repr(new), '：', hit, '格')
t = time.time()
client = NotebookClient(nb, timeout=3600, kernel_name='python3', allow_errors=True)
client.execute()
nbformat.write(nb, dst)
errs = 0
for i, c in enumerate(nb.cells):
    if c.cell_type != 'code':
        continue
    for o in c.get('outputs', []):
        if o.get('output_type') == 'error':
            errs += 1
            print(f'--- 第 {i} 格錯誤：{o["ename"]}: {o["evalue"]}')
            print('\n'.join(o['traceback'][-3:])[:3000])
print(f'完成：{time.time() - t:.0f} 秒，錯誤 {errs} 格')
