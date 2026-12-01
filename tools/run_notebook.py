"""照順序執行 重現教學_本機_CPU.ipynb 的每一格，效果和在 Jupyter 按 Run All 相同。

- 每格執行前，印出它上方的說明文字（notebook 裡的 markdown 格）。
- 程式輸出即時印在視窗裡。
- 任何一格出錯就停下，印出錯在哪一格。
- 跑完存一份已執行的 notebook：<notebook 檔名>_已執行.ipynb（打開看和手動跑的一樣）。

用法：python run_notebook.py <notebook 路徑>
"""
import os
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

BAR = '=' * 70


class LiveClient(NotebookClient):
    """輸出一出來就印到視窗（預設的 NotebookClient 只會存進 notebook，不會印）。"""

    def output(self, outs, msg, display_id, cell_index):
        t = msg['msg_type']
        c = msg['content']
        if t == 'stream':
            sys.stdout.write(c['text'])
        elif t in ('execute_result', 'display_data'):
            data = c.get('data', {})
            if 'image/png' in data:
                print('[圖片：存在已執行的 notebook 裡]')
            elif 'text/markdown' in data:
                print(data['text/markdown'])
            elif 'text/plain' in data:
                print(data['text/plain'])
        elif t == 'error':
            print('\n'.join(c.get('traceback', [])))
        sys.stdout.flush()
        return super().output(outs, msg, display_id, cell_index)


def main():
    nb_path = Path(sys.argv[1]).resolve()
    nb = nbformat.read(nb_path, as_version=4)
    out_path = nb_path.with_name(nb_path.stem + '_已執行.ipynb')

    # 沒有逾時限制：最後一節會等 S3 訓練跑完
    client = LiveClient(nb, timeout=None, kernel_name=os.environ.get('KERNEL_NAME', 'python3'),  # 只有測試環境會改
                        resources={'metadata': {'path': str(nb_path.parent)}})

    code_total = sum(c.cell_type == 'code' for c in nb.cells)
    n = 0
    with client.setup_kernel():
        for i, cell in enumerate(nb.cells):
            if cell.cell_type == 'markdown':
                print('\n' + BAR + '\n' + cell.source.strip() + '\n' + BAR, flush=True)
                continue
            if cell.cell_type != 'code':
                continue
            n += 1
            print(f'\n--- 執行第 {n}/{code_total} 格 ---', flush=True)
            try:
                client.execute_cell(cell, i)
            except CellExecutionError:
                nbformat.write(nb, out_path)
                print(f'\n停在第 {n}/{code_total} 格（notebook 第 {i + 1} 格）。')
                print('把上面的輸出截圖給負責人；已執行的部分存在', out_path)
                sys.exit(1)
    nbformat.write(nb, out_path)
    print('\n全部執行完。已執行的 notebook：', out_path)


if __name__ == '__main__':
    main()
