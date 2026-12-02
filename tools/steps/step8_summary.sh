#!/bin/bash
#: 把前面每一步的結果和論文的數字全部比一次，共 133 項，存成 ~/repro_check/out/summary.md。
#: 其中 9 項「不在誤差內」是已知的：論文寫的數字和學長留下的檔案本來就對不上（原因見 對照/說明.md）。
#: 只要不在誤差內的剛好是這 9 項，就算重現成功。
source "$(dirname "$0")/common.sh"
header "第 8 步（共 8 步）：總比對"
need "$PY" 3
sync_pkg

check
"$PY" - <<'PYEOF'
import csv, os
KNOWN = {'S1-13', 'S6-05', 'S6-13', 'S6-29', 'S6-30', 'S6-31', 'S6-44', 'S8-02', 'S8-10'}
rows = list(csv.DictReader(open(os.path.join(os.environ['RC'], 'out', 'summary.csv'), encoding='utf-8')))
no = {r['id'] for r in rows if r['within'] == '否'}
miss = {r['id'] for r in rows if r['within'] == '缺'}
print('不在誤差內：', ', '.join(sorted(no)) or '無')
if no == KNOWN and not miss:
    print('結果：和已知的 9 個不符完全一樣，重現完成。')
else:
    print('結果：和預期不同。多出：', sorted(no - KNOWN), '少了：', sorted(KNOWN - no), '缺：', sorted(miss))
    if miss:
        print('有「缺」代表那一步沒跑完：S1 S2 S4 S5 → 第 4 步，S6 S9 → 第 5 步，S7 S8 → 第 6 步，S3 → 第 7 步。')
PYEOF
echo
echo "結果表：$RC/out/summary.md"
