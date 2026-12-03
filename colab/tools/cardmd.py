"""把 cards.json 的一張卡片轉成筆記本的 markdown（筆記本 2、3 共用）。"""
import json
from pathlib import Path

CARDS = json.loads((Path(__file__).with_name('cards.json')).read_text(encoding='utf-8'))


def card_md(cid, title_extra=''):
    c = CARDS[cid]
    out = [f'## {cid}｜{c["file"]}{title_extra}', '', f'<small>{c["head"]}</small>', '',
           '**一句話用途**', '', c['a'], '', '**在整個流程裡的位置、現在算哪一類**', '', c['b'], '']
    if c['d']:
        out += ['**會產生什麼（輸出）**', '', c['d'], '']
    if c['e_heads']:
        out += ['**逐段地圖**（每一段在做什麼；行號對應下面「看原始碼」那一格印出來的行號）', '']
        out += [f'- {h}' for h in c['e_heads']] + ['']
    if c['g']:
        out += ['**不改任何一行、直接執行會發生什麼**', '', c['g'], '']
    if c['k']:
        out += ['**容易誤解或踩到的地方**', '', c['k'], '']
    return '\n'.join(out)


def nlines(cid):
    return CARDS[cid]['head']
