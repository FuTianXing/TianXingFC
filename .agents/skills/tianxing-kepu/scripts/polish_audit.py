# -*- coding: utf-8 -*-
"""科普润色收尾验收：全库汇总登记覆盖、口径关键词、自检残留。

用法（工作区根下运行）：
  python .agents/skills/tianxing-kepu/scripts/polish_audit.py [--date YYYY-MM-DD]
  python .agents/skills/tianxing-kepu/scripts/polish_audit.py --date 2026-11-19 --root D:\\software\\TianXingFC

  --date 为本轮润色日期（档案里查这个日期的条目），默认取系统当天。
不改动任何文件，只输出清单。机器检查只覆盖"形"和"登记"，通顺与机制仍需人工抽读。
口径关键词命中是「需人工判断」，不是自动判错——更正句本身也会命中。
"""
import os, re, sys
from datetime import date

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from polish_check import build_index, check_file

KEPU = '科普文章'
REC = '修订记录'

def list_articles():
    out = []
    for f in sorted(os.listdir(KEPU)):
        p = os.path.join(KEPU, f)
        if os.path.isfile(p) and f.endswith('.md'):
            out.append(f[:-3])
        elif os.path.isdir(p):
            for g in sorted(os.listdir(p)):
                if g.endswith('.md'):
                    out.append(f + '/' + g[:-3])
    return out

def main():
    args = sys.argv[1:]
    today = date.today().isoformat()
    root = '.'
    if '--date' in args:
        i = args.index('--date')
        today = args[i + 1]
        del args[i:i + 2]
    if '--root' in args:
        i = args.index('--root')
        root = args[i + 1]
        del args[i:i + 2]
    os.chdir(root)

    articles = list_articles()
    print('科普篇目数:', len(articles))
    no_ptr, no_rec, no_entry = [], [], []
    for stem in articles:
        rec = os.path.join(REC, stem.split('/')[-1] + '-修订记录.md')
        md = os.path.join(KEPU, stem + '.md')
        with open(md, encoding='utf-8') as fh:
            text = fh.read()
        if not re.search(r'修订记录：\[\[', text):
            no_ptr.append(stem)
        if not os.path.exists(rec):
            no_rec.append(stem)
        else:
            with open(rec, encoding='utf-8') as fh:
                rtext = fh.read()
            if today not in rtext:
                no_entry.append(stem)
    print(f'\n[1] 缺修订记录指针 {len(no_ptr)} 篇:', *no_ptr, sep='\n  ')
    print(f'\n[2] 缺修订记录档案 {len(no_rec)} 篇:', *no_rec, sep='\n  ')
    print(f'\n[3] 档案缺 {today} 润色条目 {len(no_entry)} 篇:', *no_entry, sep='\n  ')

    # 口径关键词：列出命中位置供人工判断（非自动判错，更正句本身也会命中）
    patterns = {
        '磁单极绝对断言': r'磁单极(子)?(.{0,12})(被|根本|不可能|无法).{0,4}(禁止|存在|容许|容纳)',
        '曲率载体错配': r'(电磁场|电磁力的?)(就是|是|等于).{0,8}(实轴方向场.{0,4}曲率|实轴.{0,4}扭转)',
        '网格整体移动': r'整(张|个)(网格|晶格|床垫).{0,8}(同时走一步|整体移动|整体平移)',
        '慢变写成减速': r'包慢下来.{0,12}方程|慢下来遵守.{0,4}方程',
        '份额当余额': r'份额.{0,6}(额度|余额|攒起来|下个月用)',
    }
    print('\n[4] 口径关键词命中（需人工判断，非自动判错）:')
    for name, pat in patterns.items():
        hits = []
        for stem in articles:
            md = os.path.join(KEPU, stem + '.md')
            with open(md, encoding='utf-8') as fh:
                for i, line in enumerate(fh, 1):
                    if re.search(pat, line):
                        hits.append(f'{stem}:L{i} {line.strip()[:70]}')
        print(f'  {name}: {len(hits)} 处')
        for h in hits[:12]:
            print('    ', h)

    md_stems, html_stems, py_stems, wiki_stems = build_index()
    hard, soft = [], []
    for stem in articles:
        p, w = check_file(os.path.join(KEPU, stem + '.md'), md_stems, html_stems, py_stems, wiki_stems)
        if p: hard.append((stem, p))
        if w: soft.append((stem, w))
    print(f'\n[5] 自检[必须修]残留 {len(hard)} 篇')
    for stem, p in hard[:20]:
        print('  ', stem, p[:4])
    print(f'[6] 自检[需判断]残留 {len(soft)} 篇')
    for stem, w in soft[:30]:
        print('  ', stem, w[:5])

if __name__ == '__main__':
    main()
