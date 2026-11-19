# -*- coding: utf-8 -*-
"""把台账按篇分组导出为分批任务单，每批约 12 篇，供并行复算。"""
import os, json, re
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = chr(10)
ledger = json.load(open(os.path.join(ROOT, '_tools', '_doubt_ledger.json'), encoding='utf-8'))

# 论文文件名映射：从清单篇目标题取 wikilink 内实名
name_by_paper = {}
for it in ledger:
    m = re.search(r'\[\[([^\]]+)\]\]', it['ptitle'])
    name_by_paper[it['paper']] = m.group(1) if m else it['ptitle']

by_paper = {}
for it in ledger:
    by_paper.setdefault(it['paper'], []).append(it)

papers = sorted(by_paper)
BATCH = 12
batches = [papers[i:i+BATCH] for i in range(0, len(papers), BATCH)]
OUTDIR = os.path.join(ROOT, '_tools', 'doubt_batches')
os.makedirs(OUTDIR, exist_ok=True)

for bi, ps in enumerate(batches, 1):
    L = ['# 存疑复算任务单 第 %d 批' % bi, '']
    L.append('本批篇数 %d，条目数 %d。' % (len(ps), sum(len(by_paper[p]) for p in ps)))
    L.append('')
    for p in ps:
        L.append('## 第 %03d 篇 %s' % (p, name_by_paper[p]))
        L.append('正文：`论文初稿/%s.md`' % name_by_paper[p])
        L.append('')
        for it in by_paper[p]:
            L.append('### 条目 %d（清单行 %d）' % (it['item'], it['line']))
            for f in it['fields']:
                if f.startswith('处置状态'): continue
                L.append('- ' + f)
            L.append('')
        L.append('')
    fp = os.path.join(OUTDIR, 'batch_%02d.md' % bi)
    open(fp, 'w', encoding='utf-8', newline='').write(N.join(L))
    print('batch_%02d.md: %d 篇 %d 条' % (bi, len(ps), sum(len(by_paper[p]) for p in ps)))
print('总批次', len(batches))
