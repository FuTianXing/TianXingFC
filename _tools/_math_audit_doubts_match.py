# -*- coding: utf-8 -*-
import os, re, json
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
prog = os.path.join(ROOT, '_tools', '_math_audit_progress.md')
raw = os.path.join(ROOT, '_tools', '_math_audit_doubts_raw.json')

# 进度表：编号 -> (文件名, 期望存疑数)
expect = {}
for line in open(prog, encoding='utf-8').read().splitlines():
    if not line.startswith('| '):
        continue
    p = [x.strip() for x in line.split('|')]
    if len(p) < 6 or not p[1].isdigit():
        continue
    m = re.search(r'(\d+)存疑', p[5])
    if m:
        expect[p[1]] = (p[3].replace('.md', ''), int(m.group(1)))

items = json.load(open(raw, encoding='utf-8'))

def norm(s):
    return re.sub(r'[\s\-—－:：（）()《》、,，。·]', '', s).lower()

# 按论文名匹配（双向包含或归一化相等）
by_paper = defaultdict(list)
unmatched = []
for it in items:
    hit = None
    for num, (fname, _) in expect.items():
        nf = norm(fname)
        for pn in it['papers']:
            npn = norm(pn)
            if nf == npn or (len(nf) > 12 and nf in npn) or (len(npn) > 12 and npn in nf):
                hit = num; break
        if hit:
            break
    if hit:
        by_paper[hit].append(it['text'])
    else:
        unmatched.append(it)

print('进度表带存疑篇数', len(expect), '总期望', sum(v[1] for v in expect.values()))
print('匹配上的篇数', len(by_paper), '匹配条目', sum(len(v) for v in by_paper.values()))
print('未匹配条目', len(unmatched))
print('--- 覆盖不足（期望 > 匹配）---')
short = []
for num, (fname, n) in expect.items():
    got = len(by_paper.get(num, []))
    if got < n:
        short.append((num, n, got, fname[:45]))
for num, n, got, fname in sorted(short, key=lambda x: x[1]-x[2], reverse=True)[:30]:
    print('%s 期望%d 匹配%d %s' % (num, n, got, fname))
print('--- 覆盖超出（匹配 > 期望，可能混入他篇）---')
for num, (fname, n) in list(expect.items()):
    got = len(by_paper.get(num, []))
    if got > n:
        print('%s 期望%d 匹配%d %s' % (num, n, got, fname[:45]))

out = os.path.join(ROOT, '_tools', '_math_audit_doubts_matched.json')
json.dump({'by_paper': by_paper, 'expect': expect,
           'unmatched': [u['text'] for u in unmatched]},
          open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('已写', out)
