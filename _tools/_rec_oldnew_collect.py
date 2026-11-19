# -*- coding: utf-8 -*-
"""汇总5组 agent 的 old→new 对，核对 old 在正文命中。"""
import os, json, re
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = chr(10)
L0 = json.load(open(os.path.join(ROOT, '_tools', '_doubt_ledger.json'), encoding='utf-8'))
bk = {(x['paper'], x['item']): x for x in L0}
R = json.load(open(os.path.join(ROOT, '_tools', '_rec_optimized.json'), encoding='utf-8'))

def fname_of(key):
    parts = key.split('-')
    p = int(parts[0])
    i = int(re.match(r'\d+', parts[1]).group(0))
    it = bk[(p, i)]
    m = re.search(r'\[\[([^\]]+)\]\]', it['ptitle'])
    return m.group(1) if m else it['ptitle']

# 五组数据（从 agent 输出逐字转录）——存为独立 json 便于维护
GROUPS = os.path.join(ROOT, '_tools', '_rec_oldnew_groups.json')
# 该 json 由外部写入；此处只读取汇总
groups = json.load(open(GROUPS, encoding='utf-8'))
allitems = []
for g in groups:
    allitems.extend(g)

# 核对 old 命中
miss = []
for it in allitems:
    key = it['key']
    if not it.get('old'):
        continue
    fn = fname_of(key)
    fp = os.path.join(ROOT, '论文初稿', fn + '.md')
    if not os.path.exists(fp):
        miss.append((key, 'NO_FILE', fn[:30])); continue
    body = open(fp, encoding='utf-8', newline='').read()
    old = it['old']
    n = body.count(old)
    it['count'] = n
    it['file'] = fn
    if n == 0:
        miss.append((key, 'MISS', old[:50]))

json.dump(allitems, open(os.path.join(ROOT, '_tools', '_rec_oldnew.json'), 'w', encoding='utf-8'),
          ensure_ascii=False, indent=1)
print('替换对总数', len(allitems), 'old 缺失', len(miss))
for k, why, txt in miss:
    print('  ', k, why, txt)
from collections import Counter
print('命中次数分布', dict(Counter(it.get('count', 0) for it in allitems)))
