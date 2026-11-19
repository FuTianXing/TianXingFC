# -*- coding: utf-8 -*-
"""核对8条外部判据订正的 old→new 在正文命中。"""
import os, json, re
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
L = json.load(open(os.path.join(ROOT, '_tools', '_doubt_ledger.json'), encoding='utf-8'))
bk = {(x['paper'], x['item']): x for x in L}
items = json.load(open(os.path.join(ROOT, '_tools', '_ext_oldnew.json'), encoding='utf-8'))

def fname(key):
    p = int(key.split('-')[0]); i = int(re.match(r'\d+', key.split('-')[1]).group(0))
    it = bk[(p, i)]
    m = re.search(r'\[\[([^\]]+)\]\]', it['ptitle'])
    return m.group(1) if m else it['ptitle']

miss = []
for it in items:
    fn = fname(it['key'])
    fp = os.path.join(ROOT, '论文初稿', fn + '.md')
    body = open(fp, encoding='utf-8', newline='').read()
    n = body.count(it['old'])
    it['file'] = fn; it['count'] = n
    print(it['key'], '命中', n, fn[:24])
    if n == 0: miss.append(it['key'])

json.dump(items, open(os.path.join(ROOT, '_tools', '_ext_oldnew_checked.json'), 'w', encoding='utf-8'),
          ensure_ascii=False, indent=1)
print('缺失', miss)
