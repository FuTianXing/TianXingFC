# -*- coding: utf-8 -*-
import os, re, glob, json

AG = r'C:\Users\Administrator\.zcode\cli\agents'
files = glob.glob(os.path.join(AG, '**', 'output.txt'), recursive=True)

items = []
for fp in files:
    try:
        t = open(fp, encoding='utf-8', errors='replace').read()
    except Exception:
        continue
    if '疑点：' not in t and '疑点:' not in t:
        continue
    if '数学' not in t and '审查' not in t:
        continue
    # 论文名：优先论文初稿路径
    names = re.findall(r'论文初稿[\\/]+([^\n\r"`|]+?\.md)', t)
    names = [os.path.basename(n.strip()) for n in names]
    seen = set(); uniq = []
    for n in names:
        if n not in seen:
            seen.add(n); uniq.append(n)
    if not uniq:
        # 退而求其次：### 标题里带 .md 或明显论文名
        for m in re.findall(r'^###\s+([^\n]{4,80})$', t, re.M):
            mm = m.strip().strip('*').strip()
            if mm and mm not in seen and '结论' not in mm and '确认' not in mm and '存疑' not in mm:
                seen.add(mm); uniq.append(mm)
    if not uniq:
        continue
    # 提取每个疑点条目：从疑点所在列表项起点到下一列表项/结论
    pos = [m.start() for m in re.finditer(r'疑点[：:]', t)]
    for k, p in enumerate(pos):
        # 向前找条目起点（列表符号或 ### 标题或空行）
        start = p
        for m in re.finditer(r'(?:^|\n)(?:\s*(?:[-*+]\s+|\d+[\.、]\s+|\*\*存疑|\*\*疑点)|#{2,4}\s)', t[:p]):
            start = m.start() + (1 if m.group(0).startswith('\n') else 0)
        end = pos[k+1] if k+1 < len(pos) else len(t)
        # 条目之间若有"结论"节，截断
        mcon = re.search(r'\n\s*(?:\*\*)?结论[：:\*]*', t[p:end])
        if mcon:
            end = p + mcon.start()
        chunk = t[start:end].strip()
        chunk = re.sub(r'\n{3,}', '\n\n', chunk)
        if len(chunk) > 2500:
            chunk = chunk[:2500] + '…（截断）'
        items.append({'papers': uniq, 'text': chunk, 'src': os.path.basename(os.path.dirname(fp))})

# 去重：同一疑点文本在不同报告重复出现
seen_txt = set(); dedup = []
for it in items:
    key = it['text'][:160]
    if key in seen_txt:
        continue
    seen_txt.add(key); dedup.append(it)

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_math_audit_doubts_raw.json')
json.dump(dedup, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('报告数', len(files), '提取疑点', len(items), '去重后', len(dedup))
from collections import Counter
c = Counter()
for it in dedup:
    for n in it['papers'][:1]:
        c[n] += 1
print('覆盖论文数', len(c))
for n, k in c.most_common(15):
    print(k, n[:60])
