# -*- coding: utf-8 -*-
"""wiki 数学审查 21-25 组：失锁核边界失配公式同步源正稿今日订正。正文零留痕。"""
import os, re
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = chr(10)
def rep(rel, old, new):
    p=os.path.join(ROOT,rel); s=open(p,encoding='utf-8',newline='').read()
    if old not in s:
        if new in s: print('SKIP',repr(old[:30])); return
        raise AssertionError((rel,'not found',old[:60]))
    assert s.count(old)==1,(rel,'count',s.count(old))
    open(p,'w',encoding='utf-8',newline='').write(s.replace(old,new)); print('OK',repr(old[:30]))

W=r'wiki/失锁.md'
rep(W,
 r'$$\Delta\varphi(r)=2\pi w\,\mathrm{sigmoid}(r_c/\delta)\bmod 2\pi$$',
 r'$$\Delta\varphi(r)=2\pi w\,[\,1-\mathrm{sigmoid}((r_c+1)/\delta)\,]$$')

p=os.path.join(ROOT,'修订记录','失锁-修订记录.md')
entries=[r'- **2026-11-19 数学审查订正：核边界失配公式同步源正稿**（触发：wiki 全库数学审查，溯源正稿当日订正）',
 r'    - 原式 $2\pi w\,\mathrm{sigmoid}(r_c/\delta)\bmod 2\pi$ 沿用已被源正稿今日废弃的印刷式（漏核外一格 $+1$、缺整体翻转、多 $\bmod 2\pi$）；源正稿第 48 行订正为 $2\pi w[1-\mathrm{sigmoid}((r_c+1)/\delta)]$（与数值偏差 0.00%）。wiki 同步该订正式。']
if not os.path.exists(p):
    open(p,'w',encoding='utf-8',newline='').write(N.join([r'# 失锁 修订记录',r'',r'> 来源：[[失锁]]',r'',N.join(entries),r''])); print('NEW rec 失锁')
else:
    s=open(p,encoding='utf-8',newline='').read(); m=re.search(r'^> 来源：\[\[[^\]]+\]\]$',s,re.M)
    for e in entries:
        if re.sub(r'\s','',e) in re.sub(r'\s','',s): continue
        s=s[:m.end()]+N+N+e+s[m.end():].lstrip(N)
    open(p,'w',encoding='utf-8',newline='').write(s); print('REC 失锁')
print('==== DONE ====')
