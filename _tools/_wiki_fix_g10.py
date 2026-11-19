# -*- coding: utf-8 -*-
"""wiki 数学审查第10组：入口份额登记值改档后派生未同步。正文零留痕。"""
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

W=r'wiki/入口份额.md'
rep(W,
 r'| 每格一缺陷的质量密度 | $2.157\times10^{74}$ kg m$^{-3}$ |',
 r'| 每格一缺陷的质量密度 | $3.96\times10^{77}$ kg m$^{-3}$ |')
rep(W,
 r'代入 $f = 1$（每格一缺陷），得缺陷质量密度 $2.157\times10^{74}$ kg m$^{-3}$，与观测重子密度相差 $101.71$ 个数量级',
 r'代入 $f = 1$（每格一缺陷），得缺陷质量密度 $3.96\times10^{77}$ kg m$^{-3}$，与观测重子密度相差 $104.97$ 个数量级')
rep(W,
 r'（与第 1374 号链条缺陷账同一口径：每重子一缺陷、缺陷质量 $914\,m_e$）',
 r'（核子档口径：每重子一缺陷、单缺陷质量取 $M=m_p$，对应登记值 $1.0619\times10^{-105}$；第 1374 号链条账的 $914\,m_e$ 是每核子约两缺陷的可见物质档分摊读数、对应上界型检验口，非本登记值口径）')

# 修订档案
p=os.path.join(ROOT,'修订记录','入口份额-修订记录.md')
entries=[
 r'- **2026-11-19 数学审查订正：登记值改档派生同步**（触发：wiki 全库数学审查，溯源第1351/1365/1374号注记）',
 r'    - 第50行表格与第74行例子仍写旧电子档每格质量密度 $2.157\times10^{74}$ kg m$^{-3}$、深度 $101.71$：登记值 2026-11-09 已改核子档 $f=1.0619\times10^{-105}$，核子档 $m_p/l_P^3=3.96\times10^{77}$、深度 $104.97$；改为核子档值，与同词条第47/48/51/17/60行自洽。',
 r'    - 第54行括注「每重子一缺陷、缺陷质量 $914\,m_e$」属口径混用：$914\,m_e=m_p/2.008$ 是每核子约两缺陷的可见物质档分摊（第1374号链条账），每重子一缺陷应取 $M=m_p$；改写括注区分两口径，不改变作者裁决（归一质量改核子档、登记值改核子档）。',
]
if not os.path.exists(p):
    open(p,'w',encoding='utf-8',newline='').write(N.join([r'# 入口份额 修订记录',r'',r'> 来源：[[入口份额]]',r'',N.join(entries),r''])); print('NEW rec 入口份额')
else:
    s=open(p,encoding='utf-8',newline='').read(); m=re.search(r'^> 来源：\[\[[^\]]+\]\]$',s,re.M)
    for e in entries:
        if re.sub(r'\s','',e) in re.sub(r'\s','',s): continue
        s=s[:m.end()]+N+N+e+s[m.end():].lstrip(N)
    open(p,'w',encoding='utf-8',newline='').write(s); print('REC 入口份额')
print('==== DONE ====')
