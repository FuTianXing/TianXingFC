# -*- coding: utf-8 -*-
"""wiki 数学审查 51-65 组：相属性/相位耦合标度/洛伦兹符号订正。正文零留痕。"""
import os, re
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N=chr(10)
def rep(rel,old,new,cnt=1):
    p=os.path.join(ROOT,rel); s=open(p,encoding='utf-8',newline='').read()
    n=s.count(old)
    if n==0:
        if new in s: print('SKIP',repr(old[:28])); return
        raise AssertionError((rel,'not found',old[:60]))
    if n!=cnt: print('WARN count=%d'%n,repr(old[:28]))
    open(p,'w',encoding='utf-8',newline='').write(s.replace(old,new)); print('OK',repr(old[:28]))
def rec(fn,entries):
    p=os.path.join(ROOT,'修订记录',fn+'-修订记录.md')
    if not os.path.exists(p):
        open(p,'w',encoding='utf-8',newline='').write(N.join([r'# '+fn+r' 修订记录',r'',r'> 来源：[[%s]]'%fn,r'',N.join(entries),r''])); print('NEW rec',fn)
    else:
        s=open(p,encoding='utf-8',newline='').read(); m=re.search(r'^> 来源：\[\[[^\]]+\]\]$',s,re.M)
        for e in entries:
            if re.sub(r'\s','',e) in re.sub(r'\s','',s): continue
            s=s[:m.end()]+N+N+e+s[m.end():].lstrip(N)
        open(p,'w',encoding='utf-8',newline='').write(s); print('REC',fn)

# 1) 相属性：投影算符漏 i（wiki 转写错，与手征同型）
rep(r'wiki/相属性.md',
 r'$P_{\pm}=(I\pm J)/2$ 在模态空间处处有定义',
 r'$P_{\pm}=(I\mp iJ)/2$ 在模态空间处处有定义')
rec('相属性',[r'- **2026-11-19 数学审查订正：手征投影算符 $i$ 因子**（触发：wiki 全库数学审查，幂等性复算）',
 r'    - 原式 $(I\pm J)/2$ 在 $J^2=-I$ 下不幂等（$((I+J)/2)^2=J/2$），非投影算符；改为 $(I\mp iJ)/2$。正稿用 $(1-\gamma_5)/2$（无误），属 wiki 改写致误。'])

# 2) 相位耦合标度：K0 量纲频率平方→频率（源错：术语表/理论总纲；源论文正确）
rep(r'wiki/相位耦合标度.md',
 r'$K_0$ 的量纲是频率平方（时间的倒数平方），不是力，也不是弹簧常数。',
 r'$K_0$ 的量纲是频率（时间的倒数 $T^{-1}$），不是力，也不是弹簧常数。')
rep(r'wiki/相位耦合标度.md',
 r'$K_0$ 的量纲是频率平方，「劲道」只能作类比',
 r'$K_0$ 的量纲是频率，「劲道」只能作类比')
rec('相位耦合标度',[r'- **2026-11-19 数学审查订正：$K_0$ 量纲**（触发：wiki 全库数学审查，三路量纲复算）',
 r'    - 原写"$K_0$ 量纲是频率平方"：$K_0=1/(2\pi t_P)$ 给 $[K_0]=T^{-1}$；$v_s^2=K_0l_P^2/\bar t_P$ 与哈密顿量 $-\hbar K_{ij}\cos$ 均要求 $T^{-1}$。源论文（色散关系篇第191行）正确写"量纲 $1/t$"，误写"频率平方"的源头是术语表第184行与规范场论公设篇第73行，属禁区未擅改，wiki 侧改正，需作者裁决后回源订正。'])

# 3) 洛伦兹符号：表格记号笔误 Δt/t_P = 2t_P → Δt = 2t_P
rep(r'wiki/洛伦兹符号.md',
 r'| 第 434 条 $\Delta t/t_P = 2t_P$ 配置 |',
 r'| 第 434 条 $\Delta t = 2t_P$ 配置 |')
rec('洛伦兹符号',[r'- **2026-11-19 数学审查订正：第434条表格记号**（触发：wiki 全库数学审查，量纲核对）',
 r'    - 原表格左端 $\Delta t/t_P$ 无量纲、右端 $2t_P$ 有量纲，源注记为 $\Delta t=2t_P$；纯记号笔误，比值 $-0.5$ 与判断均正确。'])
print('==== DONE ====')
