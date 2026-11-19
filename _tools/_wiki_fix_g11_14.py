# -*- coding: utf-8 -*-
"""wiki 数学审查 11-14 组：内部弹性/净口径/准模订正。正文零留痕。"""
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

def ensure_rec(fn, entries):
    p=os.path.join(ROOT,'修订记录',fn+'-修订记录.md'); src=fn
    if not os.path.exists(p):
        open(p,'w',encoding='utf-8',newline='').write(N.join([r'# '+fn+r' 修订记录',r'',r'> 来源：[[%s]]'%src,r'',N.join(entries),r''])); print('NEW rec',fn)
    else:
        s=open(p,encoding='utf-8',newline='').read(); m=re.search(r'^> 来源：\[\[[^\]]+\]\]$',s,re.M)
        for e in entries:
            if re.sub(r'\s','',e) in re.sub(r'\s','',s): continue
            s=s[:m.end()]+N+N+e+s[m.end():].lstrip(N)
        open(p,'w',encoding='utf-8',newline='').write(s); print('REC',fn)

# 1) 内部弹性：CM 分式量纲
rep(r'wiki/内部弹性.md',
 r'Clausius-Mossotti 密度标度 $(\varepsilon_0-1)/(\varepsilon_0+2) = \beta^2/3$',
 r'Clausius-Mossotti 密度标度 $(\varepsilon_0-1)/(\varepsilon_0+2) = \beta^2/(3\omega_0^2)$（源注记取 $\omega_0=1$ 归一化为 $\beta^2/3$）')
ensure_rec('内部弹性',[
 r'- **2026-11-19 数学审查订正：Clausius-Mossotti 分式量纲**（触发：wiki 全库数学审查，量纲核对）',
 r'    - 原式 $(\varepsilon_0-1)/(\varepsilon_0+2)=\beta^2/3$ 左无量纲、右 $\beta^2\sim\omega_0^2$ 有 $T^{-2}$ 量纲，且同句 $\beta^2=3\omega_0^2$ 冲突；源注记（第582条）在 $\omega_0=1$ 归一化下写 $\beta^2/3$，wiki 未承接该约定。补分母 $3\omega_0^2$ 并注明归一化来源。',
])

# 2) 净口径：比值整体错置给密度
rep(r'wiki/净口径.md',
 r'\rho_u^{3D}(r) = \frac{\rho_{1D}(r)\,a_{\rm src}^3}{3\,MTOT\,r^2}.',
 r'整体比值为 $\rho_{1D}(r)a_{\rm src}^3/(3\,MTOT\,r^2)$（无量纲）；三维密度 $\rho_u^{3D}(r)$ 为该比值乘 $\rho_{\rm src}^{3D}$，即 $\rho_u^{3D}(r)=\rho_{\rm src}^{3D}\,\rho_{1D}(r)a_{\rm src}^3/(3\,MTOT\,r^2)$.')
ensure_rec('净口径',[
 r'- **2026-11-19 数学审查订正：密度公式分解错置**（触发：wiki 全库数学审查，溯源第1141号注记）',
 r'    - 原式把 $\rho_{1D}a_{\rm src}^3/(3MTOT r^2)$ 归给 $\rho_u^{3D}$ 单独，使三维密度无量纲；量纲验算 $(M/L)L^3/(ML^2)=1$ 表明该式整体即无量纲比值 $\delta c^2/c^2$，密度须再乘 $\rho_{\rm src}^{3D}$。按源注记第11行改正。',
])

# 3) 准模：一维/三维势能页数值写反
rep(r'wiki/准模.md',
 r'一维 $-0.25$、三维 $-0.29$',
 r'一维 $-0.29$、三维 $-0.25$')
ensure_rec('准模',[
 r'- **2026-11-19 数学审查订正：势能页维度归属写反**（触发：wiki 全库数学审查，溯源第1134/1151号注记）',
 r'    - 原式一维 $-0.25$、三维 $-0.29$ 与总系数（一维 $-0.79$、三维 $-0.75$）交叉矛盾：$-0.5-0.25=-0.75\ne-0.79$、$-0.5-0.29=-0.79\ne-0.75$。源注记明写三维解析 $-0.25$、一维 $-0.29$，改为一维 $-0.29$、三维 $-0.25$ 后两维加总与各总系数一致。',
])
print('==== DONE ====')
