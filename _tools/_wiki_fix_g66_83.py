# -*- coding: utf-8 -*-
"""wiki 数学审查最后一批：螺旋度/纤维丛/超选择/退相干/键弹性订正。正文零留痕。"""
import os, re
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N=chr(10)
def rep(rel,old,new):
    p=os.path.join(ROOT,rel); s=open(p,encoding='utf-8',newline='').read()
    if old not in s:
        if new in s: print('SKIP',repr(old[:28])); return
        raise AssertionError((rel,'not found',old[:60]))
    assert s.count(old)==1,(rel,'count',s.count(old))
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

# 1) 螺旋度：投影算符漏 i
rep(r'wiki/螺旋度.md',
 r'$P_{\pm} = \tfrac{1}{2}(I \pm J)$',
 r'$P_{\pm} = \tfrac{1}{2}(I \mp iJ)$')
rec('螺旋度',[r'- **2026-11-19 数学审查订正：手征投影算符 $i$ 因子**（触发：wiki 全库数学审查，幂等性复算）',
 r'    - 原式 $(I\pm J)/2$ 在 $J^2=-I$ 下不幂等（$((I+J)/2)^2=J/2$）；改为 $(I\mp iJ)/2$。与手征、相属性同为同型转写错，基准词条手征已用正确形式。'])

# 2) 纤维丛：曲率不决定联络等价类
rep(r'wiki/纤维丛.md',
 r'这与纤维丛语言中「联络的等价类由曲率决定、示性类只是其积分」的分层一致',
 r'这与纤维丛语言中「平坦联络也须由 holonomy 群（模共轭）分类、曲率相同的联络未必规范等价、示性类只是曲率的积分」的分层一致')
rec('纤维丛',[r'- **2026-11-19 数学审查订正：联络等价类分类标准**（触发：wiki 全库数学审查，标准结果核对）',
 r'    - 原式"联络的等价类由曲率决定"错误：曲率相同的平坦联络可因 holonomy 不同而不规范等价（AB 型、环面不同 Wilson 线），完备不变量是 holonomy 群模共轭。本句前半段恰给出正确口径，后半对标表述与之矛盾，改为一致表述。'])

# 3) 超选择：简并指数 vs 简并
rep(r'wiki/超选择.md',
 r'（基态简并 = $N^2$，与 L、N 无关）',
 r'（基态简并 = $N^{2g}$，其中环面亏格 $g=1$ 给 $N^2$；简并指数 $2g$ 与 L、N 无关，简并值本身依赖 N）')
rec('超选择',[r'- **2026-11-19 数学审查订正：简并与简并指数**（触发：wiki 全库数学审查，溯源源论文）',
 r'    - 原式"简并=$N^2$，与 L、N 无关"自相矛盾（$N=2,3,4$ 应给不同值）；源论文《电荷的本质》§数值确认为"简并指数 $2g$ 与 L、N 无关"。改正区分指数与简并值。'])

# 4) 退相干：振幅型可见度定义去平方（与源注记第684号一致）
rep(r'wiki/退相干.md',
 r'\mathcal{V}(t) = \left|\left\langle \psi_0(0)\,\middle|\,\psi_0(t)\right\rangle\right|^2.',
 r'\mathcal{V}(t) = \left|\left\langle \psi_0(0)\,\middle|\,\psi_0(t)\right\rangle\right|.')
rec('退相干',[r'- **2026-11-19 数学审查订正：振幅型可见度定义**（触发：wiki 全库数学审查，溯源第684号注记）',
 r'    - 原式把振幅型可见度写成平方重叠 $|\langle\psi|\psi\rangle|^2$，与同词条"纯指数 $e^{-\Gamma_{\rm coh}t}$"及"33% 差"不自洽（平方应给 $e^{-2\Gamma t}$、偏差 76%）。源第684号注记定义 $V_{\rm amp}=|\langle e^{i\phi}\rangle|=e^{-\Gamma t}$（未平方），去掉平方即自洽。'])

# 5) 键弹性：k/K 注解颠倒
rep(r'wiki/键弹性.md',
 r'（$k$ 为 PN 势强度、$K$ 为弹性刚度）',
 r'（$k$ 为弹性刚度、$K$ 为 PN 锁定势强度，与 $\ell^*\sim\sqrt{\kappa_\parallel/\kappa_\phi}$ 同口径）')
rec('键弹性',[r'- **2026-11-19 数学审查订正：FK 记号注解**（触发：wiki 全库数学审查，溯源复合模型注记）',
 r'    - 原式把 $k$ 注为 PN 势强度、$K$ 注为弹性刚度，与源注记（$k$ 弹性项系数、$K$ 锁定势系数）及本词条第37行 $\sqrt{\kappa_\parallel/\kappa_\phi}$ 相反；公式本身正确，仅注解颠倒，改正之。'])
print('==== DONE ====')
