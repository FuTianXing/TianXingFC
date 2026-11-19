# -*- coding: utf-8 -*-
"""wiki 数学审查 36-50 组：手征/换挡线/时间/标度约定/模态空间/法线场订正。正文零留痕。"""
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

# 1) 手征：投影算符漏 i
rep(r'wiki/手征.md',
 r'$$P_{\pm} = \frac{1}{2}(I \pm J), \qquad P_+ + P_- = I, \qquad P_+ P_- = 0.$$',
 r'$$P_{\pm} = \frac{1}{2}(I \mp iJ), \qquad P_+ + P_- = I, \qquad P_+ P_- = 0.$$')
rec('手征',[r'- **2026-11-19 数学审查订正：手征投影算符 $i$ 因子**（触发：wiki 全库数学审查，幂等性复算）',
 r'    - 原式 $P_\pm=\frac12(I\pm J)$ 在 $J^2=-I$ 下给 $P_+^2=J/2\ne P_+$、$P_+P_-=I/2\ne0$，非投影算符；改为 $P_\pm=\frac12(I\mp iJ)$，幂等、正交、$P_+$ 投到 $+i$ 本征支，连带 $T_3=\frac12(P_+-P_-)=-iJ/2$ 为厄米（$J$ 反厄米）。正稿始终用 $\gamma_5$ 形式，属 wiki 转写错。'])

# 2) 换挡线：源错 F''=0，wiki 侧改自洽表述
rep(r'wiki/换挡线.md',
 r"该点满足 $F'=F''=0$（二阶平稳点），是源-波耦合层的结构点",
 r"该点满足 $F'=0$ 且剖面拐点 $\theta''=0$（源-波耦合层的换挡条件；原写 $F''=0$ 不成立——$F=2\theta(1-\theta)$ 在极大点 $F''=-1/(2W^2)<0$，真正归零的是 $\theta''$），是源-波耦合层的结构点")
rec('换挡线',[r'- **2026-11-19 数学审查订正：换挡条件 $F\'\'=0$**（触发：wiki 全库数学审查，二阶导数复算）',
 r'    - 原式 $F\'\'=0$ 不成立：$F=2\theta(1-\theta)$ 在 $\theta=1/2$ 处 $F\'\'=-4(\theta\')^2=-1/(2W^2)<0$；真正归零使 $L_2=-\partial_x^2\theta$ 换挡的是剖面拐点 $\theta\'\'=0$。此错为源错，已扩散至第962/970号注记与术语表第316行；wiki 侧改为自洽表述，基准与注记属禁区未擅改，需作者裁决后回源订正。'])

# 3) 时间：引力红移比值倒置（源错）
rep(r'wiki/时间.md',
 r'\frac{\omega_{\rm obs}}{\omega_{\rm em}}=\sqrt{\frac{1-2\theta_{\rm obs}}{1-2\theta_{\rm em}}}',
 r'\frac{\omega_{\rm obs}}{\omega_{\rm em}}=\sqrt{\frac{1-2\theta_{\rm em}}{1-2\theta_{\rm obs}}}')
rec('时间',[r'- **2026-11-19 数学审查订正：引力红移频率比分子分母**（触发：wiki 全库数学审查，静态度规测频推导）',
 r'    - 原式给出发射者在井底时比值 $>1$（蓝移），与体系"红移后能量偏小"的应用直接冲突；由 $\omega\sqrt{-g_{00}}=$ 常数得正确式 $\omega_{\rm obs}/\omega_{\rm em}=\sqrt{(1-2\theta_{\rm em})/(1-2\theta_{\rm obs})}<1$。此错为源错（理论总纲《时空观》§7.1、《引力机制链条》第144行同错），属禁区未擅改，wiki 侧改正，需作者裁决后回源订正。'])

# 4) 标度约定：E 与 rho*c^2 同分布（源旧口径，源已订正为 E≈rho）
rep(r'wiki/标度约定.md',
 r'静态弱场下与 $\rho c^2$ 同分布，比例论证照读，两套源换算取第 863 号因子',
 r'静态弱场下与 $\rho$ 同分布（质量密度口径；原写 $\rho c^2$ 会给 $8\pi G\rho$、与目标差 $c^2$，源正稿 2026-11-19 已订正），比例论证照读，两套源换算取第 863 号因子')
rec('标度约定',[r'- **2026-11-19 数学审查订正：源项能量/质量密度口径**（触发：wiki 全库数学审查，溯源源正稿当日订正）',
 r'    - 原式称 $\mathcal E$ 与 $\rho c^2$ 同分布，代入 $\nabla^2\theta=-4\pi G\mathcal E/c^2$ 得 $-4\pi G\rho$，与 $\theta=-\Phi/c^2$ 要求的 $-4\pi G\rho/c^2$ 差 $c^2$、使 $\nabla^2(\theta+\Phi/c^2)\ne0$。源正稿第284行今日已订正为 $\mathcal E\approx\rho$（质量密度口径）；wiki 同步该口径，方程不变。'])

# 5) 模态空间：S^3 模相位商空间
rep(r'wiki/模态空间.md',
 r'模掉整体相位（整体相位不可观测，转为超荷）后态空间为 $S^3$。',
 r'归一化（未模相位）时双模态态空间为 $S^3$；模掉整体相位（整体相位不可观测，转为超荷）后为 $S^3/U(1)=CP^1\cong S^2$（Bloch 球）。')
rec('模态空间',[r'- **2026-11-19 数学审查订正：双模态商空间**（触发：wiki 全库数学审查，商空间复算）',
 r'    - 原式"模掉整体相位后为 $S^3$"错误：$S^3$ 是归一化未模相位的空间，模 $U(1)$ 得 $CP^1\cong S^2$；同段三模态"模相位得 $CP^2$"本正确，双模态写 $S^3$ 自相矛盾。源正稿第74行明确双模态模相位后为 Bloch 球 $S^2$，属 wiki 转写错。'])

# 6) 法线场：双覆盖纤维
rep(r'wiki/法线场.md',
 r'$\mathrm{SU}(2) \cong S^3 \to \mathrm{SO}(3)$ 是双重覆盖（Hopf 丛，纤维同为 $S^1$）',
 r'$\mathrm{SU}(2) \cong S^3 \to \mathrm{SO}(3)\cong\mathbb{RP}^3$ 是双重覆盖（纤维为离散二点 $\mathbb{Z}_2$，$q\mapsto\pm q$；Hopf 丛是另一对象 $S^1\hookrightarrow S^3\to S^2$）')
rec('法线场',[r'- **2026-11-19 数学审查订正：SU(2)→SO(3) 双覆盖纤维**（触发：wiki 全库数学审查，纤维丛对象核对）',
 r'    - 原式把双覆盖括注为"Hopf 丛、纤维 $S^1$"错误：$S^3\to SO(3)\cong\mathbb{RP}^3$ 纤维为 $\mathbb{Z}_2$；Hopf 丛底为 $S^2$、纤维 $S^1$。本词条第62行 $SO(3)\to S^2$（$S^1$ 纤维）本正确，第64行把纤维误移。属 wiki 独有错，源文档无此表述。'])
print('==== DONE ====')
