# -*- coding: utf-8 -*-
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = chr(10)

def rep(rel, old, new):
    p = os.path.join(ROOT, rel)
    s = open(p, encoding='utf-8', newline='').read()
    if old not in s:
        if new in s:
            print('SKIP(already)', rel.split('/')[-1][:20], repr(old[:26])); return
        raise AssertionError((rel, 'old not found', old[:60]))
    n = s.count(old)
    if n != 1:
        print('WARN count=%d' % n, rel.split('/')[-1][:20], repr(old[:26]))
    s = s.replace(old, new)
    open(p, 'w', encoding='utf-8', newline='').write(s)
    print('OK', rel.split('/')[-1][:20], repr(old[:26]))

def append_rec(rel, srcs, entry):
    p = os.path.join(ROOT, rel)
    s = open(p, encoding='utf-8', newline='').read()
    for src in srcs:
        anchor = r'> 来源：[[' + src + r']]' + N + N
        if anchor in s:
            if entry.split(N)[0] in s:
                print('SKIP(rec already)', rel.split('/')[-1][:20]); return
            s = s.replace(anchor, anchor + entry, 1)
            open(p, 'w', encoding='utf-8', newline='').write(s)
            print('REC', rel.split('/')[-1][:20]); return
    raise AssertionError(('anchor missing', rel))

S87 = r'论文初稿/时空晶格作为计算体系的架构判定：五要素、只读拓扑区与介质即数据.md'
S88 = r'论文初稿/时空晶格作为计算体系：一个结构判定与两处不闭合.md'
S93 = r'论文初稿/暗物质的元相子账目：从供给端判否到代单态候选主位.md'

# ==================== 正文 ====================
rep(S87,
    r'为 $1/8$（数值 0.124781）',
    r'为 $\approx 1/8$（数值 0.124781，与 $1/8=0.125$ 差约 $0.18\%$）')

rep(S88,
    r'为 $1/8$（数值 $0.124781$）',
    r'为 $\approx 1/8$（数值 $0.124781$，与 $1/8=0.125$ 差约 $0.18\%$）')

# 093 约束式：摘要、验证表（无空格版）+ §6 式(2)（带空格版）
rep(S93,
    r'f_{\rm neu}\cdot m_{\rm bound}=\rho_{DM}\xi^3',
    r'f_{\rm neu}\cdot m_{\rm bound}\,N_{\rm refresh}=\rho_{DM}\xi^3')

rep(S93,
    r'f_{\rm neu}\cdot m_{\rm bound} = \rho_{DM}\,\xi^3',
    r'f_{\rm neu}\cdot m_{\rm bound}\,N_{\rm refresh} = \rho_{DM}\,\xi^3')

rep(S93,
    r'跨度三十多个数量级',
    r'跨度约 $8.3$ 个数量级（两端点比约 $2.2\times10^8$；原文「三十多个」与所给端点不符）')
print('---- 正文完成 ----')

# ==================== 修订记录 ====================
rep_txt = r'丰度约束式漏 $N_{\rm refresh}$ 因子'
append_rec(r'修订记录/时空晶格作为计算体系的架构判定：五要素、只读拓扑区与介质即数据-修订记录.md',
    [r'时空晶格作为计算体系的架构判定：五要素、只读拓扑区与介质即数据', r'论文初稿/时空晶格作为计算体系的架构判定：五要素、只读拓扑区与介质即数据'],
    N.join([
    r'- **2026-11-19 数学审查订正：各向异性系数精确/近似口径**（触发：全库逐篇数学审查，核对分数与所附小数）',
    r'    - §5.3 原写方向依赖系数「为 $1/8$（数值 0.124781）」，$1/8=0.125000\ne0.124781$（差约 $0.18\%$）。就地改为 $\approx1/8$，保留实测小数并注明与精确分数的偏差',
    r'']))

append_rec(r'修订记录/时空晶格作为计算体系：一个结构判定与两处不闭合-修订记录.md',
    [r'时空晶格作为计算体系：一个结构判定与两处不闭合', r'论文初稿/时空晶格作为计算体系：一个结构判定与两处不闭合'],
    N.join([
    r'- **2026-11-19 数学审查订正：各向异性系数精确/近似口径**（触发：全库逐篇数学审查，核对分数与所附小数）',
    r'    - §6.3 原写方向依赖系数「沿 $[100]$ 为 $1/8$（数值 $0.124781$）」，$1/8=0.125000\ne0.124781$（差约 $0.18\%$）。就地改为 $\approx1/8$，保留实测小数并注明偏差',
    r'']))

append_rec(r'修订记录/暗物质的元相子账目：从供给端判否到代单态候选主位-修订记录.md',
    [r'暗物质的元相子账目：从供给端判否到代单态候选主位', r'论文初稿/暗物质的元相子账目：从供给端判否到代单态候选主位'],
    N.join([
    r'- **2026-11-19 数学审查订正：' + rep_txt + r'与数量级跨度**（触发：全库逐篇数学审查，按本文产出率骨架与端点复算）',
    r'    - 摘要、§6 式 (2)、验证材料表三处原写 $f_{\rm neu}m_{\rm bound}=\rho_{DM}\xi^3$，漏掉产出率骨架 $n_{\rm neu}=(f_{\rm neu}/\xi^3)N_{\rm refresh}$ 中的 $N_{\rm refresh}$；正确式为 $f_{\rm neu}m_{\rm bound}N_{\rm refresh}=\rho_{DM}\xi^3$（与图 2 纵轴、第 1393 号注记 G3 一致）。按登记常数复算：带 $N_{\rm refresh}$ 给 $f=3.87\times10^{-50}$（与六格表吻合），漏项给 $4.34\times10^{-36}$，差 $10^{14}$ 倍。就地更正三处',
    r'    - §6 原写 $\lambda_c$ 从 $5.05\times10^{-7}$ 到 $2.30\times10^{-15}$「跨度三十多个数量级」：两端点比 $2.2\times10^8$，跨度为 $8.34$ 个数量级（按时间轴 $t^{-1/3}$ 计约 $25$，均非三十多个）。就地更正为约 $8.3$ 个数量级',
    r'']))

print('==== ALL DONE ====')
