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

S136 = r'论文初稿/相位的非定域纠缠：速率分离、纤维紧致性与整体非平凡的几何解释.md'
S140 = r'论文初稿/碰撞接力：元相子时空的微观因果引擎.md'
S142 = r'论文初稿/离散镶嵌：元相子潜无穷增长与空间膨胀的微观机制.md'
S143 = r'论文初稿/等效原理与广义协变性的几何归结：元相子框架下的推导、实验约束与判否边界.md'

# ==================== 正文 ====================
rep(S136, r'2\pi c\,\delta(\arg\psi)', r'c\,\delta(\arg\psi)')

rep(S140,
    r'其中阻尼组的偏移量缓增至 0.043，与弹性类事件长期缓降的预测一致',
    r'其中宽脉冲组（甲-2）的偏移量缓增至 0.043，与弹性类事件长期缓降的预测一致（阻尼组甲-3 实为 $1.5\times10^{-6}$）')

rep(S140,
    r'激发质心跨六十层后环境无残留，接力的事件链在数值上不留痕。',
    r'宽脉冲组质心跨六十层后环境仅有小残留（$D_{env}=0.043$、$\mathcal V\approx0.979$），阻尼组质心不跨层，接力的事件链在数值上不留痕。')

rep(S140,
    r'| 阻尼组环境偏移量 | 弹性类事件长期缓降 | 缓增至 $0.043$，仅定性层级 | 定性相容 |',
    r'| 宽脉冲组环境偏移量 | 弹性类事件长期缓降 | 缓增至 $0.043$，仅定性层级 | 定性相容 |')

rep(S142, r'\approx 38.44', r'\approx 38.45')

rep(S143,
    r"k'=\gamma(k-\beta\omega/c^2)",
    r"k'=\gamma(k-\beta\omega/c)")
print('---- 正文完成 ----')

# ==================== 修订记录 ====================
append_rec(r'修订记录/相位的非定域纠缠：速率分离、纤维紧致性与整体非平凡的几何解释-修订记录.md',
    [r'相位的非定域纠缠：速率分离、纤维紧致性与整体非平凡的几何解释', r'论文初稿/相位的非定域纠缠：速率分离、纤维紧致性与整体非平凡的几何解释'],
    N.join([
    r'- **2026-11-19 数学审查订正：方程 (II) 满周阶跃系数**（触发：全库逐篇数学审查，按 $\hbar\omega_P=E_P=\hbar/t_P$ 复算）',
    r'    - §2 方程 (II) 原写 $\frac{dz}{dt}=2\pi c\,\delta(\arg\psi)$：由 $\omega_P=1/t_P$ 与周期 $\delta$ 梳，一个满周积分给 $\Delta z=2\pi c/\omega_P=2\pi l_P$，与同段「阶跃一个普朗克长度 $l_P$」及 §4.1 升角 $\tan\alpha=l_P/2\pi$ 差 $2\pi$ 倍。就地改系数为 $c$（$c\,t_P=l_P$）',
    r'']))

append_rec(r'修订记录/碰撞接力：元相子时空的微观因果引擎-修订记录.md',
    [r'碰撞接力：元相子时空的微观因果引擎', r'论文初稿/碰撞接力：元相子时空的微观因果引擎'],
    N.join([
    r'- **2026-11-19 数学审查订正：环境偏移量与跨层数的协议错归属**（触发：全库逐篇数学审查，核对第 1310 号同源注记结果表）',
    r'    - §6 与验证表原把「偏移量缓增至 0.043」「跨六十层」归给阻尼组：注记 `注记-相互作用分层判据的最小验证` 结果表显示 $D_{env}$ 末值 0.0433 属甲-2 宽脉冲组（占据 499→438，61 层），阻尼组甲-3 实为 $1.5\times10^{-6}$（占据 499→499，不跨层）。就地改为宽脉冲组，并修正「环境无残留」为「小残留」（$D_{env}=0.043$、$\mathcal V\approx0.979$）；「阻尼本身不退相干」核心结论不变',
    r'']))

append_rec(r'修订记录/离散镶嵌：元相子潜无穷增长与空间膨胀的微观机制-修订记录.md',
    [r'离散镶嵌：元相子潜无穷增长与空间膨胀的微观机制', r'论文初稿/离散镶嵌：元相子潜无穷增长与空间膨胀的微观机制'],
    N.join([
    r'- **2026-11-19 数学审查订正：深度值末位舍入**（触发：全库逐篇数学审查，按 $\ln[1/(2.0\times10^{-17})]$ 复算）',
    r'    - §9 原写 $\mathcal D_v\approx38.44$：$17\ln10-\ln2=38.45079940$，按两位小数为 $38.45$。就地更正末位；深度比 $139.15/38.45=3.620$ 与原文 $3.62$ 一致，主干结论不变',
    r'']))

append_rec(r'修订记录/等效原理与广义协变性的几何归结：元相子框架下的推导、实验约束与判否边界-修订记录.md',
    [r'等效原理与广义协变性的几何归结：元相子框架下的推导、实验约束与判否边界', r'论文初稿/等效原理与广义协变性的几何归结：元相子框架下的推导、实验约束与判否边界'],
    N.join([
    r'- **2026-11-19 数学审查订正：boost 波数变换系数**（触发：全库逐篇数学审查，量纲核对）',
    r'    - §4.5 LI2 原写 $k\'=\gamma(k-\beta\omega/c^2)$（$\beta=v/c$）：该项量纲 $T L^{-2}$ 与 $[k]=L^{-1}$ 不符；四波矢变换给 $k\'=\gamma(k-\beta\omega/c)=\gamma(k-v\omega/c^2)$。就地改分母 $c^2$ 为 $c$；同句 $\omega\'=\gamma(\omega-\beta ck)$ 本就正确，LI2 判据结论不受影响',
    r'']))

print('==== ALL DONE ====')
