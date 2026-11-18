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

def newfile(rel, content):
    p = os.path.join(ROOT, rel)
    if os.path.exists(p):
        if open(p, encoding='utf-8', newline='').read() == content:
            print('SKIP(exists)', rel.split('/')[-1][:20]); return
        raise AssertionError(('content differs', rel))
    open(p, 'w', encoding='utf-8', newline='').write(content)
    print('NEW', rel.split('/')[-1][:20])

def add_pointer(rel, recname):
    p = os.path.join(ROOT, rel)
    s = open(p, encoding='utf-8', newline='').read()
    line = '> 修订记录：[[%s]]' % recname
    if line in s:
        print('SKIP(pointer)', rel.split('/')[-1][:20]); return
    lines = s.split(N)
    for i, l in enumerate(lines):
        if l.startswith('# '):
            lines[i+1:i+1] = ['', line]; break
    else:
        raise AssertionError(('no title', rel))
    open(p, 'w', encoding='utf-8', newline='').write(N.join(lines))
    print('PTR', rel.split('/')[-1][:20])

S184 = r'论文初稿/量子场论的物侧基础：从份额守恒到产生湮灭、交换统计、相互作用与重整化.md'
S185 = r'论文初稿/量子引力的记录场路线：法线场涌现、绝对标度锁定与史瓦西对齐.md'
S190 = r'论文初稿/黑洞奇点与晶格损坏：饱和封顶、满偏渐近与结构序稳健性.md'
S191 = r'论文初稿/黑洞强场判别的适用域：有效描述、口径纪律与观测对照.md'
S195 = r'论文初稿/齐雷尔森界的体系内来源：单位相量结构、象限对齐与信息因果性判据.md'

# ==================== 184：抑制因子倒数写反 ====================
rep(S184,
    r'维度 6 算子在粗粒化流下按 $(\Lambda/E)^2$ 抑制因子衰减',
    r'维度 6 算子在粗粒化流下按 $(E/\Lambda)^2$ 抑制因子衰减（2026-11-19 数学审查订正：原式 $(\Lambda/E)^2$ 在 $E\ll\Lambda$ 时发散，与「衰减」「低能精确洛伦兹」相反）')

# ==================== 185：弱场约定 h_00 符号 ====================
rep(S185,
    r'因子 2 来自 $h_{00} = 2\Phi/c^2$ 的标准弱场约定',
    r'因子 2 来自 $h_{00} = -2\Phi/c^2$ 的标准弱场约定（2026-11-19 数学审查订正：本文 $\Phi=-c^2\theta<0$ 而 $h_{00}=r_s/r>0$，原式反号）')

# ==================== 190：源项导数阶标注 ====================
rep(S190,
    r'源项二阶导 $2s_0\theta \ge 0$',
    r'源项一阶导 $2s_0\theta \ge 0$（二阶导为常数 $2s_0>0$，2026-11-19 数学审查订正）')

# ==================== 191：精确势曲率对比数值 ====================
rep(S191,
    r"精确势降为 $h[V''(0) - V''(3.19)] = 0.92h$",
    r"精确势降为 $h[V''(0) - V''(3.19)] \approx 1.34h$（$V_{\rm ex}''(0)=1$、$V_{\rm ex}''(3.19)\approx-0.344$，2026-11-19 数学审查订正）")

# ==================== 195：通道核代入与 CHSH 值 ====================
rep(S195,
    r'上给 $E = (V/\sqrt2)(+,+,+,-)$，即参数',
    r'上给 $E_{00}=E_{01}=1/\sqrt2$、$E_{10}=V/\sqrt2$、$E_{11}=-V/\sqrt2$（2026-11-19 数学审查订正：原式 $(V/\sqrt2)(+,+,+,-)$ 漏掉 $\alpha=0$ 时的 $\cos\alpha$ 项），即')

rep(S195,
    r'$$\varepsilon = V/\sqrt2, \qquad S_{\mathrm{CHSH}} = 4\varepsilon$$',
    r'$$S_{\mathrm{CHSH}} = E_{00}+E_{01}+E_{10}-E_{11} = \sqrt2(1+V)$$')

rep(S195,
    r'的各向同性族[4]。模型可达的范围由相量模的上限 $\vert z\vert \le 1$ 给出（锐锁定取等号），即 $\varepsilon \le 1/\sqrt2$，对应完美锁 $V = 1$；上界本身是命题 1 的结论。',
    r'的各向异性族[4]。模型可达的范围由相量模的上限 $\vert z\vert \le 1$ 给出（锐锁定取等号），即 $V\le1$；$V=1$ 给 $S=2\sqrt2$ 即命题 1 的上界，$V\to0$ 给 $S\to\sqrt2$ 与前一文命题 5 一致。')
print('---- 正文完成 ----')

# ==================== 修订记录 ====================
append_rec(r'修订记录/量子场论的物侧基础：从份额守恒到产生湮灭、交换统计、相互作用与重整化-修订记录.md',
    [r'量子场论的物侧基础：从份额守恒到产生湮灭、交换统计、相互作用与重整化', r'论文初稿/量子场论的物侧基础：从份额守恒到产生湮灭、交换统计、相互作用与重整化'],
    N.join([
    r'- **2026-11-19 数学审查订正：维度 6 算子抑制因子倒数**（触发：全库逐篇数学审查，EFT 标度复算）',
    r'    - §6.3 定理 6.3 证明原写「按 $(\Lambda/E)^2$ 抑制因子衰减」：维度 $d=6$ 不可关算子相对贡献 $\sim c_6(E/\Lambda)^2$，$E\ll\Lambda$ 时趋零才得低能精确洛伦兹；原式 $(\Lambda/E)^2$ 发散，且与同定理第 400 行及 §7 表格的 $(E/E_P)^2$ 冲突。就地更正为 $(E/\Lambda)^2$',
    r'']))

newfile(r'修订记录/量子引力的记录场路线：法线场涌现、绝对标度锁定与史瓦西对齐-修订记录.md',
    N.join([
    r'# 量子引力的记录场路线：法线场涌现、绝对标度锁定与史瓦西对齐 修订记录',
    r'',
    r'> 来源：[[量子引力的记录场路线：法线场涌现、绝对标度锁定与史瓦西对齐]]',
    r'',
    r'- **2026-11-19 数学审查订正：弱场约定 $h_{00}$ 符号**（触发：全库逐篇数学审查，按本文倾角定义复算）',
    r'    - §6.5 原写「因子 2 来自 $h_{00}=2\Phi/c^2$ 的标准弱场约定」：本文定义 $\Phi=-c^2\theta$ 且 $\theta=Gm/(c^2r)>0$，故 $\Phi<0$；同文 $h_{00}=r_s/r=2Gm/(c^2r)>0$，二者关系为 $h_{00}=-2\Phi/c^2$。原式与 §4/§6.3 三条定义全部反号。就地更正；数值链（$r_s$、$\theta(r_s)=1/2$、$h_{00}=r_s/r$）不受影响',
    r'']))
add_pointer(S185, '量子引力的记录场路线：法线场涌现、绝对标度锁定与史瓦西对齐-修订记录')

append_rec(r'修订记录/黑洞奇点与晶格损坏：饱和封顶、满偏渐近与结构序稳健性-修订记录.md',
    [r'黑洞奇点与晶格损坏：饱和封顶、满偏渐近与结构序稳健性', r'论文初稿/黑洞奇点与晶格损坏：饱和封顶、满偏渐近与结构序稳健性'],
    N.join([
    r'- **2026-11-19 数学审查订正：饱和源导数阶标注**（触发：全库逐篇数学审查，逐阶求导复算）',
    r"    - §3.4 原写「源项二阶导 $2s_0\theta\ge0$」：去饱和支源项 $S(\theta)=s_0\theta^2-s_0$，一阶导 $S\'=2s_0\theta$、二阶导 $S\'\'=2s_0$（常数）。$2s_0\theta$ 是一阶导而非二阶导。就地更正标注；上凸与稳定结论本身正确（$S\'\'>0$、$\theta_0\ge0$ 时 $S\'\ge0$）",
    r'']))

append_rec(r'修订记录/黑洞强场判别的适用域：有效描述、口径纪律与观测对照-修订记录.md',
    [r'黑洞强场判别的适用域：有效描述、口径纪律与观测对照', r'论文初稿/黑洞强场判别的适用域：有效描述、口径纪律与观测对照'],
    N.join([
    r'- **2026-11-19 数学审查订正：精确势曲率对比数值**（触发：全库逐篇数学审查，按本文归一势逐点复算）',
    r"    - §3.2 原写 $h[V\'\'(0)-V\'\'(3.19)]=0.92h$：由本文归一势 $V_{\rm ex}=(3-\cos\sqrt2\theta-2\cos(\theta/\sqrt2))/3$ 得 $V_{\rm ex}\'\'=(2\cos\sqrt2\theta+\cos(\theta/\sqrt2))/3$，$V\'\'(0)=1$、$V\'\'(3.19002)\approx-0.344$，对比为 $1.34h$（相对 $2h$ 降约 33%，非 54%）。就地更正；$\mu_{\min}$ 符号由完整 Hessian 谱决定，定性结论不变",
    r'']))

append_rec(r'修订记录/齐雷尔森界的体系内来源：单位相量结构、象限对齐与信息因果性判据-修订记录.md',
    [r'齐雷尔森界的体系内来源：单位相量结构、象限对齐与信息因果性判据', r'论文初稿/齐雷尔森界的体系内来源：单位相量结构、象限对齐与信息因果性判据'],
    N.join([
    r'- **2026-11-19 数学审查订正：路径甲通道核代入与 CHSH 值**（触发：全库逐篇数学审查，按本文通道核逐档代入）',
    r'    - §2 原写标准选角给 $E=(V/\sqrt2)(+,+,+,-)$、$\varepsilon=V/\sqrt2$、$S=4\varepsilon$：把 $(0,\pi/2)$、$(\pi/4,-\pi/4)$ 代入 $E=\cos\alpha\cos\beta+V\sin\alpha\sin\beta$ 得 $E_{00}=E_{01}=1/\sqrt2$、$E_{10}=V/\sqrt2$、$E_{11}=-V/\sqrt2$，故 $S=\sqrt2(1+V)$（$V=1$ 给 $2\sqrt2$、$V\to0$ 给 $\sqrt2$）。原式漏 $\alpha=0$ 时的 $\cos\alpha$ 项，且 $V\to0$ 给 $S\to0$ 的旧结论已被本文 §8 否定。就地更正关联矩阵、CHSH 式与「各向同性族」为「各向异性族」；§7 文献各向同性参数路线不动，命题 1 上界结论不变',
    r'']))

print('==== ALL DONE ====')
