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

S155 = r'论文初稿/节拍、频率与相位：旋转角与相位的语义定位.md'
S159 = r'论文初稿/视界的光锥兼容性：闭合面判据、真空完成判决与停滞律收束.md'
S160 = r'论文初稿/记录机制：碰撞即写入的算符形式、三维缺陷读数与弦的分层.md'
S162 = r'论文初稿/论元相子的螺旋阶梯几何：法线的离散跃迁与时空二象性的数学根基.md'

# ==================== 155 ====================
rep(S155,
    r'与元相子相位速率 $\omega_P$ 相差 $m_P/m_e \approx 2.4\times10^{22}$ 倍',
    r'与元相子相位速率 $\omega_P$ 相差 $2\pi\,m_P/m_e \approx 1.5\times10^{23}$ 倍')
print('---- 155/159/160/162 ----')
# ==================== 159 ====================
rep(S159, r'$r_h = 10.285$ 对 $10.29$（偏差 $0.005\%$）', r'$r_h = 10.285$ 对 $10.29$（相对偏差 $0.05\%$）')

# ==================== 160 ====================
rep(S160,
    r'$\eta = 1$ 时约 $2.5\times10^{13}$',
    r'$\eta = 10^{-6}$ 时约 $2.5\times10^{13}$')

# ==================== 162 ====================
rep(S162,
    r'K = -\frac{c^2}{\omega^2} \cdot \frac{1}{(1 + r^2)^2}',
    r'K = -\frac{(c/\omega)^2}{[r^2+(c/\omega)^2]^2}')

rep(S162,
    r'其豪斯多夫维数为3。需要强调的是，这一3维结构是实心螺旋体（$D^2 \times \mathbb{R}$）的豪斯多夫维数，不同于其边界曲面（标准螺旋面 $S^1 \times \mathbb{R}$）的维数。',
    r'式 (10a) 是 $(\tau,r)$ 两参数映射，其像实为二维螺旋面、豪斯多夫维数为 2（2026-11-19 数学审查订正）；三维的是几何载体 $D^2\times\mathbb R$ 而非该映射的像。载体与其边界曲面（$S^1\times\mathbb R$，维数 2）的区分见形式化稿 §4.3。')

rep(S162,
    r'在沿法线方向推进后累积为一个实心三维螺旋体，其豪斯多夫维数为3。',
    r'在沿法线方向推进后累积为二维螺旋面（载体 $D^2\times\mathbb R$ 为三维，但式 (10a) 的像维数为 2，2026-11-19 订正）。')

rep(S162,
    r'该螺旋体是 $D^2 \times \mathbb{R}$ 上的直纹参数化的像，其维数为 $\dim(D^2) + \dim(\mathbb{R}) = 2 + 1 = 3$。',
    r'点集 $D^2 \times \mathbb{R}$ 的维数为 $\dim(D^2) + \dim(\mathbb{R}) = 2 + 1 = 3$，但式 (10a) 两参数映射的像是二维螺旋面，二者不可等同（2026-11-19 订正）。')

rep(S162,
    r'当 $\Delta T \to \infty$ 时，阶梯函数在 $L^1$ 范数下收敛于线性函数 $Z = cT$。得证。',
    r'差值为有界周期函数 $|Z_{\rm 粒}-cT|<l_P$、相对误差趋零；$L^1$ 收敛须在 $\tau=t_P\to0$ 的模型族中、固定于有界区间上成立（2026-11-19 数学审查订正）。得证。')

rep(S162,
    r'（在 $\hat{\mathbb{C}}$、$\mathbb{C}$、$\mathbb{H}$ 三者中排除前二者）',
    r'（在 $\hat{\mathbb{C}}$、$\mathbb{C}$、$\mathbb{H}$ 三者中排除第一与第三）')
print('---- 正文完成 ----')

# ==================== 修订记录 ====================
append_rec(r'修订记录/节拍、频率与相位：旋转角与相位的语义定位-修订记录.md',
    [r'节拍、频率与相位：旋转角与相位的语义定位', r'论文初稿/节拍、频率与相位：旋转角与相位的语义定位'],
    N.join([
    r'- **2026-11-19 数学审查订正：$\omega_P$ 与 $E/\hbar$ 比值漏 $2\pi$**（触发：全库逐篇数学审查，按本文 $\omega_P=2\pi/t_P$ 复算）',
    r'    - 摘要与 §5「2026-10-14 修正」原写两者相差 $m_P/m_e\approx2.4\times10^{22}$：$m_P/m_e$ 对应普通频率 $1/t_P$ 的比值；按本文角频率 $\omega_P=2\pi/t_P$ 应为 $\omega_P/\omega_0=2\pi\,m_P/m_e=1.50\times10^{23}$。就地更正两处；定性结论（速率悬殊）不变',
    r'']))

append_rec(r'修订记录/视界的光锥兼容性：闭合面判据、真空完成判决与停滞律收束-修订记录.md',
    [r'视界的光锥兼容性：闭合面判据、真空完成判决与停滞律收束', r'论文初稿/视界的光锥兼容性：闭合面判据、真空完成判决与停滞律收束'],
    N.join([
    r'- **2026-11-19 数学审查订正：视界半径偏差口径**（触发：全库逐篇数学审查，复算 $|10.29-10.285|/10.285$）',
    r'    - §2.2 双锚读数原写 $r_h=10.285$ 对 $10.29$ 偏差 $0.005\%$：绝对差 $0.005$ 除以其一得 $0.0486\%\approx0.05\%$，原值是把绝对差直接附百分号。就地更正为 $0.05\%$；同句 $q/Q$ 偏差 $0.7\%$ 复算正确',
    r'']))

append_rec(r'修订记录/记录机制：碰撞即写入的算符形式、三维缺陷读数与弦的分层-修订记录.md',
    [r'记录机制：碰撞即写入的算符形式、三维缺陷读数与弦的分层', r'论文初稿/记录机制：碰撞即写入的算符形式、三维缺陷读数与弦的分层'],
    N.join([
    r'- **2026-11-19 数学审查订正：登记效率档位标注**（触发：全库逐篇数学审查，按 $N=(S/\eta)^2$ 反解）',
    r'    - §8.1 原写「$\eta=10^{-2}$ 时 $2.5\times10^5$、$\eta=1$ 时 $2.5\times10^{13}$」：由第一档反解 $S=5$，则 $\eta=1$ 应给 $N=25$；$2.5\times10^{13}$ 对应 $\eta=10^{-6}$。源注记 J5 与脚本 J5 均记两档为 $10^{-2}$ 与 $10^{-6}$。就地更正第二档标注为 $\eta=10^{-6}$',
    r'']))

newfile(r'修订记录/论元相子的螺旋阶梯几何：法线的离散跃迁与时空二象性的数学根基-修订记录.md',
    N.join([
    r'# 论元相子的螺旋阶梯几何：法线的离散跃迁与时空二象性的数学根基 修订记录',
    r'',
    r'> 来源：[[论元相子的螺旋阶梯几何：法线的离散跃迁与时空二象性的数学根基]]',
    r'',
    r'- **2026-11-19 数学审查订正：曲率归一、参数化像维数、$L^1$ 收敛与单值化排除项**（触发：全库逐篇数学审查，与同系列形式化稿交叉核对）',
    r'    - §5.3 曲率式原写 $K=-(c/\omega)^2/(1+r^2)^2$，分子保留 $a=c/\omega$、分母却把 $a^2$ 换 1：一般式为 $K=-a^2/(u^2+a^2)^2$，就地改为 $-(c/\omega)^2/[r^2+(c/\omega)^2]^2$',
    r'    - §5.2/§5.3/§4.4 四处把式 (10a) 两参数映射的像称为「实心螺旋体、豪斯多夫维数 3」：两参数 Lipschitz 映射的像维数必 $\le2$，实为二维螺旋面；三维的是载体 $D^2\times\mathbb R$。就地更正（形式化稿 §4.3 已给正确判定）',
    r'    - §5.7 命题 5.1 原写 $\Delta T\to\infty$ 时阶梯函数在 $L^1$ 下收敛于线性函数：差值 $-l_P\{T/t_P\}$ 为有界周期函数、$L^1$ 距离发散；就地改为「差值一致有界、相对误差趋零，$L^1$ 收敛须在 $\tau\to0$ 模型族的固定区间上成立」',
    r'    - §5.3 特性六原写单值化定理三者中「排除前二者」：要得 $\mathbb C$ 应排除 $\hat{\mathbb C}$ 与 $\mathbb H$（第一与第三）。就地更正',
    r'']))

add_pointer(S162, '论元相子的螺旋阶梯几何：法线的离散跃迁与时空二象性的数学根基-修订记录')

print('==== ALL DONE ====')
