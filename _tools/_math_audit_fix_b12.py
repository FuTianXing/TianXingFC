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

S114 = r'论文初稿/满周升格两半的判据级结构：份额形状、升格权重与退相干.md'
S116 = r'论文初稿/爱因斯坦场方程的微观根基-补充材料：可复现代码.md'
S117 = r'论文初稿/爱因斯坦场方程的微观根基.md'
S118 = r'论文初稿/爱因斯坦场方程的微观根基：从碰撞写入法线场到连续时空几何.md'

# ==================== 正文 ====================
rep(S114,
    r'取 $\epsilon = 0.01$、$\sigma_x = 0.3$（格距单位）得 $L^\ast = 1.106$ 格距。该闭式在小档位（$D/\sigma_x$ 为 1 至 4）上与数值读数逐位吻合（偏差为零），且阈值两侧一致：$s_0 \le \epsilon$ 的档对应 $D \ge L^\ast$。',
    r'取 $\epsilon = 0.01$、$\sigma_x = 0.3$（格距单位）得 $L^\ast = 0.3\sqrt{8\ln100}=1.821$ 格距（原文 1.106 系代入错误，反推对应 $\epsilon\approx0.183$）。逐档与数值读数吻合的是 §2.1 的 $s_0(D)$ 解析式（偏差为零），且阈值两侧一致：$s_0 \le \epsilon$ 的档对应 $D \ge L^\ast$。')

rep(S116,
    r'$\omega\approx\lvert k\rvert(1-\frac{1}{24}\sum k_a^2l_P^2)$',
    r'$\omega\approx\lvert k\rvert(1-\frac{l_P^2}{24}\frac{\sum_a k_a^4}{\lvert k\rvert^2})$')

rep(S117,
    r'$\partial_i\partial_jh=2(1+3\lambda)\partial_i\partial_j\theta$',
    r'$\partial_i\partial_jh=2(3\lambda-1)\partial_i\partial_j\theta$')

rep(S118,
    r'静态弱场 $\mathcal{E}\approx\rho c^2$',
    r'静态弱场 $\mathcal{E}\approx\rho$（质量密度口径；原式 $\mathcal{E}\approx\rho c^2$ 代入 $/c^2$ 记录方程会给 $8\pi G\rho$、与并列目标 $8\pi G\rho/c^2$ 差 $c^2$，2026-11-19 数学审查订正）')
print('---- 正文完成 ----')

# ==================== 修订记录 ====================
append_rec(r'修订记录/满周升格两半的判据级结构：份额形状、升格权重与退相干-修订记录.md',
    [r'满周升格两半的判据级结构：份额形状、升格权重与退相干', r'论文初稿/满周升格两半的判据级结构：份额形状、升格权重与退相干'],
    N.join([
    r'- **2026-11-19 数学审查订正：分离瓣阈值代入错误**（触发：全库逐篇数学审查，由 $s_0=\exp[-D^2/(8\sigma_x^2)]$ 复算）',
    r'    - §2.2 原写 $\epsilon=0.01,\sigma_x=0.3$ 给 $L^\ast=1.106$：由闭式 $L^\ast=\sigma_x\sqrt{8\ln(1/\epsilon)}$ 得 $0.3\sqrt{8\ln100}=1.8209$；$1.106$ 反推 $\epsilon\approx0.183$，与给定 $0.01$ 不符，且会把 $D/\sigma_x=4$ 误纳入 $s_0\le\epsilon$ 区。就地更正为 $1.821$，并把错置于此的「小档位逐位吻合」归还给 §2.1 的 $s_0(D)$ 解析式',
    r'']))

newfile(r'修订记录/爱因斯坦场方程的微观根基-补充材料：可复现代码-修订记录.md',
    N.join([
    r'# 爱因斯坦场方程的微观根基-补充材料：可复现代码 修订记录',
    r'',
    r'> 来源：[[爱因斯坦场方程的微观根基-补充材料：可复现代码]]',
    r'',
    r'- **2026-11-19 数学审查订正：色散展开张量结构**（触发：全库逐篇数学审查，按 $\omega=2\sqrt{\sum\sin^2(k_a/2)}$ 展开）',
    r'    - §2.2 原写 $\omega\approx|k|(1-\frac{1}{24}\sum k_a^2l_P^2)$，把四阶各向异性项当成二阶各向同性项：正确为 $\omega\approx|k|(1-\frac{l_P^2}{24}\frac{\sum_a k_a^4}{|k|^2})$。数值核验 $k=(0.2,0.2,0)$ 精确 $\omega=0.2823715$、修正式 $0.2823713$、原式 $0.2818999$；原式仅在沿坐标轴时成立。就地更正',
    r'']))

add_pointer(S116, '爱因斯坦场方程的微观根基-补充材料：可复现代码-修订记录')

newfile(r'修订记录/爱因斯坦场方程的微观根基-修订记录.md',
    N.join([
    r'# 爱因斯坦场方程的微观根基 修订记录',
    r'',
    r'> 来源：[[爱因斯坦场方程的微观根基]]',
    r'',
    r'- **2026-11-19 数学审查订正：一般 $\lambda$ 迹系数笔误**（触发：全库逐篇数学审查，按 $h=\eta^{\mu\nu}h_{\mu\nu}$ 复算）',
    r'    - 附录 C.1 原写 $\partial_i\partial_jh=2(1+3\lambda)\partial_i\partial_j\theta$，与同行残余 $(1-\lambda)$ 矛盾：由 $h_{00}=2\theta,h_{ij}=2\lambda\theta\delta_{ij}$ 及 $h=-h_{00}+h_{ii}$ 得 $h=2(3\lambda-1)\theta$。$\lambda=1$ 时正确值 $4$ 恰与正文「$4\partial_i\partial_j\theta$ 与 $\partial_i\partial_jh$ 相消」一致，原式给 $8$ 会摧毁源外里奇恒零。就地更正中间系数；最终 $R_{ij},R$ 本就正确',
    r'']))

add_pointer(S117, '爱因斯坦场方程的微观根基-修订记录')

append_rec(r'修订记录/爱因斯坦场方程的微观根基：从碰撞写入法线场到连续时空几何-修订记录.md',
    [r'爱因斯坦场方程的微观根基：从碰撞写入法线场到连续时空几何', r'论文初稿/爱因斯坦场方程的微观根基：从碰撞写入法线场到连续时空几何'],
    N.join([
    r'- **2026-11-19 数学审查订正：$\mathcal{E}$ 替换后的 $c^2$ 幂次**（触发：全库逐篇数学审查，核对 $G_{00}$ 推导）',
    r'    - §4.3 第三步原写记录方程 $\nabla^2\theta=-4\pi G\mathcal{E}/c^2$ 配「静态弱场 $\mathcal{E}\approx\rho c^2$」：代回得 $-2\nabla^2\theta=8\pi G\rho$，与同句目标 $G_{00}=8\pi G\rho/c^2$ 差 $c^2$。第 252 行粗粒化对象是质量密度 $\rho$、第 258 行 $R_{00}=4\pi G\rho/c^2$，全链唯一自洽口径为 $\mathcal{E}$ 按质量密度读。就地更正为 $\mathcal{E}\approx\rho$ 并注明；最终 $G_{\mu\nu}=8\pi GT_{\mu\nu}/c^4$ 与因子 2 来源不变',
    r'']))

print('==== ALL DONE ====')
