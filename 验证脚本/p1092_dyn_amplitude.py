#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""p1092_dyn_amplitude.py：跨帧动态协变的振幅约定（判据 K1 至 K4，第 1092 号）

背景与理论期望（先立判据，后写实现）：

第 885 号的静态恒等式用的是一维泊松 −θ'' = 4πκT00 与尘系源 T00^dust = γ²T00。
其代数内容为：把 θ0(ξ) 换成 θ0(γx) 后，拉普拉斯恰好带出 γ²，与源的 γ² 对上。
第 1077 号证明该对合在三维失效，失效项为 −(γ²−1)∂⊥²θ0。

本轮问的是另一件事：换到动态方程 □θ ≡ ∂t²θ − ∇²θ = 4πκT00 时，
收缩像该带多大的振幅系数 A？

推导（先算清楚再写代码）：
  设 θ_img(x,t) = A·θ0(γ(x−vt), y, z)，θ0 为静止解，满足 ∇'²θ0 = −4πκT00^rest。
  ∂t²θ_img = Aγ²v²∂ξ²θ0
  ∇²θ_img = A[γ²∂ξ²θ0 + ∂⊥²θ0]
  □θ_img = A[γ²v²∂ξ²θ0 − γ²∂ξ²θ0 − ∂⊥²θ0]
         = A[−γ²(1−v²)∂ξ²θ0 − ∂⊥²θ0]
         = −A(∂ξ²+∂⊥²)θ0            （用 γ²(1−v²)=1）
         = A·4πκT00^rest
  而方程右端要求 4πκT00^dust = 4πκγ²T00^rest。
  故 A = γ² 才使动态方程精确成立；A = 1 留下 4πκ(1−γ²)T00^rest 的残差。

要点：这个 γ² 与维度无关，只与「静态方程还是动态方程」有关。
一维静态恰好 A=1 成立（第 885 号），是维度巧合；动态情形一维也需要 γ²。

判据组：
  K1  一维静态回归：A=1，残差相对值 < 1e-12（复现第 885 号）
  K2  三维静态失效：A=1，残差应等于 −(γ²−1)∂⊥²θ0，相对差 < 1e-12（复现第 1077 号）
  K3  动态振幅：A=γ²，□θ_img − 4πκT00^dust 相对残差 < 1e-12（主判据）
  K4  恒真对照（改掉就 FAIL）：同一构型取 A=1，残差应显著非零且等于 4πκ(1−γ²)T00^rest，
      相对差 < 1e-12。若 K4 也判「零」，说明判据量对振幅不敏感，K3 无判据力。
  K5  一维动态：一维下 A=γ² 仍精确、A=1 仍失败，验证 γ² 与维度无关（报告级）

约定：c=1、格距 1、κ 取 1 并在两端同时约去（判据只涉恒等式，不涉绝对值）。
"""

import numpy as np

KAPPA = 1.0
FOUR_PI_K = 4.0 * np.pi * KAPPA


def theta0(xi, y, z, sigma):
    """静止解候选：Gaussian。其对应源由 T00^rest ≡ −∇'²θ0/(4πκ) 定义。"""
    return np.exp(-(xi ** 2 + y ** 2 + z ** 2) / (2.0 * sigma ** 2))


def d2_theta0(xi, y, z, sigma):
    """返回 (∂ξ²θ0, ∂y²θ0, ∂z²θ0)，解析式。"""
    s2 = sigma ** 2
    u = np.exp(-(xi ** 2 + y ** 2 + z ** 2) / (2.0 * s2))
    d_xi = (xi ** 2 / s2 ** 2 - 1.0 / s2) * u
    d_y = (y ** 2 / s2 ** 2 - 1.0 / s2) * u
    d_z = (z ** 2 / s2 ** 2 - 1.0 / s2) * u
    return d_xi, d_y, d_z


def grid(N, L):
    g = (np.arange(N) - N // 2) * (L / N)
    return np.meshgrid(g, g, g, indexing='ij')


def rel(a, b):
    den = np.max(np.abs(b))
    return np.max(np.abs(a - b)) / den if den > 0 else np.max(np.abs(a - b))


def make_case(v, sigma, N=200, L=24.0):
    gamma = 1.0 / np.sqrt(1.0 - v * v)
    X, Y, Z = grid(N, L)
    xi = gamma * X            # 源静止系坐标
    d_xi, d_y, d_z = d2_theta0(xi, Y, Z, sigma)
    t00_rest = -(d_xi + d_y + d_z) / FOUR_PI_K        # 静止系源
    t00_dust = gamma ** 2 * t00_rest                   # 尘系源（γ² 与收缩）
    return gamma, xi, Y, Z, d_xi, d_y, d_z, t00_rest, t00_dust, X


def k1_1d_static(v, sigma, N=400, L=24.0):
    """一维静态：A=1 应精确。只保留 ξ 方向二阶导（一维无横向项）。"""
    gamma = 1.0 / np.sqrt(1.0 - v * v)
    g = (np.arange(N) - N // 2) * (L / N)
    xi = gamma * g
    d_xi = (xi ** 2 / sigma ** 4 - 1.0 / sigma ** 2) * np.exp(-xi ** 2 / (2 * sigma ** 2))
    t00_rest = -d_xi / FOUR_PI_K
    t00_dust = gamma ** 2 * t00_rest
    # 一维静态：∇²θ_img = γ²∂ξ²θ0；应有 = −4πκ T00^dust
    lhs = gamma ** 2 * d_xi
    rhs = -FOUR_PI_K * t00_dust
    return rel(lhs, rhs)


def main():
    vs = [0.1, 0.2, 0.3, 0.4, 0.6]
    sigmas = [1.0, 2.0, 4.0]
    print('=== 第 1092 号：跨帧动态协变的振幅约定 ===\n')

    # K1 一维静态回归
    print('K1 一维静态回归（A=1，预期精确）')
    worst = 0.0
    for v in vs:
        row = []
        for s in sigmas:
            r = k1_1d_static(v, s)
            row.append(r)
            worst = max(worst, r)
        print('  v=%.2f  σ=%s  相对残差 %s' % (v, sigmas, ['%.2e' % x for x in row]))
    print('  K1 最差 %.3e  %s\n' % (worst, 'PASS' if worst < 1e-12 else 'FAIL'))
    # K2 三维静态失效（复现 1077）
    print('K2 三维静态（A=1，残差应等于 −(γ²−1)∂⊥²θ0）')
    worst2 = 0.0
    for v in vs:
        for s in sigmas:
            gamma, xi, Y, Z, d_xi, d_y, d_z, t00_rest, t00_dust, X = make_case(v, s)
            # ∇²θ_img（A=1）
            lap = gamma ** 2 * d_xi + d_y + d_z
            resid = lap + FOUR_PI_K * t00_dust           # 应为 −(γ²−1)∂⊥²θ0
            pred = -(gamma ** 2 - 1.0) * (d_y + d_z)
            worst2 = max(worst2, rel(resid, pred))
        print('  v=%.2f  三档 σ 已扫' % v)
    print('  K2 最差 %.3e  %s\n' % (worst2, 'PASS' if worst2 < 1e-12 else 'FAIL'))

    # K3 动态振幅 A=γ²（主判据）
    print('K3 动态（A=γ²，□θ_img 应精确等于 4πκT00^dust）')
    worst3 = 0.0
    for v in vs:
        for s in sigmas:
            gamma, xi, Y, Z, d_xi, d_y, d_z, t00_rest, t00_dust, X = make_case(v, s)
            A = gamma ** 2
            d2t = A * gamma ** 2 * v ** 2 * d_xi          # ∂t²θ_img
            lap = A * (gamma ** 2 * d_xi + d_y + d_z)     # ∇²θ_img
            box = d2t - lap                                # □θ_img
            target = FOUR_PI_K * t00_dust
            worst3 = max(worst3, rel(box, target))
        print('  v=%.2f  三档 σ 已扫' % v)
    print('  K3 最差 %.3e  %s\n' % (worst3, 'PASS' if worst3 < 1e-12 else 'FAIL'))

    # K4 恒真对照：A=1 应显著失败，且残差等于 4πκ(1−γ²)T00^rest
    print('K4 恒真对照（A=1，应显著非零且与预言相符）')
    worst4 = 0.0
    amp4 = []
    for v in vs:
        gamma, xi, Y, Z, d_xi, d_y, d_z, t00_rest, t00_dust, X = make_case(v, sigmas[1])
        A = 1.0
        d2t = A * gamma ** 2 * v ** 2 * d_xi
        lap = A * (gamma ** 2 * d_xi + d_y + d_z)
        box = d2t - lap
        target = FOUR_PI_K * t00_dust
        resid = box - target
        pred = FOUR_PI_K * (1.0 - gamma ** 2) * t00_rest
        worst4 = max(worst4, rel(resid, pred))
        amp4.append(np.max(np.abs(resid)) / np.max(np.abs(target)))
        print('  v=%.2f  残差/目标 = %.4f' % (v, amp4[-1]))
    print('  K4 与预言相符度最差 %.3e  %s' % (worst4, 'PASS' if worst4 < 1e-12 else 'FAIL'))
    print('  K4 判据力：残差与目标同量级（比值 %.3f 至 %.3f），非零可判\n'
          % (min(amp4), max(amp4)))

    # K5 一维动态（报告级）
    print('K5 一维动态（A=γ² 应精确，A=1 应失败——验证 γ² 与维度无关）')
    for v in [0.3, 0.6]:
        gamma = 1.0 / np.sqrt(1.0 - v * v)
        N, L = 400, 24.0
        g = (np.arange(N) - N // 2) * (L / N)
        xi = gamma * g
        d_xi = (xi ** 2 / 2.0 ** 4 - 1.0 / 2.0 ** 2) * np.exp(-xi ** 2 / (2 * 2.0 ** 2))
        t00_rest = -d_xi / FOUR_PI_K
        t00_dust = gamma ** 2 * t00_rest
        for A, tag in ((gamma ** 2, 'A=γ²'), (1.0, 'A=1 ')):
            d2t = A * gamma ** 2 * v ** 2 * d_xi
            lap = A * gamma ** 2 * d_xi
            box = d2t - lap
            r = rel(box, FOUR_PI_K * t00_dust)
            print('  v=%.2f %s 相对残差 %.3e' % (v, tag, r))

    print('\n=== 结论 ===')
    ok = worst < 1e-12 and worst2 < 1e-12 and worst3 < 1e-12 and worst4 < 1e-12
    print('K1 至 K4 全部通过：%s' % ok)
    print('主结论：动态方程下收缩像须乘 A=γ²；A=1 在一维静态成立（885）是维度巧合，')
    print('        三维静态失效（1077）、一维三维的动态都要求 γ²。')

    make_figure(vs, sigmas)


def make_figure(vs, sigmas):
    """图：A=1 与 A=γ² 的动态相对残差，及三维静态失效项的量级。"""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception as exc:      # 缺 matplotlib 时不阻断判据
        print('（未出图：%s）' % exc)
        return

    vv = np.linspace(0.05, 0.8, 16)
    r_A1, r_Ag2, r_static = [], [], []
    for v in vv:
        gamma = 1.0 / np.sqrt(1.0 - v * v)
        N, L = 200, 24.0
        X, Y, Z = grid(N, L)
        xi = gamma * X
        d_xi, d_y, d_z = d2_theta0(xi, Y, Z, 2.0)
        t00_rest = -(d_xi + d_y + d_z) / FOUR_PI_K
        t00_dust = gamma ** 2 * t00_rest
        target = FOUR_PI_K * t00_dust

        def dyn(A):
            return rel(A * gamma ** 2 * v ** 2 * d_xi - A * (gamma ** 2 * d_xi + d_y + d_z),
                       target)

        r_A1.append(dyn(1.0))
        r_Ag2.append(dyn(gamma ** 2))
        lap = gamma ** 2 * d_xi + d_y + d_z
        r_static.append(rel(lap + target, np.zeros_like(lap)) / np.max(np.abs(target)))

    fig, ax = plt.subplots(1, 2, figsize=(10, 4.0))
    ax[0].plot(vv, r_A1, 'o-', label=r'$A=1$')
    ax[0].plot(vv, r_Ag2, 's-', label=r'$A=\gamma^2$')
    ax[0].plot(vv, vv ** 2, 'k--', lw=1, label=r'$v^2$')
    ax[0].set_yscale('log')
    ax[0].set_xlabel('v'); ax[0].set_ylabel('相对残差')
    ax[0].set_title('动态方程：振幅取 1 与取 ' + r'$\gamma^2$')
    ax[0].legend(); ax[0].grid(alpha=.3)

    ax[1].plot(vv, r_static, '^-')
    ax[1].set_yscale('log')
    ax[1].set_xlabel('v'); ax[1].set_ylabel(r'$|\nabla^2\theta_{\rm img}+4\pi\kappa T_{00}^{\rm dust}|/{\rm max}$')
    ax[1].set_title(r'三维静态：与 $v^2$ 同阶的失效')
    ax[1].grid(alpha=.3)

    fig.tight_layout()
    out = 'images/p1092_dyn_amplitude.png'
    fig.savefig(out, dpi=140)
    print('图已出：%s' % out)


if __name__ == '__main__':
    main()
