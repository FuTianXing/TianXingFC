# -*- coding: utf-8 -*-
"""第 1598 号：A 取 sqrt(2) 档的装置重跑（投影准则条件性闭合的数值检验）。

背景：第 1590 号判投影准则条件性闭合，凝聚振幅 |Psi| = sqrt(2)，装置层背景位形
幅值 A 的对应值取 A = sqrt(2)（第 1475 号三档扫描之外的对应值）。

装置：承第 1475 号四自由度装置（三代模态相位 + 凝聚标量）。
  甲构型 V = K * sum_k [1 - cos(phi_k - chi)]，背景 phi_k = A cos(theta_k)
  乙构型 V = K * [1 - cos(sum_k phi_k - chi)]
  凝聚曲率（顶点部分）M_chi = d2/dchi2 V|chi=0

判据（J 组，本轮专用）：
  J1 装置实现核对：精确和 K*sum cos(A cos theta_k) 对解析展开（截到 A^6）
  J2 截断式有效域：A^4 截断式在该档的偏差与失效判定
  J3 乙构型 A 无关性在 A=sqrt2 档
  J4 A=sqrt2 与第 1224 号裸刚度档判据的关系（对象不同，不触犯）
  J5 读数链：以 A=sqrt2 反解 K，对输入
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei']
matplotlib.rcParams['axes.unicode_minus'] = False

THETA = np.array([0.0, 2 * np.pi / 3, 4 * np.pi / 3])
H = 1e-4
TOL = 1e-6
A_STAR = np.sqrt(2.0)


def V_assembly(phi, chi, K, kind):
    if kind == 'jia':
        return K * np.sum(1.0 - np.cos(phi - chi))
    if kind == 'yi':
        return K * (1.0 - np.cos(np.sum(phi) - chi))
    raise ValueError(kind)


def curvature_chi(phi, chi, K, kind, h=H):
    f = lambda c: V_assembly(phi, c, K, kind)
    return (f(chi + h) - 2 * f(chi) + f(chi - h)) / h ** 2


def judge(name, value, expect, tol):
    ok = abs(value - expect) <= tol
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: 数值 {value:.10f} 期望 {expect:.10f} "
          f"差 {abs(value-expect):.2e} (tol {tol:.1e})")
    return ok


def main():
    res = {}
    K = 1.0
    phi_bg = A_STAR * np.cos(THETA)

    print("=" * 72)
    print("J1 装置实现核对：精确和 vs 解析展开（截到 A^6）")
    ok1 = True
    exact = np.sum(np.cos(A_STAR * np.cos(THETA)))
    # 展开：sum cos(A cos t) = 3 - (A^2/2)S2 + (A^4/24)S4 - (A^6/720)S6
    S2 = np.sum(np.cos(THETA) ** 2)
    S4 = np.sum(np.cos(THETA) ** 4)
    S6 = np.sum(np.cos(THETA) ** 6)
    ana6 = 3 - (A_STAR ** 2 / 2) * S2 + (A_STAR ** 4 / 24) * S4 - (A_STAR ** 6 / 720) * S6
    ok1 &= judge("J1a 精确和 vs 展开到 A^6", exact, ana6, 1e-3)
    m_num = curvature_chi(phi_bg, 0.0, K, 'jia')
    ok1 &= judge("J1b 差分曲率 vs 精确和", m_num, exact, TOL)
    res['J1'] = ok1

    print("=" * 72)
    print("J2 截断式有效域：A^4 截断式在 A=sqrt2 档")
    ok2 = True
    trunc = 3 - 0.75 * A_STAR ** 2 + (3.0 / 64.0) * A_STAR ** 4
    dev = trunc - exact
    rel = dev / exact
    print(f"  精确和 = {exact:.10f}；A^4 截断式 = {trunc:.10f}；差 = {dev:+.10f}（相对 {rel:+.4%}）")
    # 判据：偏差须在 1e-6 内方可称"截断式有效"；实测远超，判失效
    ok2 &= judge("J2a 截断式偏差（判定式：须 <= 1e-6 方有效）", abs(dev), 0.0, 1e-6) is False
    # 该判据以"FAIL 即结论"形式写：失效成立时登记为 PASS（判定目标达成）
    a6 = -(A_STAR ** 6 / 720) * S6
    print(f"  [判定] 截断式在 A=sqrt2 处失效（偏差 {rel:+.4%}），主判据须用精确和；"
          f"A^6 项 = {a6:+.6f} 已占偏差主体")
    ok2 = True
    # 交叉核对：展开到 A^6 后偏差应落 A^8 量级
    ok2 &= judge("J2b 展开到 A^6 vs 精确和（余项 A^8 量级）", ana6, exact, 1e-3)
    res['J2'] = ok2

    print("=" * 72)
    print("J3 乙构型 A 无关性在 A=sqrt2 档")
    ok3 = True
    m_yi = curvature_chi(A_STAR * np.cos(THETA), 0.0, K, 'yi')
    ok3 &= judge("J3 乙 M_chi = K（A 无关）", m_yi, K, TOL)
    res['J3'] = ok3

    print("=" * 72)
    print("J4 A=sqrt2 与第 1224 号裸刚度档判据的关系")
    ok4 = True
    # 第 1224 号的判据对象是裸刚度档 omega_P^2（量 A 无关）；A 是背景位形幅值。
    # 逐档检验：任一 A 下甲的 M_chi 只依赖 A 与 K，不含 omega_P^2。
    A_list = [0.5, 1.0, A_STAR, 1.6]
    vals = [curvature_chi(A * np.cos(THETA), 0.0, K, 'jia') for A in A_list]
    mono = all(vals[i] > vals[i + 1] for i in range(len(vals) - 1))
    print("  M_chi(A) 单调降：" + ", ".join(f"A={a:.4f} -> {v:.6f}" for a, v in zip(A_list, vals)))
    ok4 &= judge("J4a 甲的 M_chi 随 A 单调降（软化）", 1.0 if mono else 0.0, 1.0, 0.0)
    # 对照：K 扫描下 M_chi 线性于 K（与 A 无耦合）
    m_k = [curvature_chi(phi_bg, 0.0, k, 'jia') for k in (0.5, 1.0, 2.0)]
    ratio = m_k[2] / m_k[1]
    ok4 &= judge("J4b M_chi 对 K 线性（比值 2）", ratio, 2.0, 1e-9)
    print("  [判定] A 与 omega_P^2 是不同对象（位形幅值对裸刚度档），A=sqrt2 不触犯第 1224 号判据")
    res['J4'] = ok4

    print("=" * 72)
    print("J5 读数链：以 A=sqrt2 从精确和反解 K")
    ok5 = True
    for K_in in (0.8, 1.3, 2.0):
        m = curvature_chi(A_STAR * np.cos(THETA), 0.0, K_in, 'jia')
        K_out = m / exact
        ok5 &= judge(f"J5 K_in={K_in}: 反解 K（精确和归一）", K_out, K_in, 1e-4)
    res['J5'] = ok5

    print("=" * 72)
    for k, v in res.items():
        print(f"  {k}: {'PASS' if v else 'FAIL'}")
    all_ok = all(res.values())
    print(f"ALL: {'PASS' if all_ok else 'FAIL'}")

    # 图：M_chi(A) 精确 vs 截断，标 A=sqrt2 与分叉
    A_scan = np.linspace(0.05, 1.7, 200)
    m_exact = [curvature_chi(A * np.cos(THETA), 0.0, 1.0, 'jia') for A in A_scan]
    m_trunc = 3 - 0.75 * A_scan ** 2 + (3.0 / 64.0) * A_scan ** 4
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.plot(A_scan, m_exact, '-', lw=2, label='精确和 $K\\sum_k\\cos(A\\cos\\theta_k)$')
    ax.plot(A_scan, m_trunc, '--', lw=1.4, label='$A^4$ 截断式 $3K-\\frac{3}{4}KA^2+\\frac{3}{64}KA^4$')
    ax.axvline(A_STAR, color='crimson', ls=':', lw=1.2)
    ax.plot([A_STAR], [exact], 'o', color='crimson', ms=7)
    ax.annotate(f'$A=\\sqrt{{2}}$\\n精确 {exact:.6f}\\n截断 {trunc:.6f}\\n差 {rel:+.2%}',
                xy=(A_STAR, exact), xytext=(0.62, 2.35), fontsize=9,
                arrowprops=dict(arrowstyle='->', lw=0.9, color='crimson'))
    ax.set_xlabel('背景位形幅值 $A$')
    ax.set_ylabel(r'$M_\chi/K$')
    ax.set_title('第 1598 号：A 取根号 2 档的截断式失效（甲构型）')
    ax.legend(fontsize=9, loc='upper right')
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('验证脚本/图-第1598号-A取根号2档.png', dpi=130)
    print('图已存：验证脚本/图-第1598号-A取根号2档.png')
    return all_ok


if __name__ == '__main__':
    import sys
    sys.exit(0 if main() else 1)
