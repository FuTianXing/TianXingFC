# -*- coding: utf-8 -*-
"""第 987 号：桥层候选三条件筛——CPTP 映射族能否保扇区并抬配对。

判据 Q1 至 Q8。
C1 非单侧；C2 保扇区（支撑在 W=Gamma5 本征子空间内、非乘积矢）；C3 抬关联。
Q8 为判定点：部分测量（Kraus 插值）的权衡曲线。
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

I2 = np.eye(2)
I4 = np.eye(4)
SZ = np.diag([1.0, -1.0])
SX = np.array([[0.0, 1.0], [1.0, 0.0]])
LJ = np.array([[0.0, 1.0], [-1.0, 0.0]])
LK = np.array([[0.0, 1j], [1j, 0.0]])
T3 = np.kron(SZ, I4)
G5 = np.kron(I2, np.diag([1.0, 1.0, -1.0, -1.0]))
W = G5
TOL = 1e-12


def psi_counter():
    p = np.zeros(8, dtype=complex)
    p[0] = 0.5
    p[1] = 0.5
    p[4] = 0.5
    p[5] = -0.5
    return p


def corr_vec(p):
    return float(np.real(p.conj() @ (T3 @ G5) @ p))


def corr_rho(rho):
    return float(np.real(np.trace(rho @ (T3 @ G5))))


def purity_m(rho):
    """模态约化纯度。"""
    rm = np.zeros((2, 2), dtype=complex)
    for i in range(2):
        for k in range(2):
            rm[i, k] = np.trace(rho[i * 4:(i + 1) * 4, k * 4:(k + 1) * 4])
    return float(np.real(np.trace(rm @ rm)))


def w_expect(rho):
    return float(np.real(np.trace(rho @ W)))


def rho_of(p):
    v = psi_counter()
    return np.outer(v, v.conj())


def smoke():
    r = rho_of(psi_counter())
    assert abs(corr_rho(r)) < TOL, '冒烟失败：反例态关联度非零'
    assert abs(purity_m(r) - 0.5) < TOL, ('冒烟失败：模态纯度非 0.5', purity_m(r))
    assert abs(w_expect(r) - 1.0) < TOL, '冒烟失败：反例态不在 + 扇区'
    print('冒烟通过：反例态关联 0、模态纯度 0.5、W 期望 1')


def Q1_unitary_cross(theta_list):
    """酉跨侧耦合 exp(-i theta T3 G5)，与 T3G5 对易。"""
    p = psi_counter()
    vals = []
    A = T3 @ G5
    w, v = np.linalg.eigh(A)
    for th in theta_list:
        U = v @ np.diag(np.exp(-1j * th * w)) @ v.conj().T
        vals.append((th, corr_vec(U @ p)))
    print('  Q1 酉跨侧耦合：关联度范围 [%.3e, %.3e]' % (min(v for _, v in vals), max(v for _, v in vals)))
    return all(abs(v) < TOL for _, v in vals), vals


def Q2_reflection():
    """反酉 P = 复共轭复合 sigma_x(x)I4（翻转 T3）。"""
    p = psi_counter()
    P = np.kron(SX, I4)
    v = P @ p.conj()
    c = corr_vec(v)
    print('  Q2 反射：关联度 %+.3e' % c)
    return abs(c) < TOL, c


def Q3_Q4_single_side():
    p = psi_counter()
    ops = [('模态 I', np.kron(I2, I4)), ('模态 L_j', np.kron(LJ, I4)),
           ('模态 L_k', np.kron(LK, I4)), ('时空 +支旋转', np.kron(I2, np.array(
               [[0.0, 1.0, 0, 0], [-1.0, 0.0, 0, 0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]])))]
    ok = True
    for name, U in ops:
        c = corr_vec(U @ p)
        print('  Q3/Q4 %-12s 关联度 %+.3e' % (name, c))
        ok = ok and abs(c) < TOL
    return ok, None


def Q5_measure_T3():
    """测量 T3 并后选 |0>。"""
    p = psi_counter()
    proj = np.kron(np.array([[1.0, 0.0], [0.0, 0.0]]), I4)
    v = proj @ p
    n = np.linalg.norm(v)
    v = v / n
    r = np.outer(v, v.conj())
    c, pur = corr_vec(v), purity_m(r)
    print('  Q5 T3 测量后选：关联度 %+.3f，模态纯度 %.6f（乘积态）' % (c, pur))
    return abs(pur - 1.0) < TOL, (c, pur)


def Q6_measure_T3G5():
    """测量 T3G5 并后选 +1 本征子空间。"""
    p = psi_counter()
    A = T3 @ G5
    w, v = np.linalg.eigh(A)
    idx = np.where(np.abs(w - 1.0) < 1e-9)[0]
    V = v[:, idx]
    proj = V @ V.conj().T
    q = proj @ p
    q = q / np.linalg.norm(q)
    r = np.outer(q, q.conj())
    c, pur = corr_vec(q), purity_m(r)
    print('  Q6 T3G5 测量后选：关联度 %+.3f，模态纯度 %.6f（乘积态）' % (c, pur))
    return abs(pur - 1.0) < TOL, (c, pur)


def Q7_decoherence():
    """完全抹掉 T3 相干。"""
    r = rho_of(psi_counter())
    rd = r.copy()
    for i in range(2):
        for k in range(2):
            if i != k:
                rd[i * 4:(i + 1) * 4, k * 4:(k + 1) * 4] = 0.0
    c = corr_rho(rd)
    print('  Q7 完全退相干：关联度 %+.3e' % c)
    return abs(c) < TOL, c


def Q8_partial(p_list):
    """部分测量：rho -> (1-p) rho + p |0><0| (x) rho_s。"""
    r0 = rho_of(psi_counter())
    rho_s = np.zeros((4, 4), dtype=complex)
    for i in range(4):
        for k in range(4):
            rho_s[i, k] = r0[i, k] + r0[i + 4, k + 4]
    rho_s = rho_s / np.trace(rho_s)
    proj0 = np.kron(np.array([[1.0, 0.0], [0.0, 0.0]]), I4)
    collapse = proj0 @ r0 @ proj0
    collapse = collapse / np.trace(collapse)
    rows = []
    for p in p_list:
        r = (1 - p) * r0 + p * collapse
        rows.append((p, corr_rho(r), purity_m(r), w_expect(r)))
        print('  Q8 p=%.2f 关联度 %+.4f，模态纯度 %.4f，W 期望 %+.4f' % rows[-1])
    good = [r for r in rows if r[1] > 0.1 and r[2] < 0.99 and abs(r[3]) > 0.99]
    print('  三条同时达标的档：%d 个' % len(good))
    return len(good) > 0, rows, rho_s


def make_figure(rows):
    fig, ax1 = plt.subplots(figsize=(7.2, 4.4))
    ps = [r[0] for r in rows]
    cs = [r[1] for r in rows]
    purs = [r[2] for r in rows]
    ws = [abs(r[3]) for r in rows]
    ax1.plot(ps, cs, 'o-', color='#c00000', lw=1.8, ms=5, label=r'配对关联 $\langle T_3\Gamma_5\rangle$')
    ax1.plot(ps, purs, 's--', color='#1f4e79', lw=1.6, ms=5, label='模态纯度（1 = 乘积态）')
    ax1.plot(ps, ws, '^:', color='#2e7d32', lw=1.4, ms=5, label=r'扇区保持度 $\vert\langle W\rangle\vert$')
    ax1.axhspan(0.1, 0.99, color='0.9', zorder=0)
    ax1.set_xlabel('部分测量强度 $p$')
    ax1.set_ylabel('读数')
    ax1.set_title('部分测量：关联升高的同时纯度上升，中间档三条同时达标')
    ax1.legend(fontsize=9, loc='center right')
    fig.tight_layout()
    fig.savefig('验证脚本/图-第987号-桥层候选筛选.png', dpi=150)
    print('图已保存：验证脚本/图-第987号-桥层候选筛选.png')


def main():
    print('第 987 号：桥层候选三条件筛\n')
    smoke()
    thetas = [i * np.pi / 8 for i in range(9)]
    print('\nQ1 酉跨侧耦合')
    ok1, _ = Q1_unitary_cross(thetas)
    print('\nQ2 反射')
    ok2, _ = Q2_reflection()
    print('\nQ3/Q4 单侧作用')
    ok3, _ = Q3_Q4_single_side()
    print('\nQ5 T3 测量后选')
    ok5, _ = Q5_measure_T3()
    print('\nQ6 T3G5 测量后选')
    ok6, _ = Q6_measure_T3G5()
    print('\nQ7 完全退相干')
    ok7, _ = Q7_decoherence()
    print('\nQ8 部分测量')
    p_list = [i / 10 for i in range(11)]
    ok8, rows, _ = Q8_partial(p_list)
    make_figure(rows)
    print('\n判据结果：Q1 %s / Q2 %s / Q3Q4 %s / Q5 %s / Q6 %s / Q7 %s / Q8 %s'
          % tuple('PASS' if x else 'FAIL' for x in (ok1, ok2, ok3, ok5, ok6, ok7, ok8)))
    print('说明：Q1 至 Q7 的 PASS 指「该候选不满足三条件」（预期失效点命中）；'
          'Q8 的 PASS 指「存在三条同时达标的档」。')


if __name__ == '__main__':
    main()
