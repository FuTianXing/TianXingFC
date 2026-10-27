# -*- coding: utf-8 -*-
"""Weyl 对易关系耦合矩阵的谱分解：非对角项的谱 = kink 的拓扑轨迹（第929号）

背景：第 913 号建立 psi 基底的 Weyl 对易关系
    [psi_k, pi_k'] = i (L delta_{kk'} + psi_{k-k'})
对角项是标准正则部分（体积项），非对角项 C_{kk'} = psi_{k-k'} 由场构型决定，
当时只读了一个标量（Frobenius 耦合比）。第 900 号收口了耦合项的减除链。
本号把非对角项当作完整算符做谱分解。

关键结构：模式展开在环上，k-k' 指标对 N 取模，C 是循环矩阵（circulant），
生成序列 t_q = tilde psi_q / sqrt(N)（沿用第 913 号归一化）。循环矩阵被
Fourier 模精确对角化，特征值集合 = a*sqrt(N) * psi(x_j)（格点取值集合），
且 C 作用在谱空间向量等价于格点空间乘以 psi(x)。于是理论期望是精确恒等式
而非渐近：

    耦合矩阵的谱（归一化后）= psi(x) 在格点上的取值 = kink 拓扑轨迹的采样。

kink 的 psi 轨迹 psi = exp(i phi) - 1 是圆心 -1、半径 1、过原点的圆，绕原点
一圈（绕数 1），轨迹有向面积 = pi。荷-谱对应规则（第 920 号）升级到算符层：
对易子非线性项的谱绕原点一圈；antikink 谱集取共轭（荷反号 = 谱共轭）。

判据（对象类型前置：算符判据；全部为精确恒等式或解析常数对照）：
    S1 乘法算符同一性：C v = a*sqrt(N) * FFT(psi * IFFT(v))，相对残差 < 1e-10；
       真空 psi = 0 时 C 全零（恒真对照，改掉场系数依赖即 FAIL）
    S2 谱-轨迹恒等：eig(C) 与 {a*sqrt(N)*psi_j} 双向最近邻匹配逐点一致
       （谱点沿轨迹严格单调互不重合，匹配距离 < 1e-9；三档 N）
    S3 真空谱恒真：真空 C 的 Frobenius 范数 < 1e-14
    S4 谱权重标度：三档 max|eig| / (2*a*sqrt(N)) 恒定于 1（半格采样修正 O(a^2)）
       ——耦合项谱权重随 sqrt(L) 增长：面积型而非体积型，kink 是 codim-1
       缺陷的直接体现（接第 900 号耦合项口径）
    S5 荷-谱算符层：eig(C_anti) 与 conj(eig(C_kink)) 双向匹配逐点一致（荷反号
       = 谱取共轭）；负/正支能量比与解析式对照（tilde psi_k = -2 pi k
       [1/sinh + 1/cosh]，负支非零、按更高阶指数压低——本号裁定 913 号
       「e^{+ikx} 支连续积分精确为零」的留数论证有漏洞：e^x 的 2 pi i 周期性
       使极点在 x = -i pi/2 + 2 pi i n 竖排成列，上半平面最近奇点在 x = i 3 pi/2，
       闭合围道绕不开；单边化是强压低而非严格为零），且 kink 与 antikink
       支比互为倒数（第 920 号 T2 口径）
    S6 无荷对照：sech 脉冲（amp = pi）轨迹往复、有向面积 < 1e-3（kink 约 pi），
       谱辐角覆盖约 pi/2（kink 约 pi），荷 = 轨迹面积在谱层读出
模型口径沿用第 863/913 号：omega_k = sqrt(1 + (2 sin(k a/2)/a)^2)，a = 0.05。
档位 N = 256/512/768（L = 12.8/25.6/38.4）；S5/S6 在中档 N=512。
边界：开放边界的 Toeplitz 截断谱会填充圆盘内部（Widom 填充形态），本号用环面
边界（与模式展开自洽），填充形态不在判据内；零模量子化与高阶修正不在本号。
运行：python 验证脚本/coupling_matrix_spectrum.py
"""
import numpy as np

A = 0.05


def make_grid(L, a):
    N = int(round(L / a))
    x = (np.arange(N) - (N - 1) / 2.0) * a
    return x, N


def spectral(field, a):
    """tilde f_k = a * FFT(f)：与第 913 号同一约定。"""
    return a * np.fft.fft(field)


def psi_of(phi):
    return np.exp(1j * phi) - 1.0


def kink(L, N):
    x, _ = make_grid(L, A)
    return 4.0 * np.arctan(np.exp(x))


def antikink(L, N):
    """第 920 号镜像口径：索引 m -> (N-m) mod N，非数组倒序。"""
    ph = kink(L, N)
    return np.roll(ph[::-1], 1)


def sech_pulse(L, N, amp):
    x, _ = make_grid(L, A)
    return amp / np.cosh(x)


def coupling_matrix(psi, a):
    """C_{kk'} = psi_{k-k'}，psi_q = tilde psi_q / sqrt(N)，指标环绕。"""
    N = len(psi)
    tk = spectral(psi, a) / np.sqrt(N)
    idx = (np.arange(N)[:, None] - np.arange(N)[None, :]) % N
    return tk[idx]


def mult_apply(psi, a, v):
    """乘法算符参照：C v 应等于 a*sqrt(N)*FFT(psi * IFFT(v))。"""
    N = len(psi)
    return a * np.sqrt(N) * np.fft.fft(psi * np.fft.ifft(v))


def hausdorff_multiset(ev, ref):
    """多重集双向最近邻匹配：谱点互不重合（psi(x_j) 沿轨迹严格单调，
    最小间距 ~ 轨迹周长/N，远大于特征值数值误差），双向 max-min 距离
    即可判定逐点恒等。"""
    d = np.abs(ev[:, None] - ref[None, :])
    return max(d.min(axis=1).max(), d.min(axis=0).max())


def shoelace(traj):
    """按参数序闭合多边形的有向面积。"""
    z = np.append(traj, traj[0])
    return 0.5 * abs(np.sum(z[:-1].real * z[1:].imag - z[1:].real * z[:-1].imag))


def arg_cover(points):
    """谱点集合绕原点的辐角覆盖跨度。"""
    ang = np.sort(np.angle(points))
    gaps = np.diff(ang)
    wrap = ang[0] + 2 * np.pi - ang[-1]
    return 2 * np.pi - max(gaps.max(), wrap)


def eig_and_ref(L, N):
    """kink 构型：数值特征值与解析参照 {a*sqrt(N)*psi_j}。"""
    psi = psi_of(kink(L, N))
    ev = np.linalg.eigvals(coupling_matrix(psi, A))
    ref = A * np.sqrt(N) * psi
    return ev, ref


def S1():
    N = 512
    L = N * A
    psi = psi_of(kink(L, N))
    C = coupling_matrix(psi, A)
    rng = np.random.default_rng(929)
    v = rng.standard_normal(N) + 1j * rng.standard_normal(N)
    w = mult_apply(psi, A, v)
    res = np.max(np.abs(C @ v - w)) / max(1.0, np.max(np.abs(w)))
    C_vac = coupling_matrix(np.zeros(N, dtype=complex), A)
    vac_zero = np.max(np.abs(C_vac)) == 0.0
    return res < 1e-10 and vac_zero, res, vac_zero


def S2():
    rows = []
    for N in (256, 512, 768):
        L = N * A
        ev, ref = eig_and_ref(L, N)
        rows.append((N, hausdorff_multiset(ev, ref)))
    ok = all(r[1] < 1e-9 for r in rows)
    return ok, rows


def S3():
    N = 512
    C_vac = coupling_matrix(np.zeros(N, dtype=complex), A)
    return np.linalg.norm(C_vac) < 1e-14, np.linalg.norm(C_vac)


def S4():
    rows = []
    for N in (256, 512, 768):
        L = N * A
        ev, _ = eig_and_ref(L, N)
        rows.append((N, np.max(np.abs(ev)) / (2.0 * A * np.sqrt(N))))
    ratios = np.array([r[1] for r in rows])
    ok = (np.abs(ratios - 1.0) < 0.01).all()
    return ok, rows, ratios.max() - ratios.min()


def S5():
    N = 512
    L = N * A
    psi_k = psi_of(kink(L, N))
    psi_a = psi_of(antikink(L, N))
    ev_k = np.linalg.eigvals(coupling_matrix(psi_k, A))
    ev_a = np.linalg.eigvals(coupling_matrix(psi_a, A))
    res = hausdorff_multiset(ev_a, np.conj(ev_k))
    tk_k = spectral(psi_k, A)
    tk_a = spectral(psi_a, A)
    k = 2.0 * np.pi * np.fft.fftfreq(N, d=A)
    r_k = np.sum(np.abs(tk_k[k < 0]) ** 2) / np.sum(np.abs(tk_k[k > 0]) ** 2)
    r_a = np.sum(np.abs(tk_a[k < 0]) ** 2) / np.sum(np.abs(tk_a[k > 0]) ** 2)
    kp = k[k > 0]
    an_p = -2 * np.pi * kp * (1 / np.sinh(np.pi * kp / 2)
                              + 1 / np.cosh(np.pi * kp / 2))
    an_m = -2 * np.pi * (-kp) * (1 / np.sinh(-np.pi * kp / 2)
                                 + 1 / np.cosh(-np.pi * kp / 2))
    r_an = np.sum(an_m ** 2) / np.sum(an_p ** 2)
    ok = (res < 1e-9 and abs(r_k - r_an) / r_an < 0.05
          and abs(r_k * r_a - 1.0) < 0.01 and r_k < 0.1)
    return ok, res, r_k, r_a, r_an


def S6():
    N = 512
    L = N * A
    tr_k = psi_of(kink(L, N))
    tr_s = psi_of(sech_pulse(L, N, np.pi))
    area_k = shoelace(tr_k)
    area_s = shoelace(tr_s)
    ev_k, _ = eig_and_ref(L, N)
    ev_s = np.linalg.eigvals(coupling_matrix(tr_s, A))
    cov_k = arg_cover(ev_k)
    cov_s = arg_cover(ev_s)
    ok = area_s < 1e-3 and abs(area_k - np.pi) < 0.05 * np.pi
    ok = ok and abs(cov_k - np.pi) < 0.1 and abs(cov_s - np.pi / 2) < 0.1
    return ok, area_k, area_s, cov_k, cov_s


def make_figure(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    N = 512
    L = N * A
    th = np.linspace(0, 2 * np.pi, 400)
    circ = -1.0 + np.exp(1j * th)
    ev_k, _ = eig_and_ref(L, N)
    ev_s = np.linalg.eigvals(coupling_matrix(psi_of(sech_pulse(L, N, np.pi)), A))
    sc = A * np.sqrt(N)
    ev_k = ev_k / sc
    ev_s = ev_s / sc
    fig, ax = plt.subplots(1, 2, figsize=(10.0, 4.2))
    ax[0].plot(circ.real, circ.imag, "-", color="0.75", lw=1.2,
               label="psi(x) trajectory (analytic)")
    ax[0].plot(ev_k.real, ev_k.imag, ".", ms=3, color="tab:blue",
               label="eig(C)/(a*sqrt(N)), kink, N=512")
    ax[0].set_xlabel("Re")
    ax[0].set_ylabel("Im")
    ax[0].set_aspect("equal")
    ax[0].legend(fontsize=7)
    ax[0].set_title("(a) kink: spectrum = topology trajectory")
    ax[1].plot(circ.real, circ.imag, "-", color="0.75", lw=1.2)
    ax[1].plot(ev_k.real, ev_k.imag, ".", ms=2, color="tab:blue", alpha=0.4,
               label="kink (winding 1)")
    ax[1].plot(ev_s.real, ev_s.imag, ".", ms=3, color="tab:red",
               label="sech amp=pi (no charge)")
    ax[1].set_xlabel("Re")
    ax[1].set_ylabel("Im")
    ax[1].set_aspect("equal")
    ax[1].legend(fontsize=7)
    ax[1].set_title("(b) no-charge: arc, zero area")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ok1, res1, vac1 = S1()
    print("S1 乘法算符同一性：", "PASS" if ok1 else "FAIL",
          "| 相对残差 %.2e  真空C全零 %s" % (res1, vac1))
    ok2, rows2 = S2()
    print("S2 谱-轨迹恒等（双向匹配，三档）：", "PASS" if ok2 else "FAIL")
    for N, res in rows2:
        print("    N=%d  双向匹配距离 = %.3e" % (N, res))
    ok3, n3 = S3()
    print("S3 真空谱恒真：", "PASS" if ok3 else "FAIL", "| ||C_vac||_F = %.2e" % n3)
    ok4, rows4, spread4 = S4()
    print("S4 谱权重标度：", "PASS" if ok4 else "FAIL",
          "| 三档比值极差 %.2e" % spread4)
    for N, r in rows4:
        print("    N=%d  max|eig|/(2*sqrt(aN)) = %.8f" % (N, r))
    ok5, res5, r_k, r_a, r_an = S5()
    print("S5 荷-谱算符层：", "PASS" if ok5 else "FAIL",
          "| 共轭匹配 %.2e  负/正支比 kink %.4f (解析 %.4f) / anti %.4f"
          % (res5, r_k, r_an, r_a))
    ok6, ak, as_, ck, cs = S6()
    print("S6 无荷对照：", "PASS" if ok6 else "FAIL",
          "| 面积 kink %.4f / sech %.2e  覆盖 kink %.4f / sech %.4f"
          % (ak, as_, ck, cs))

    ok = ok1 and ok2 and ok3 and ok4 and ok5 and ok6
    make_figure("images/p929_coupling_spectrum.png")
    print("图 -> images/p929_coupling_spectrum.png")
    print("总判据：", "全部通过" if ok else "有未通过项")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
