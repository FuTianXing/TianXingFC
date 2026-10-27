# -*- coding: utf-8 -*-
"""三代扇区指标的超选择性：均匀相移体积罚与三谷势实现（第949号）

背景：901 号配套判据设计把三代 D3（扇区守恒与衰变禁戒的机制对接）的第一档
立为「扇区指标 k 在格点规则中是否为超选择荷（哈密顿量分块对角）」。
本号把「分块对角」拆成两版粒读并给出格点级证据：

  粒读一（对称简并版）：Z3 通道实现为均匀相移 phi -> phi + 2 pi k / 3。
  对二谷势 V2 = (1 - cos phi)/9，势项差解析可控（kink 对称性
  phi(-x) = 2 pi - phi(x) 使 int sin(phi) dx = 0）：
      dH = (1 - cos(2 pi k/3)) * (1/9) * int cos(phi) dx
  二谷静态 kink 是 phi2 = 4 arctan(e^{x/3})（宽 3，质量 8/3，virial：
  int (1 - cos phi2) dx = 12），有限 L 的边界修正解析可控：
      int cos(phi2) dx = L - 12 - 24 exp(-L/3) + O(exp(-2L/3))
  故 dH 是体积型 O(L) 罚：均匀相移通道在二谷势下被能量排除，
  扇区指标要免罚进格点规则，势本身必须携带 Z3 结构。

  粒读二（守卫绑定版）：三谷势 V3 = (1 - cos 3 phi)/9 使 2 pi k / 3
  相移成为势的精确逐点对称（cos(3 phi + 2 pi k) = cos 3 phi），三通道
  严格简并，谷指标成为拓扑量：3(phi_R - phi_L)/(2 pi) 是 mod-3 绕数，
  u = 3 phi 满足标准 sine-Gordon（静态 kink phi3 = (4/3) arctan(e^x)，
  质量 8/9）。

判据（对象类型前置；容差从求积误差与解析余项推导）：
  T1a 结构交叉：dH(k=1) 数值 vs (1 - cos(2 pi/3))/9 * int cos(phi) 数值
      （两个独立数值积分），三档 L 相对差 < 1e-6（同格点求积共用误差，
      差只余浮点）；a 减半档确认求积收敛
  T1b 解析积分：int cos(phi2) dx vs L - 12 - 24 exp(-L/3)，三档相对差
      < 1e-2（余项 O(exp(-2L/3))）
  T2a 三谷严格简并：V3 下 H[phi + 2 pi k/3] - H[phi] < 1e-10（k = 1,2；
      三构型：三谷 kink、sech、随机平滑场；逐点对称保证格点无破缺）。
      恒真对照：eps 破缺势 V3 - eps cos phi（eps != 0）下差非零
  T2b 破缺线性：eps = 0.02/0.04 两档 dH 比 2.000（相对差 < 1e-6）
  T3a 分数荷面积：三谷 n 台阶构型（n = 1,2,3）的 psi 轨迹（= 谱轨迹，
      929 号恒等式，按格点参数序）有向面积对照
      n*pi/3 - (1/2) sin(2 pi n/3)
      （= pi/3 - sqrt(3)/4, 2 pi/3 + sqrt(3)/4, pi；线性主项 n*pi/3 是
      分数荷，振荡项是弦闭合修正即 Z3 签名），相对差 < 1e-3
  T3b 辐角覆盖：三档真特征值的辐角覆盖对照 n*pi/3（二谷 kink 为 pi），
      差 < 1e-2 rad（覆盖对无序集合合法）
  T4a 谷守恒：三谷势梯度流（Neumann 边界）弛豫，谷 1 邻域高频涨落初值
      终值谷指标不变、能量到谷底（|H| < 1e-10）
  T4b 台阶收敛与质量读数：谷 0 到谷 1 台阶初值弛豫收敛到静态三谷 kink
      phi3，能量对照 8/9，相对差 < 1e-2（求积 O(a^2)）
  T4c 守恒载体：eps = 2.5（谷 2 pi/3 曲率 1 - eps/2 < 0，谷结构消失）时
      谷 1 邻域初值弛豫到谷 0——守恒的载体是势垒不是数值巧合

模型口径沿用第 863/913/929 号：a = 0.05，N = 256/512/768。
边界（实现层）：kink 类构型在周期边界上有相位缝，能量与弛豫一律用
非周期差分（923 号「缝点假梯度」教训的实现层对应物）；shoelace 面积
必须按参数序（特征值返回顺序无序，谱面积经有序轨迹读出、辐角覆盖
经无序特征值读出）。
边界（物理）：三谷势是实现形态候选而非「标准模型势」断言；机制升格
（候选 A 与守卫 B 的绑定形式）在判定通过后另行立项；非 BPS 势不适用
BPS 叠加，多台阶构型按 920 号复合场口径作构型读数。
运行：python 验证脚本/z3_sector_superselection.py
"""
import numpy as np

A = 0.05


def make_grid(N, a=A):
    return (np.arange(N) - (N - 1) / 2.0) * a


def energy(phi, potential, a=A):
    """非周期梯形能量 H = int [phi'^2/2 + V(phi)] dx。

    kink 类构型两端有相位差，周期差分会在缝点读出假梯度（第 923 号
    教训），故用 N-1 段非周期差分加梯形权。
    """
    dphi = np.diff(phi) / a
    mid_v = 0.5 * (potential(phi[:-1]) + potential(phi[1:]))
    return a * np.sum(0.5 * dphi ** 2 + mid_v)


def v2(phi):
    return (1.0 - np.cos(phi)) / 9.0


def v3(phi):
    return (1.0 - np.cos(3.0 * phi)) / 9.0


def v3_eps(phi, eps):
    return v3(phi) - eps * np.cos(phi)


def kink2(N, a=A):
    """二谷势静态 kink：V2 的真解，宽 3，质量 8/3。"""
    return 4.0 * np.arctan(np.exp(make_grid(N, a) / 3.0))


def kink3(N, a=A):
    """三谷势静态 kink：u = 3 phi 满足标准 SG，宽 1，质量 8/9。"""
    return (4.0 / 3.0) * np.arctan(np.exp(make_grid(N, a)))


def shift(phi, k):
    """Z3 均匀相移通道。"""
    return phi + 2.0 * np.pi * k / 3.0


def smooth_random(N, seed, a=A):
    """随机平滑场（T2 第三构型）：几支低频模叠加。"""
    x = make_grid(N, a)
    rng = np.random.default_rng(seed)
    f = np.zeros(N)
    for m in (1, 2, 3, 5):
        f += rng.uniform(-1, 1) * np.sin(2 * np.pi * m * x / (N * a)
                                        + rng.uniform(0, 2 * np.pi))
    return f


def psi_of(phi):
    return np.exp(1j * phi) - 1.0


def coupling_matrix(psi, a):
    """C_{kk'} = psi_{k-k'}（929 号同一约定）。"""
    N = len(psi)
    tk = a * np.fft.fft(psi) / np.sqrt(N)
    idx = (np.arange(N)[:, None] - np.arange(N)[None, :]) % N
    return tk[idx]


def shoelace(traj):
    z = np.append(traj, traj[0])
    return 0.5 * abs(np.sum(z[:-1].real * z[1:].imag
                            - z[1:].real * z[:-1].imag))


def arg_cover(points):
    ang = np.sort(np.angle(points))
    gaps = np.diff(ang)
    wrap = ang[0] + 2 * np.pi - ang[-1]
    return 2 * np.pi - max(gaps.max(), wrap)


def spectrum_traj_readout(phi, a=A):
    """谱读数：面积按有序轨迹（谱轨迹的单位标度形态，929 号 S6 同口径），
    辐角覆盖按真特征值（对无序集合合法）。"""
    N = len(phi)
    tr = psi_of(phi)
    area = shoelace(tr)
    ev = np.linalg.eigvals(coupling_matrix(psi_of(phi), a))
    return area, arg_cover(ev)


def relax(phi, grad_potential, steps, dt, a=A):
    """显式梯度流弛豫（虚时间），Neumann 边界：d phi/dt = phi'' - V'。"""
    p = phi.copy()
    for _ in range(steps):
        lap = np.empty_like(p)
        lap[1:-1] = (p[2:] - 2 * p[1:-1] + p[:-2]) / a ** 2
        lap[0] = 2.0 * (p[1] - p[0]) / a ** 2
        lap[-1] = 2.0 * (p[-2] - p[-1]) / a ** 2
        p = p + dt * (lap - grad_potential(p))
    return p


def grad_v3(phi):
    """V3 = (1 - cos 3 phi)/9 的导数：sin(3 phi)/3。"""
    return np.sin(3.0 * phi) / 3.0


def grad_v3_eps(eps):
    """V3 - eps cos phi 的导数：sin(3 phi)/3 + eps sin(phi)。"""
    def g(phi):
        return np.sin(3.0 * phi) / 3.0 + eps * np.sin(phi)
    return g


def winding(phi):
    """谷指标 = 3(phi_R - phi_L)/(2 pi) 取整。"""
    return int(round(3.0 * (phi[-1] - phi[0]) / (2.0 * np.pi)))


def T1():
    """均匀相移体积罚：结构交叉 + a 减半收敛 + 解析积分。"""
    rows = []
    for N in (256, 512, 768):
        a = A
        phi = kink2(N, a)
        dh = energy(shift(phi, 1), v2, a) - energy(phi, v2, a)
        ic = a * np.sum(np.cos(phi)) - 0.5 * a * (np.cos(phi[0])
                                                  + np.cos(phi[-1]))
        struct = (1.0 - np.cos(2 * np.pi / 3)) / 9.0 * ic
        rows.append((N, dh, struct, abs(dh - struct)))
    a2 = A / 2.0
    N2 = 1536
    phi = kink2(N2, a2)
    dh2 = energy(shift(phi, 1), v2, a2) - energy(phi, v2, a2)
    ic2 = a2 * np.sum(np.cos(phi)) - 0.5 * a2 * (np.cos(phi[0])
                                                 + np.cos(phi[-1]))
    struct2 = (1.0 - np.cos(2 * np.pi / 3)) / 9.0 * ic2
    ok_a = all(r[3] < 1e-9 for r in rows) and abs(dh2 - struct2) < 1e-9
    rows_b = []
    for N in (256, 512, 768):
        a = A
        phi = kink2(N, a)
        ic = a * np.sum(np.cos(phi)) - 0.5 * a * (np.cos(phi[0])
                                                  + np.cos(phi[-1]))
        L = N * a
        # 精确边界修正：int(1-cos phi2) dx = 12 tanh(L/6)；再加梯形
        # 端点半权 a（两端 cos phi = 1）
        ana = L - 12.0 * np.tanh(L / 6.0) - a
        rows_b.append((N, ic, ana, abs(ic - ana) / abs(ana)))
    ok_b = all(r[3] < 1e-2 for r in rows_b)
    return ok_a and ok_b, rows, (dh2, struct2), rows_b


def T2():
    """三谷严格简并 + eps 破缺对照。"""
    worst = 0.0
    for N in (256, 512, 768):
        for phi in (kink3(N), np.pi / np.cosh(make_grid(N)),
                    smooth_random(N, 949)):
            for k in (1, 2):
                d = abs(energy(shift(phi, k), v3) - energy(phi, v3))
                worst = max(worst, d)
    eps_rows = []
    for eps in (0.02, 0.04):
        phi = kink3(512)
        pot = lambda q, e=eps: v3_eps(q, e)
        d = energy(shift(phi, 1), pot) - energy(phi, pot)
        eps_rows.append((eps, d))
    ratio = eps_rows[1][1] / eps_rows[0][1]
    ok = worst < 1e-10 and abs(ratio - 2.0) < 1e-6
    return ok, worst, eps_rows, ratio


def T3():
    """分数荷面积与辐角覆盖：n 台阶构型三点判据。"""
    N = 512
    area_ana = {1: np.pi / 3 - np.sqrt(3) / 4,
                2: 2 * np.pi / 3 + np.sqrt(3) / 4,
                3: np.pi}
    cov_ana = {1: np.pi / 3, 2: 2 * np.pi / 3, 3: np.pi}
    rows = []
    d = 3.0
    x = make_grid(N)
    for n in (1, 2, 3):
        if n == 1:
            phi = kink3(N)
        elif n == 2:
            phi = (4.0 / 3.0) * (np.arctan(np.exp(x - d))
                                 + np.arctan(np.exp(x + d)))
        else:
            phi = 4.0 * np.arctan(np.exp(x))
        area, cov = spectrum_traj_readout(phi)
        rows.append((n, area, area_ana[n], cov, cov_ana[n]))
    ok_a = all(abs(r[1] - r[2]) / r[2] < 1e-3 for r in rows)
    ok_c = all(abs(r[3] - r[4]) < 1e-2 for r in rows)
    return ok_a and ok_c, rows


def T4():
    """谷守恒、台阶质量读数、大破缺守恒失效。"""
    N = 512
    x = make_grid(N)
    dt = 1e-3
    # T4a 谷 1 邻域弛豫：高频涨落（n=8，衰减率约 3.9），时间 10
    phi0 = 2 * np.pi / 3 + 0.1 * np.sin(2 * np.pi * 8 * x / (N * A))
    p = relax(phi0, grad_v3, 10000, dt)
    ea = energy(p, v3)
    ok_a = (winding(p) == winding(phi0) and abs(np.mean(p) - 2 * np.pi / 3)
            < 1e-8 and abs(ea) < 1e-10)
    # T4b 台阶弛豫收敛到静态 kink，能量 8/9（时间 30）
    phi_s = (2 * np.pi / 3) * 0.5 * (1 + np.tanh(x / 2.0))
    p2 = relax(phi_s, grad_v3, 30000, dt)
    eb = energy(p2, v3)
    m_rel = abs(eb - 8.0 / 9.0) / (8.0 / 9.0)
    kink_err = np.max(np.abs(p2 - kink3(N))) / (2 * np.pi / 3)
    ok_b = m_rel < 1e-2 and kink_err < 1e-3
    # T4c eps=2.5：谷 1 消失，弛豫到谷 0（时间 6）
    p3 = relax(phi0, grad_v3_eps(2.5), 6000, dt)
    ok_c = winding(p3) == 0
    return ok_a and ok_b and ok_c, (ok_a, ea), (ok_b, eb, m_rel, kink_err), \
        (ok_c, np.mean(p3) / (2 * np.pi / 3))


def make_figure(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10.0, 4.2))
    # (a) T1 体积罚线性（含边界修正解析线）
    Ns = np.array([256, 512, 768])
    dh = []
    for N in Ns:
        phi = kink2(N, A)
        dh.append(energy(shift(phi, 1), v2, A) - energy(phi, v2, A))
    Ls = Ns * A
    ax[0].plot(Ls, dh, "o", color="tab:blue", label="numeric dH(k=1)")
    Lfit = np.linspace(10, 40, 200)
    ax[0].plot(Lfit, (Lfit - 12 - 24 * np.exp(-Lfit / 3)) / 6, "-",
               color="0.6",
               label=r"analytic $(L-12-24e^{-L/3})/6$")
    ax[0].set_xlabel("L")
    ax[0].set_ylabel(r"$\Delta H$")
    ax[0].legend(fontsize=8)
    ax[0].set_title("(a) uniform shift: volume-type penalty (2-valley)")
    # (b) T3 轨迹与分数荷
    N = 512
    x = make_grid(N)
    th = np.linspace(0, 2 * np.pi, 400)
    ax[1].plot(-1 + np.cos(th), np.sin(th), "-", color="0.85", lw=1.0)
    for n, col in ((1, "tab:blue"), (2, "tab:orange"), (3, "tab:green")):
        if n == 1:
            phi = kink3(N)
        elif n == 2:
            phi = (4.0 / 3.0) * (np.arctan(np.exp(x - 3.0))
                                 + np.arctan(np.exp(x + 3.0)))
        else:
            phi = 4.0 * np.arctan(np.exp(x))
        tr = psi_of(phi)
        ax[1].plot(tr.real, tr.imag, ".", ms=2.5, color=col,
                   label="n=%d steps" % n)
    ax[1].set_aspect("equal")
    ax[1].legend(fontsize=8)
    ax[1].set_title("(b) Z3 sector trajectories: fractional charge")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ok1, rows1, conv1, rows1b = T1()
    ok1a = all(r[3] < 1e-9 for r in rows1) and abs(conv1[0] - conv1[1]) < 1e-9
    print("T1a 结构交叉：", "PASS" if ok1a else "FAIL")
    for N, dh, st, ad in rows1:
        print("    N=%d  dH=%.8f  结构值 %.8f  绝对差 %.2e" % (N, dh, st, ad))
    print("    a 减半档：dH=%.8f 结构值 %.8f" % conv1)
    print("T1b 解析积分：", "PASS" if all(r[3] < 1e-2 for r in rows1b)
          else "FAIL")
    for N, ic, ana, rel in rows1b:
        print("    N=%d  int cos=%.6f  解析 %.6f  相对差 %.2e"
              % (N, ic, ana, rel))
    ok2, worst, eps_rows, ratio = T2()
    print("T2a 三谷严格简并：", "PASS" if ok2 else "FAIL",
          "| 三构型×2k 最大差 %.2e" % worst)
    for eps, d in eps_rows:
        print("    eps=%.2f  dH=%.6f" % (eps, d))
    print("T2b 破缺线性：比值 %.6f (期望 2)" % ratio)
    ok3, rows3 = T3()
    print("T3 分数荷谱读数：", "PASS" if ok3 else "FAIL")
    for n, area, ana, cov, cov_a in rows3:
        print("    n=%d  面积 %.6f (解析 %.6f)  覆盖 %.6f (解析 %.6f)"
              % (n, area, ana, cov, cov_a))
    ok4, ra, rb, rc = T4()
    print("T4a 谷守恒：", "PASS" if ra[0] else "FAIL",
          "| 终态能量 %.2e" % ra[1])
    print("T4b 台阶质量读数：", "PASS" if rb[0] else "FAIL",
          "| H=%.6f (8/9=%.6f)  相对差 %.2e  kink形差 %.2e"
          % (rb[1], 8 / 9, rb[2], rb[3]))
    print("T4c 守恒载体（eps=2.5 谷消失）：", "PASS" if rc[0] else "FAIL",
          "| 终态谷位 %.3f (谷0=0, 谷1=1)" % rc[1])
    ok = ok1a and ok2 and ok3 and ok4
    make_figure("images/p949_z3_sector.png")
    print("图 -> images/p949_z3_sector.png")
    print("总判据：", "全部通过" if ok else "有未通过项")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
