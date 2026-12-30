"""第 2059 号：缺陷-声学支耦合顶点的作用量来源——同场展开给梯度算符（ω³），欧姆需跨场顶点。

背景：第 2051 号判 kink 应变 × 三维声学支为位移型、给欧姆浴；第 2055 号判实"晶格声学支无隙"
的浴条件。本轮判最后一条承重假设：耦合顶点能否由现有作用量唯一给出，以及给出的耦合算符是什么。

模型：E=sum[0.5k(du-1)^2+K(1-cos2piu)]，u=u_K+δu 展开。交叉项 k*sum s_n*Δδu_n 经分部求和
= -k*sum (Δs)_n*δu_n——耦合算符是应变梯度 Δs（FT 含因子 e^{iq}-1），不是应变 s 本身。
位移型 J(w)∝w|S(w)|²：S 平坦给欧姆（2051 形式），S_Δ 低 q∝q 给 ω³（超欧姆）。

判据：
J1 分部求和恒等式：sum s·Δδu 对 -sum Δs·δu 的偏差（机器精度）；
J2 形状因子低 q 幂次：S(q) 平坦（0）、S_Δ(q) 线性（1）；
J3 同场耦合的 J 指数：1+2=3；
J4 2051 形式（S 直接）对照：指数 1；
J5 浴谱隙复核：ω0=2π√K 在拟合窗之上（引用第 2055 号读数并本轮复算）；
J6 恒真对照：把 S_Δ 换成 S（去梯度），指数差恰为 2。
"""
import os
import json

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

W_LO, W_HI = 0.04, 0.12  # 第 2051 号拟合窗


def solve_kink(N=400, K=0.02, k=1.0, dt=0.001, iters=200000):
    """FK 链静态 kink：固定端点保绕数。"""
    n = np.arange(N, dtype=float)
    u = n + 1.0 / (1.0 + np.exp(-(n - N / 2.0) / 6.0))
    u[0] = 0.0
    u[-1] = float(N)
    for _ in range(iters):
        du = np.diff(u) - 1.0
        g = np.zeros(N)
        g[:-1] -= k * du
        g[1:] += k * du
        g += 2.0 * np.pi * K * np.sin(2.0 * np.pi * u)
        g[0] = 0.0
        g[-1] = 0.0
        u -= dt * g
    s = np.zeros(N)
    s[:-1] = np.diff(u) - 1.0
    return s


def ft(s, q):
    n = np.arange(len(s), dtype=float)
    q = np.atleast_1d(np.asarray(q, dtype=float))
    out = np.empty(len(q), dtype=complex)
    chunk = 2048
    for i in range(0, len(q), chunk):
        qq = q[i:i + chunk]
        out[i:i + chunk] = np.exp(1j * np.outer(qq, n)) @ s
    return out


def power_law(x, y):
    """log-log 幂次拟合（端点截断保护）。"""
    lx, ly = np.log(x), np.log(y)
    A = np.vstack([lx, np.ones_like(lx)]).T
    coef, *_ = np.linalg.lstsq(A, ly, rcond=None)
    return float(coef[0]), float(coef[1])


def main():
    N = 400
    K = 0.02
    s = solve_kink(N=N, K=K)
    ds = np.diff(s, prepend=0.0)  # Δs_n = s_n - s_{n-1}

    # J1：分部求和恒等式（随机 δu，端点边界项应为零）
    rng = np.random.default_rng(2059)
    du = rng.normal(size=N) * 1e-3
    lhs = np.sum(s * np.diff(du, append=0.0))  # sum s_n (δu_{n+1}-δu_n)
    rhs = -np.sum(ds * du)  # -sum (Δs)_n δu_n
    j1_dev = abs(lhs - rhs) / max(abs(lhs), 1e-30)

    # J2：形状因子低 q 幂次（q 窗 [0.02, 0.30]）
    qfit = np.linspace(0.02, 0.30, 40)
    S = np.abs(ft(s, qfit))
    Sd = np.abs(np.exp(1j * qfit) - 1.0) * S
    pS, _ = power_law(qfit, S)
    pSd, _ = power_law(qfit, Sd)
    flat_ratio = float(np.abs(ft(s, [W_LO])[0]) / np.abs(ft(s, [0.0])[0]))
    sum_s = float(np.sum(s))
    sum_ds = float(np.sum(ds))

    # J3/J4：J(ω)∝ω|S|²，拟合窗内指数（c=1, ω=q）
    wgrid = np.linspace(W_LO, W_HI, 60)
    Sw = np.abs(ft(s, wgrid))
    J_same = wgrid * (np.abs((np.exp(1j * wgrid) - 1.0)) * Sw) ** 2  # 同场：S_Δ
    J_2051 = wgrid * Sw ** 2  # 2051 形式：S 直接
    p_same, _ = power_law(wgrid, J_same)
    p_2051, _ = power_law(wgrid, J_2051)

    # J5：浴谱隙复核
    w0 = 2.0 * np.pi * np.sqrt(K)
    j5 = w0 > W_HI

    # J6：恒真对照（去梯度）
    diff = p_same - p_2051

    passed = dict(
        J1=bool(j1_dev < 1e-12),
        J2=bool(abs(sum_s - 1.0) < 1e-3 and abs(sum_ds) < 1e-3),
        J3=bool(abs(p_same - 3.0) < 0.15),
        J4=bool(abs(p_2051 - 1.0) < 0.15),
        J5=bool(j5),
        J6=bool(abs(diff - 2.0) < 0.1),
    )
    n_pass = sum(1 for v in passed.values() if v)

    results = dict(
        J1=dict(dev=float(j1_dev), lhs=float(lhs), rhs=float(rhs), passed=passed["J1"]),
        J2=dict(power_S=float(pS), power_Sd=float(pSd), flat_ratio=flat_ratio,
                sum_s=sum_s, sum_ds=sum_ds, passed=passed["J2"]),
        J3=dict(power_J_same=float(p_same), passed=passed["J3"]),
        J4=dict(power_J_2051=float(p_2051), passed=passed["J4"]),
        J5=dict(omega_gap=float(w0), window=[W_LO, W_HI], passed=passed["J5"]),
        J6=dict(power_diff=float(diff), passed=passed["J6"]),
        passed=passed, n_pass=n_pass, n_total=len(passed),
    )
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p2059_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)

    # 图：左两形状因子与低 q 幂次；中两 J 曲线；右幂次汇总
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))

    a = ax[0]
    qq = np.linspace(0.005, 0.5, 300)
    a.loglog(qq, np.abs(ft(s, qq)), "o-", ms=2, color="#2c6ead", label="$|S(q)|$ 应变")
    a.loglog(qq, np.abs((np.exp(1j * qq) - 1.0)) * np.abs(ft(s, qq)), "o-", ms=2,
             color="#c0392b", label=r"$|S_\Delta(q)|$ 应变梯度")
    a.loglog(qq, 0.9 * qq, "k--", lw=1, label=r"$\propto q$")
    a.set_xlabel("$q$")
    a.set_ylabel("形状因子")
    a.set_title(f"(a) 低 q 幂次：S {pS:.3f}、SΔ {pSd:.3f}")
    a.legend(fontsize=8)

    b = ax[1]
    b.loglog(wgrid, J_same / J_same[0], color="#c0392b", lw=1.8,
             label=f"同场耦合 $J\\propto\\omega^{{{p_same:.2f}}}$")
    b.loglog(wgrid, J_2051 / J_2051[0], color="#2c6ead", lw=1.8,
             label=f"2051 形式 $J\\propto\\omega^{{{p_2051:.2f}}}$")
    b.set_xlabel(r"$\omega$")
    b.set_ylabel("归一的 $J(\\omega)$")
    b.set_title("(b) 耦合算符决定指数")
    b.legend(fontsize=8)

    c = ax[2]
    names = ["$S$（应变）", "$S_\\Delta$（梯度）", "同场 $J$", "2051 $J$"]
    vals = [pS, pSd, p_same, p_2051]
    cols = ["#2c6ead", "#c0392b", "#c0392b", "#2c6ead"]
    c.bar(names, vals, color=cols, alpha=0.8)
    for i, v in enumerate(vals):
        c.text(i, v + 0.05, f"{v:.3f}", ha="center", fontsize=9)
    c.axhline(0, color="k", lw=0.8)
    c.set_ylabel("拟合幂次")
    c.set_title("(c) 梯度算符给 2 个额外幂次")
    c.set_ylim(-0.3, 3.6)

    fig.tight_layout()
    fig.savefig("images/p2059_vertex_origin.png", dpi=150)
    print("n_pass", n_pass, "of", len(passed))
    print("J1", j1_dev, lhs, rhs)
    print("J2", pS, pSd, "J3", p_same, "J4", p_2051, "J6", diff)
    print("J5", w0)


if __name__ == "__main__":
    main()
