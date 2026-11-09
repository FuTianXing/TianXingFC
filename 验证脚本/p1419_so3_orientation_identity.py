#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1419 号：SO(3) 朝向分量的规范身份构型层。

2D 格点，链接 U_mu = E_mu O_mu：
  O_mu = e^{(d_mu theta) J_x}            纯梯度朝向链接
  E_mu = e^{a (cos theta J_z - sin theta J_y)}   电磁链接，绕当前法线轴
U(1) 规范变换 g_n = e^{phi_n J_z}，检验纯朝向分量能否被消除。

判据：J1 规范不变性（恒真前置）；J2 纯朝向不可消；D1 纯 U(1) 可消（对照）；
J3a 可分离 theta 的 plaquette 为零；J3b 不可分离 theta 的 plaquette 轴角 = 二阶差分；
J4 完整构型下 J_y 分量随 theta0 标度。

设计与理论期望见 内部草稿/判据设计-SO3朝向分量的规范身份构型层（第1419号）.md
"""
import json
import os

import numpy as np
from scipy.optimize import least_squares

FAIL = []
RESULTS = {}


def report(tag, detail, ok):
    print("[%s] %-5s %s" % ("PASS" if ok else "FAIL", tag, detail))
    RESULTS[tag] = {"ok": bool(ok), "detail": detail}
    if not ok:
        FAIL.append(tag)


JX = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
JY = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
JZ = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])


def rot(axis, ang):
    return np.eye(3) + np.sin(ang) * axis + (1.0 - np.cos(ang)) * (axis @ axis)


def log_axis_angle(W):
    tr = np.trace(W)
    c = np.clip((tr - 1.0) / 2.0, -1.0, 1.0)
    theta = np.arccos(c)
    if theta < 1e-14:
        return np.zeros(3)
    axis = np.array([W[2, 1] - W[1, 2], W[0, 2] - W[2, 0], W[1, 0] - W[0, 1]])
    axis /= (2.0 * np.sin(theta))
    return theta * axis


def theta_field(N, kind, theta0=0.0, L=None):
    L = L or (N - 1)
    th = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            if kind == "lin_x":
                th[i, j] = theta0 * i / L
            elif kind == "prod_xy":
                th[i, j] = i * j / (L * L)
            elif kind == "lin_y":
                th[i, j] = theta0 * j / L
    return th


def links(N, th, a=0.0, orientation=True, em=True):
    """返回 Ux,Uy 两个 (N,N,3,3) 数组。"""
    Ux = np.zeros((N, N, 3, 3))
    Uy = np.zeros((N, N, 3, 3))
    for i in range(N):
        for j in range(N):
            ip, jp = (i + 1) % N, (j + 1) % N
            for mu, U, (di, dj) in ((0, Ux, (1, 0)), (1, Uy, (0, 1))):
                n = (i, j)
                n2 = ((i + di) % N, (j + dj) % N)
                U[n] = np.eye(3)
                if orientation:
                    U[n] = U[n] @ rot(JX, th[n2] - th[i, j])
                if em:
                    ang = a
                    axis = np.cos(th[i, j]) * JZ - np.sin(th[i, j]) * JY
                    U[n] = rot(axis, ang) @ U[n]
    return Ux, Uy


def plaquette(Ux, Uy, N, i, j):
    a = Ux[i, j]
    b = Uy[(i + 1) % N, j]
    c = Ux[i, (j + 1) % N].T
    d = Uy[i, j].T
    return a @ b @ c @ d


def gauge_transform(Ux, Uy, phi, N):
    """U_mu(n) -> g_n U_mu(n) g_{n+mu}^{-1}, g_n = e^{phi_n J_z}。"""
    Vx = np.zeros_like(Ux)
    Vy = np.zeros_like(Uy)
    g = np.zeros((N, N, 3, 3))
    for i in range(N):
        for j in range(N):
            g[i, j] = rot(JZ, phi[i, j])
    for i in range(N):
        for j in range(N):
            ip, jp = (i + 1) % N, (j + 1) % N
            Vx[i, j] = g[i, j] @ Ux[i, j] @ g[ip, j].T
            Vy[i, j] = g[i, j] @ Uy[i, j] @ g[i, jp].T
    return Vx, Vy


def link_residual(Ux, Uy, N):
    return np.concatenate([(Ux - np.eye(3)).ravel(), (Uy - np.eye(3)).ravel()])


def minimize_links(Ux0, Uy0, N):
    x0 = np.zeros(N * N)

    def fun(x):
        phi = x.reshape(N, N)
        Vx, Vy = gauge_transform(Ux0, Uy0, phi, N)
        return link_residual(Vx, Vy, N)

    res = least_squares(fun, x0, method="lm", max_nfev=4000)
    r0 = np.linalg.norm(link_residual(Ux0, Uy0, N))
    r1 = np.linalg.norm(res.fun)
    return r0, r1


def smoke():
    ok = True
    for J in (JX, JY, JZ):
        ok &= np.allclose(J, -J.T) and abs(np.trace(J)) < 1e-15
    ok &= np.allclose(JX @ JY - JY @ JX, JZ)
    ok &= np.allclose(JY @ JZ - JZ @ JY, JX)
    ok &= np.allclose(JZ @ JX - JX @ JZ, JY)
    N = 6
    th = theta_field(N, "lin_y", theta0=0.3)
    Ux, Uy = links(N, th, a=0.1)
    for U in (Ux, Uy):
        ok &= np.allclose(U @ U.transpose(0, 1, 3, 2), np.eye(3), atol=1e-12)
        ok &= np.allclose(np.linalg.det(U), 1.0, atol=1e-12)
    W = plaquette(Ux, Uy, N, 0, 0)
    ok &= -1.0 <= np.trace(W) <= 3.0 + 1e-12
    report("S0", "生成元/对易/链接正交/行列式/W 迹域", ok)


def j1():
    N = 6
    th = theta_field(N, "lin_y", theta0=0.3)
    Ux, Uy = links(N, th, a=0.1)
    rng = np.random.default_rng(0)
    phi = rng.normal(0, 0.3, (N, N))
    Vx, Vy = gauge_transform(Ux, Uy, phi, N)
    err = 0.0
    for i in range(N):
        for j in range(N):
            err = max(err, abs(np.trace(plaquette(Ux, Uy, N, i, j)) - np.trace(plaquette(Vx, Vy, N, i, j))))
    report("J1", "规范变换前后 TrW 最大变化 %.3e (<=1e-12, 恒真前置)" % err, err <= 1e-12)


def j2_d1():
    N = 6
    th = theta_field(N, "lin_y", theta0=0.4)
    Ux, Uy = links(N, th, a=0.0, orientation=True, em=False)
    r0, r1 = minimize_links(Ux, Uy, N)
    ratio = r1 / r0
    report("J2", "纯朝向构型残差比 %.6f (>0.1, 不可消)" % ratio, ratio > 0.1)

    # 纯 U(1) 纯规范构型：由随机 phi0 生成 U_mu = g_{n+mu} g_n^{-1}，周期边界自洽，
    # 最小化从 phi=0 出发应恢复到 I（残差 -> 0）。
    rng = np.random.default_rng(1)
    phi0 = rng.normal(0.0, 0.5, (N, N))
    g0 = np.zeros((N, N, 3, 3))
    for i in range(N):
        for j in range(N):
            g0[i, j] = rot(JZ, phi0[i, j])
    Ux2 = np.zeros((N, N, 3, 3))
    Uy2 = np.zeros((N, N, 3, 3))
    for i in range(N):
        for j in range(N):
            Ux2[i, j] = g0[(i + 1) % N, j] @ g0[i, j].T
            Uy2[i, j] = g0[i, (j + 1) % N] @ g0[i, j].T
    r0b, r1b = minimize_links(Ux2, Uy2, N)
    ratio_b = r1b / r0b if r0b > 0 else 0.0
    report("D1", "纯 U(1) 纯规范构型残差比 %.3e (<1e-8, 可消)" % ratio_b, ratio_b < 1e-8)


def j3():
    # J3a：纯梯度链接绕固定轴 JX，标量角可加，plaquette 恒为 I（两档 theta 场）。
    for L in (8, 16):
        N = L + 1
        for kind in ("lin_x", "prod_xy"):
            th = theta_field(N, kind, theta0=1.0, L=L)
            Ux, Uy = links(N, th, a=0.0, orientation=True, em=False)
            e = max(np.max(np.abs(plaquette(Ux, Uy, N, i, j) - np.eye(3))) for i in range(L) for j in range(L))
            report("J3a-%s-L%d" % (kind, L), "固定轴纯梯度 ||W-I||max = %.3e (<=1e-15)" % e, e <= 1e-15)

    # J3b：转轴随 theta 倾斜（hat n = cos th JX + sin th JY），theta 取不可分离场
    # theta = theta0 * i*j/L^2，两个方向都有非零角且轴随位置变，plaquette 非零。
    def tilted(theta0, L=8):
        N = L + 1
        th = np.zeros((N, N))
        for i in range(N):
            for j in range(N):
                th[i, j] = theta0 * i * j / (L * L)
        Ux = np.zeros((N, N, 3, 3))
        Uy = np.zeros((N, N, 3, 3))
        for i in range(N):
            for j in range(N):
                ip, jp = (i + 1) % N, (j + 1) % N
                axis = np.cos(th[i, j]) * JX + np.sin(th[i, j]) * JY
                Ux[i, j] = rot(axis, th[ip, j] - th[i, j])
                Uy[i, j] = rot(axis, th[i, jp] - th[i, j])
        vals = [np.linalg.norm(log_axis_angle(plaquette(Ux, Uy, N, i, j))) for i in range(L) for j in range(L)]
        return np.mean(vals)

    v0, v1, v2 = tilted(0.0), tilted(0.3), tilted(0.6)
    print("    tilted: theta0=0 %.3e; 0.3 %.3e; 0.6 %.3e" % (v0, v1, v2))
    ratio = v2 / v1 if v1 > 0 else float("inf")
    ok = v0 <= 1e-15 and v1 > 1e-5 and 3.5 <= ratio <= 4.5
    report("J3b", "转轴随 theta 倾：零点 %.3e，两档 %.3e/%.3e 比值 %.3f (theta0^2 标度)" % (v0, v1, v2, ratio), ok)


def j4():
    N = 8
    ys, thetas = [], []
    for t0 in (0.2, 0.4):
        th = theta_field(N, "lin_y", theta0=t0)
        Ux, Uy = links(N, th, a=0.1)
        vals = [log_axis_angle(plaquette(Ux, Uy, N, i, j))[1] for i in range(1, N - 1) for j in range(1, N - 1)]
        ys.append(np.mean(vals))
        thetas.append(t0)
    ratio = ys[1] / ys[0]
    expect = np.sin(thetas[1]) / np.sin(thetas[0])
    dev = abs(ratio - expect) / expect
    print("    theta0=%.1f Jy=%.6e; theta0=%.1f Jy=%.6e; 比值=%.6f 对 sin比=%.6f"
          % (thetas[0], ys[0], thetas[1], ys[1], ratio, expect))
    report("J4a", "J_y 两档比值对 sin 比偏差 %.3e (<=5%%)" % dev, dev <= 0.05)

    th0 = np.zeros((N, N))
    Ux, Uy = links(N, th0, a=0.1)
    e = max(abs(log_axis_angle(plaquette(Ux, Uy, N, i, j))[1]) for i in range(N) for j in range(N))
    report("J4b", "theta0=0 时 |J_y|max = %.3e (<=1e-15)" % e, e <= 1e-15)


def plot():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False
        N = 8
        t0s = np.linspace(0.0, 0.6, 7)
        jy = []
        for t0 in t0s:
            th = theta_field(N, "lin_y", theta0=t0)
            Ux, Uy = links(N, th, a=0.1)
            v = [log_axis_angle(plaquette(Ux, Uy, N, i, j))[1] for i in range(1, N - 1) for j in range(1, N - 1)]
            jy.append(np.mean(v))
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        ax[0].plot(t0s, jy, "o-", label=r"$J_y$ 分量")
        ax[0].plot(t0s, jy[1] / np.sin(t0s[1]) * np.sin(t0s), "k--", label=r"$\sin\theta_0$ 参考")
        ax[0].set_xlabel(r"$\theta_0$")
        ax[0].set_ylabel(r"$\omega^y$")
        ax[0].set_title("和乐朝向分量随背景标度")
        ax[0].legend()
        N2 = 6
        th = theta_field(N2, "lin_y", theta0=0.4)
        Ux, Uy = links(N2, th, a=0.0, orientation=True, em=False)
        r0, r1 = minimize_links(Ux, Uy, N2)
        Ux2, Uy2 = links(N2, np.zeros((N2, N2)), a=0.3, orientation=False, em=True)
        r0b, r1b = minimize_links(Ux2, Uy2, N2)
        ax[1].bar([0, 1], [r1 / r0, r1b / r0b], color=["tab:red", "tab:blue"])
        ax[1].set_xticks([0, 1])
        ax[1].set_xticklabels(["纯朝向", "纯 U(1)"])
        ax[1].set_ylabel("残余/初始")
        ax[1].set_title("U(1) 规范最小化后残差比")
        fig.tight_layout()
        out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images", "p1419_orientation_identity.png")
        fig.savefig(out, dpi=150)
        print("图已保存:", out)
        RESULTS["figure"] = out
    except Exception as exc:
        print("绘图跳过:", exc)


def main():
    smoke()
    j1()
    j2_d1()
    j3()
    j4()
    plot()
    print("\n通过 %d / 失败 %d" % (len(RESULTS) - len(FAIL) - 2, len(FAIL)))
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p1419_results.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(RESULTS, fh, ensure_ascii=False, indent=1)
    if FAIL:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
