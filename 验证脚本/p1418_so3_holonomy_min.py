#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1418 号：SO(3) 轴角标架的和乐最小验证。

模型：三个生成元 J_x,J_y,J_z（3x3 反对称，[J_i,J_j]=eps_ijk J_k）。
链接 U_x = e^{a J_z}（电磁，绕当前法线轴）、U_y = e^{b J_x}（朝向梯度，绕实轴）。
plaquette 和乐 W = U_x U_y U_x^{-1} U_y^{-1}，BCH 首项 W ≈ e^{ab J_y}。

判据：J1 分解恒等式（前置，恒真）；J2a 和乐分量 ∝ ab 三档；
J2b 偏差收敛比 4；J3 b=0 不自激发；J4 手性符号反转。

设计与理论期望见 内部草稿/判据设计-SO3轴角标架和乐最小验证（第1418号）.md
"""
import json
import os

import numpy as np

FAIL = []
RESULTS = {}


def report(tag, detail, ok):
    print("[%s] %-5s %s" % ("PASS" if ok else "FAIL", tag, detail))
    RESULTS[tag] = {"ok": bool(ok), "detail": detail}
    if not ok:
        FAIL.append(tag)


def gen(i):
    """so(3) 生成元，(J_i)_{jk} = -eps_{ijk}。"""
    J = np.zeros((3, 3))
    idx = {(0, 1): 2, (0, 2): 1, (1, 2): 0}
    sgn = {(0, 1): -1, (0, 2): 1, (1, 2): -1}
    for (j, k), m in idx.items():
        if m == i:
            J[j, k] = sgn[(j, k)]
            J[k, j] = -sgn[(j, k)]
    return J


JX, JY, JZ = gen(0), gen(1), gen(2)


def rot(axis, ang):
    """Rodrigues: e^{ang * hat} 精确式。"""
    A = axis
    return np.eye(3) + np.sin(ang) * A + (1.0 - np.cos(ang)) * (A @ A)


def log_axis_angle(W):
    """3x3 正交矩阵的轴角提取，返回 omega 向量（omega^a 为分量）。"""
    tr = np.trace(W)
    c = np.clip((tr - 1.0) / 2.0, -1.0, 1.0)
    theta = np.arccos(c)
    if theta < 1e-12:
        return np.zeros(3)
    axis = np.array([
        W[2, 1] - W[1, 2],
        W[0, 2] - W[2, 0],
        W[1, 0] - W[0, 1],
    ]) / (2.0 * np.sin(theta))
    return theta * axis


def plaquette(a, b):
    Ux = rot(JZ, a)
    Uy = rot(JX, b)
    return Ux @ Uy @ Ux.T @ Uy.T


# ---------- 冒烟检查 ----------
def smoke():
    ok = True
    for i, J in enumerate([JX, JY, JZ]):
        ok &= np.allclose(J, -J.T) and abs(np.trace(J)) < 1e-15
    ok &= np.allclose(JX @ JY - JY @ JX, JZ)
    ok &= np.allclose(JY @ JZ - JZ @ JY, JX)
    ok &= np.allclose(JZ @ JX - JX @ JZ, JY)
    Ux, Uy = rot(JZ, 0.3), rot(JX, 0.4)
    for U in (Ux, Uy):
        ok &= np.allclose(U @ U.T, np.eye(3), atol=1e-15)
        ok &= abs(np.linalg.det(U) - 1.0) < 1e-15
    ok &= np.allclose(rot(JZ, 0.0), np.eye(3))
    W = plaquette(0.1, 0.2)
    ok &= not np.allclose(W, np.eye(3), atol=1e-6)
    report("S0", "反对称/对易/正交/行列式/恒等与随机位形", ok)


# ---------- J1 分解恒等式（恒真前置） ----------
def j1():
    errs = []
    for th in [0.1, 0.3, 0.6, 0.9]:
        R = rot(JX, th)
        lhs = R @ JZ @ R.T
        rhs = np.cos(th) * JZ - np.sin(th) * JY
        errs.append(np.max(np.abs(lhs - rhs)))
    e = max(errs)
    report("J1", "分解恒等式最大误差 %.3e (<=1e-12, 恒真前置)" % e, e <= 1e-12)


# ---------- J2 和乐标度与收敛 ----------
def j2():
    pairs = [(0.1, 0.2), (0.05, 0.1), (0.02, 0.04)]
    devs = []
    for a, b in pairs:
        w = log_axis_angle(plaquette(a, b))
        ratio = w[1] / (a * b)
        dev = abs(ratio - 1.0)
        devs.append(dev)
        print("    (a,b)=(%.3f,%.3f)  omega^y=%.15e  omega^y/(ab)=%.12f" % (a, b, w[1], ratio))
    ok_a = all(d <= 0.05 for d in devs)
    report("J2a", "三档 omega^y/(ab) 偏差 %s (<=5%%)" % ["%.2e" % d for d in devs], ok_a)

    conv = devs[0] / devs[1] if devs[1] > 0 else float("inf")
    ok_b = 3.5 <= conv <= 4.5
    report("J2b", "收敛比 dev1/dev2 = %.4f (3.5~4.5)" % conv, ok_b)
    RESULTS["convergence"] = {"ratio": conv, "devs": devs}


# ---------- J3 不自激发 ----------
def j3():
    W = plaquette(0.1, 0.0)
    e = np.max(np.abs(W - np.eye(3)))
    report("J3", "b=0 时 ||W-I||max = %.3e (<=1e-15)" % e, e <= 1e-15)


# ---------- J4 手性符号 ----------
def j4():
    a, b = 0.1, 0.2
    wp = log_axis_angle(plaquette(a, b))[1]
    wm = log_axis_angle(plaquette(-a, b))[1]
    rel = abs(wp + wm) / abs(wp)
    report("J4", "omega^y(a)+omega^y(-a) 相对偏差 %.3e (<=1e-12)" % rel, rel <= 1e-12)


# ---------- 双向对表：对易子置零时 J2 必须失败 ----------
def dual_table():
    saved = globals()["JX"]
    try:
        globals()["JX"] = np.zeros((3, 3))  # 对易子置零的对照构型
        a, b = 0.1, 0.2
        w = log_axis_angle(plaquette(a, b))
        ratio = w[1] / (a * b) if abs(a * b) > 0 else float("nan")
        ok = abs(ratio - 1.0) > 0.05
        report("D1", "对易子置零对照构型 omega^y/(ab)=%.3e，J2 判据被破坏" % ratio, ok)
    finally:
        globals()["JX"] = saved


def plot():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False
        pairs = [(0.1, 0.2), (0.05, 0.1), (0.02, 0.04)]
        ab = [a * b for a, b in pairs]
        wy = [log_axis_angle(plaquette(a, b))[1] for a, b in pairs]
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        ax[0].plot(ab, wy, "o-", label=r"$\omega^y$ 读数")
        ax[0].plot(ab, ab, "k--", label=r"$ab$ 参考")
        ax[0].set_xlabel(r"$ab$")
        ax[0].set_ylabel(r"$\omega^y$")
        ax[0].set_title("和乐朝向分量按 ab 标度")
        ax[0].legend()
        devs = [abs(w / (a * b) - 1.0) for (a, b), w in zip(pairs, wy)]
        ax[1].loglog(ab, devs, "s-")
        ax[1].set_xlabel(r"$ab$")
        ax[1].set_ylabel("相对偏差")
        ax[1].set_title("偏差随 ab 下降")
        fig.tight_layout()
        out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images", "p1418_so3_holonomy.png")
        fig.savefig(out, dpi=150)
        print("图已保存:", out)
        RESULTS["figure"] = out
    except Exception as exc:  # 渲染层失败不阻塞判据
        print("绘图跳过:", exc)


def main():
    smoke()
    j1()
    j2()
    j3()
    j4()
    dual_table()
    plot()
    print("\n通过 %d / 失败 %d" % (len(RESULTS) - len(FAIL) - 2, len(FAIL)))
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p1418_results.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(RESULTS, fh, ensure_ascii=False, indent=1)
    if FAIL:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
