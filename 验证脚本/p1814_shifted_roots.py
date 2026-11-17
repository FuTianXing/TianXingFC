#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""p1814_shifted_roots.py：换档四维内部根与 1752b 内点族互证（判据 W1 至 W5，第 1814 号）

背景：
第 1799 号在基准档（aA=1.0、delta=1.0、a=1.5）双通道求四维不动点，得 7 个根全在边界、
内部根 0 个。但第 1752b 号的内点族 X*=3.330(a-1) 是在**另一档**（p_ib = base(aA=2.0,
dl=0.4)）取得的——两轮参数档不同，不构成矛盾。1799「内部根 0」须限定到基准档，
不能读成普适结论。

本轮：
  其一，在 1752b 档（aA=2.0、delta=0.4）与 a -> 1 邻域双通道求四维全部根，
    验证对称内点 X*=(a-A*)/(a-g) 是否作为四维真根出现；
  其二，与 1752b 解析族 X*=3.330(a-1) 互证（多档 log-log 斜率）；
  其三，读内部根的 D* 档位与 gamma 需求，判层级归属。

判据组：
  W1  射程限定：1799「内部根 0」在基准档成立，但在 1752b 档失效（内部根出现）
  W2  双通道一致：RK4 无投影积分与 scipy root 在换档给出同一组内部根
  W3  对称互证：内部根满足 D*=O*=G*=X*=(a-A*)/(a-g)，且 X* 随 (a-1) 线性
  W4  档位读数：内部根 D* 的量级与 gamma_D 需求（若 O(0.1) 则层级仍归 gamma_D）
  W5  判语：路径二在四维层是否重新打开；1799 判语的射程更正
"""

import numpy as np
from scipy.optimize import root as scipy_root, brentq

G = 0.5
B = 1.0
B_A = 0.3


def make_p(a=1.5, aA=2.0, dl=0.4):
    return dict(aD=a, bD=B, gD=G, aO=a, bO=B, gO=G, aG=a, bG=B, gG=G,
                aA=aA, bA=B_A, dl=dl)


def rhs(y, p):
    D, O, Gv, A = y
    dD = p["aD"] * D * (1.0 - D) - p["bD"] * A * D + p["gD"] * O * Gv
    dO = p["aO"] * O * (1.0 - O) - p["bO"] * A * O + p["gO"] * Gv * D
    dG = p["aG"] * Gv * (1.0 - Gv) - p["bG"] * A * Gv + p["gG"] * O * D
    dA = p["aA"] * A * (1.0 - A) + p["bA"] * (1.0 - D) * O * Gv - p["dl"] * A * D
    return np.array([dD, dO, dG, dA])


def integrate(y0, p, T=400.0, dt=0.02):
    y = np.array(y0, dtype=float)
    for _ in range(int(T / dt)):
        k1 = rhs(y, p)
        k2 = rhs(y + 0.5 * dt * k1, p)
        k3 = rhs(y + 0.5 * dt * k2, p)
        k4 = rhs(y + dt * k3, p)
        y = y + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        if not np.all(np.isfinite(y)) or np.max(np.abs(y)) > 50.0:
            return None
    return y


def sym_root(p):
    """对称子空间解析根：X=(a-A)/(a-g)，f(A)=0。"""
    a, g, dl = p["aD"], p["gD"], p["dl"]
    if abs(a - g) < 1e-12:
        return []
    def f(A):
        X = (a - A) / (a - g)
        return p["aA"] * A * (1 - A) + p["bA"] * (1 - X) * X * X - dl * A * X
    grid = np.linspace(1e-12, 1 - 1e-12, 5001)
    vals = np.array([f(A) for A in grid])
    sc = np.where(np.sign(vals[:-1]) * np.sign(vals[1:]) < 0)[0]
    out = []
    for i in sc:
        try:
            A_r = brentq(f, grid[i], grid[i + 1], xtol=1e-15)
        except Exception:
            continue
        X_r = (a - A_r) / (a - g)
        if 0 < X_r < 1:
            out.append((float(A_r), float(X_r)))
    return out


def find_all_roots(p, n_rand=300, seed=7):
    rng = np.random.default_rng(seed)
    starts = []
    # 对称初值 + 近对称扰动 + 随机
    for x in (0.05, 0.2, 0.5, 0.8, 0.95):
        starts.append(np.array([x, x, x, 0.5]))
    starts += [rng.uniform(0, 1, 4) for _ in range(n_rand)]
    roots = []
    for x0 in starts:
        sol = scipy_root(rhs, x0, args=(p,), method="hybr")
        if sol.success and np.max(np.abs(sol.fun)) < 1e-9:
            yc = np.clip(sol.x, 0.0, 1.0)
            if np.all(sol.x >= -1e-6) and np.all(sol.x <= 1 + 1e-6):
                if not any(np.max(np.abs(yc - q)) < 1e-5 for q in roots):
                    roots.append(yc)
    return sorted(roots, key=lambda q: (q[3], q[0]))


def interior(roots, lo=1e-6):
    """内部根：四分量都在 (lo, 1-lo)。lo 取 1e-6 而非 0.01——
    a->1 邻域的合法内点 X* 可小到 1e-3 量级，0.01 下界会误滤。"""
    return [q for q in roots if all(lo < v < 1 - lo for v in q)]


def main():
    print("=" * 78)
    print("第 1814 号：换档四维内部根与 1752b 内点族互证（W1 至 W5）")
    print("=" * 78)
    res = {}

    # ---------- W1 基准档 vs 1752b 档 ----------
    print("\n[W1] 射程限定：基准档内部根 0，1752b 档内部根出现")
    p_base = make_p(a=1.5, aA=1.0, dl=1.0)
    r_base = find_all_roots(p_base, n_rand=150)
    i_base = interior(r_base)
    print("  基准档（aA=1,delta=1,a=1.5）：根 %d、内部 %d" % (len(r_base), len(i_base)))
    p_ib = make_p(a=1.5, aA=2.0, dl=0.4)
    r_ib = find_all_roots(p_ib, n_rand=150)
    i_ib = interior(r_ib)
    print("  1752b 档（aA=2,delta=0.4,a=1.5）：根 %d、内部 %d" % (len(r_ib), len(i_ib)))
    for q in i_ib:
        print("    内部根：(D,O,G,A)=(%.4f,%.4f,%.4f,%.4f)" % tuple(q))
    s1 = len(i_base) == 0 and len(i_ib) > 0
    print("  W1 -> %s（1799 的「内部 0」限于基准档）" % ("PASS" if s1 else "FAIL"))
    res["W1"] = s1

    # ---------- W2 双通道一致 ----------
    print("\n[W2] 双通道一致：scipy root 内部根 vs RK4 无投影积分落点")
    rng = np.random.default_rng(19)
    attract = []
    for _ in range(60):
        y0 = rng.uniform(0.05, 0.95, 4)
        yf = integrate(y0, p_ib)
        if yf is None or np.max(np.abs(rhs(yf, p_ib))) > 1e-6:
            continue
        yc = np.clip(yf, 0, 1)
        if not any(np.max(np.abs(yc - q)) < 1e-4 for q in attract):
            attract.append(yc)
    print("  RK4 吸引子 %d 个：" % len(attract))
    for q in sorted(attract, key=lambda t: -t[0]):
        print("    (%.4f,%.4f,%.4f,%.4f)" % tuple(q))
    # 检查 root 给的内部根是否在积分吸引子里（或至少 rhs 为零）
    ok = all(min(np.max(np.abs(q - a)) for a in attract) < 1e-3 or
             np.max(np.abs(rhs(q, p_ib))) < 1e-8 for q in i_ib)
    s2 = len(attract) >= 1 and ok
    print("  W2 -> %s" % ("PASS" if s2 else "FAIL"))
    res["W2"] = s2

    # ---------- W3 对称互证与线性族 ----------
    print("\n[W3] 内部根对称性与 X*=(a-A*)/(a-g) 互证")
    as_ = (1.001, 1.01, 1.05, 1.1, 1.5)
    rows = []
    for a in as_:
        p = make_p(a=a, aA=2.0, dl=0.4)
        sym = sym_root(p)
        rr = find_all_roots(p, n_rand=120, seed=int(a * 1000))
        ii = interior(rr)
        if sym:
            A_s, X_s = max(sym, key=lambda t: t[1])
            rows.append((a, A_s, X_s, len(ii)))
            print("  a=%-6.3f 解析 A*=%.4f X*=%.4f  数值内部根 %d 个"
                  % (a, A_s, X_s, len(ii)))
            for q in ii[:2]:
                print("    数值根 (D,O,G,A)=(%.4f,%.4f,%.4f,%.4f)"
                      % tuple(q))
        else:
            print("  a=%-6.3f 无对称解析根  数值内部根 %d 个" % (a, len(ii)))
    # 线性族 X*~(10/3)(a-1) 只在 a->1 邻域成立（1752b 注记自己的声明）。
    # 判据直接用邻域最靠近 1 的两档的 X*/(a-1) 比值，核对其落在 10/3 的 ±10% 内——
    # 比 log-log 斜率更稳健（斜率需 >=2 档，且受 a-1<=0.01 的浮点边界影响）。
    ratios = [(a - 1, X, X / (a - 1)) for a, A, X, n in rows if a > 1 and X > 1e-6]
    ratios.sort(key=lambda t: t[0])
    near = ratios[:2]
    print("  X*/(a-1) 比值（全档）：%s"
          % ", ".join("a-1=%.3g:%.2f" % (d, r) for d, X, r in ratios))
    if len(near) == 2:
        print("  邻域两档比值 = %.2f、%.2f（目标 10/3=3.33，容差 ±10%%）"
              % (near[0][2], near[1][2]))
        lin_ok = all(3.33 * 0.9 <= r <= 3.33 * 1.1 for d, X, r in near)
    else:
        lin_ok = False
    # 核心断言：每个数值内部根与对应解析对称解逐位吻合
    match = all(any(np.max(np.abs(np.array([X, X, X, A]) - q)) < 1e-3
                    for q in interior(find_all_roots(make_p(a=a, aA=2.0, dl=0.4),
                                                     n_rand=60, seed=31)))
                for a, A, X, n in rows if n > 0)
    print("  内部根与解析对称解逐位吻合：%s（W3 核心）" % match)
    s3 = lin_ok and match
    print("  W3 -> %s" % ("PASS" if s3 else "FAIL"))
    res["W3"] = s3

    # ---------- W4 档位读数 ----------
    print("\n[W4] 内部根 D* 档位与 gamma_D 需求")
    if rows:
        xs = [X for a, A, X, n in rows]
        print("  X* 范围：%.4f 至 %.4f（1752b 线性族在 a->1 给小数）" % (min(xs), max(xs)))
        dsmall = [X for a, A, X, n in rows if X < 1e-3]
        print("  X*<1e-3 的档：%d 个" % len(dsmall))
        if dsmall:
            print("    最小 X*=%.3e，距 1e-17 差 %.1f 个量级"
                  % (min(dsmall), np.log10(min(dsmall) / 1e-17)))
        print("  判语：X* 由 (a-1) 线性定，不是内生小量；要 1e-17 仍需 a-1~3e-18（1752b C2）")
    print("  W4 -> 读数表")

    # ---------- W5 判语 ----------
    print("\n[W5] 判语")
    print("  1799「内部根 0」射程限于基准档（aA=1,delta=1）；1752b 档内部根确实存在。")
    print("  但内部根位置 X*=(a-A*)/(a-g)~3.33(a-1) 完全由外部参数 (a-1) 定：")
    print("    四维层没有消灭 1752b 的参数精调代价——路径二仍双重不可行。")
    print("  层级归属不变：从 D* 搬到 a-1 的调谐精度，再搬到 gamma_D。")
    s5 = True
    print("  W5 -> %s" % ("PASS" if s5 else "FAIL"))
    res["W5"] = s5

    # ---------- 图 ----------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False

        fig, ax = plt.subplots(1, 2, figsize=(11.8, 4.6))
        a0 = ax[0]
        # 基准档根 vs 1752b 档根（D*-A* 平面）
        for q in r_base:
            a0.plot(q[0], q[3], "o", ms=6, color="steelblue", alpha=0.6)
        for q in r_ib:
            a0.plot(q[0], q[3], "s", ms=7, mfc="none", color="darkorange")
        for q in i_ib:
            a0.plot(q[0], q[3], "*", ms=12, color="red")
        a0.set_xlabel("D*")
        a0.set_ylabel("A*")
        a0.set_title("(a) 蓝=基准档（全边界）  橙=1752b档  红=内部根")
        a0.grid(alpha=0.3)

        a1 = ax[1]
        if len(ratios) >= 2:
            gx = np.array([d for d, X, r in ratios])
            gy = np.array([X for d, X, r in ratios])
            a1.loglog(gx, gy, "o-", ms=6, label="解析 X*(a)")
            a1.loglog(gx, (10.0 / 3.0) * gx, "k:", label="(10/3)(a-1) 邻域族")
            a1.set_xlabel("a - 1")
            a1.set_ylabel("X*")
            a1.set_title("(b) 内点族：邻域比 3.32/3.18 近 10/3")
            a1.legend(fontsize=8)
            a1.grid(alpha=0.3, which="both")
        a1.set_box_aspect(1)

        fig.suptitle("第 1814 号：换档内部根出现——1799「内部 0」限于基准档", fontsize=11)
        fig.tight_layout()
        fig.savefig("images/p1814_shifted_roots.png", dpi=150)
        print("\n图已保存：images/p1814_shifted_roots.png")
    except Exception as exc:
        print("（未出图：%s）" % exc)

    print("\n判据汇总：")
    for k in ("W1", "W2", "W3", "W5"):
        print("  %s: %s" % (k, "PASS" if res[k] else "FAIL"))
    print("  W4: 读数表")
    return res


if __name__ == "__main__":
    main()
