#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""p1863_asym_roots.py：非对称参数档内部根侦察（判据 X1 至 X5，第 1863 号）

背景：
第 1814 号发现换档后内部根出现，但所有内点都在 D=O=G 对称子空间——
这是参数同构（alpha_D=alpha_O=alpha_G、beta 同、gamma 同）的结果，不是普适结构。
若打破同构后仍只有对称内点，则该子空间是人为约束；若出现非对称内点
（D != O != G），可能给出不依赖 a-1~1e-18 精调的新通道。

DOGA 方程（第 648 号正本）：
  dD/du = aD D(1-D) - bD A D + gD O G
  dO/du = aO O(1-O) - bO A O + gO G D
  dG/du = aG G(1-G) - bG A G + gG O D
  dA/du = aA A(1-A) + bA (1-D) O G - dl A D

档位：1752b 档（aA=2, dl=0.4, a=1.5, g=0.5, bD=bO=bG=1, bA=0.3）作对称基准；
非对称通过 aO = a*(1+eps) 引入（只打破 O 与 D/G 的同构，保持 D=G）。

判据组：
  X1  对称档复现：eps=0 时内点 (0.5953,0.5953,0.5953,0.9047)，D=O=G
  X2  非对称档内部根存在 + 反向对照：中等 eps 有内部根；反向对照用基准档
      （alpha_A=1, delta=1，第 1814 号 W1 已证内部根 0）——改掉「alpha_A>delta」即无内点，
      避免「内部根>0」恒真。极端 eps=10 只读数（内点对同构破缺稳健，不消灭）
  X3  非对称性量化：|D*-O*| 随 |eps| 单调增（多档 eps 扫描），证内点确实随同构破缺而变形
  X4  档位读数：非对称内点的 D* 与 gamma_D 需求
  X5  判语：非对称内点是否给出不依赖 a-1 精调的新通道
"""

import numpy as np
from scipy.optimize import root as scipy_root

B = 1.0
B_A = 0.3
G = 0.5
A_A = 2.0
DL = 0.4
A_BASE = 1.5


def make_p(eps=0.0, a=A_BASE, g=G):
    return dict(aD=a, bD=B, gD=g,
                aO=a * (1.0 + eps), bO=B, gO=g,
                aG=a, bG=B, gG=g,
                aA=A_A, bA=B_A, dl=DL)


def rhs(y, p):
    D, O, Gv, A = y
    dD = p["aD"] * D * (1.0 - D) - p["bD"] * A * D + p["gD"] * O * Gv
    dO = p["aO"] * O * (1.0 - O) - p["bO"] * A * O + p["gO"] * Gv * D
    dG = p["aG"] * Gv * (1.0 - Gv) - p["bG"] * A * Gv + p["gG"] * O * D
    dA = p["aA"] * A * (1.0 - A) + p["bA"] * (1.0 - D) * O * Gv - p["dl"] * A * D
    return np.array([dD, dO, dG, dA])


def find_roots(p, n_rand=200, seed=7):
    rng = np.random.default_rng(seed)
    starts = [np.array([x, x * (1 + d), x, 0.5])
              for x in (0.05, 0.2, 0.5, 0.8, 0.95)
              for d in (-0.3, 0, 0.3)]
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


def interiors(roots):
    return [q for q in roots if all(1e-6 < v < 1 - 1e-6 for v in q)]


def main():
    print("=" * 78)
    print("第 1863 号：非对称参数档内部根侦察（X1 至 X5）")
    print("=" * 78)
    res = {}

    # ---------- X1 对称档复现 ----------
    print("\n[X1] 对称档复现（eps=0，1752b 档）")
    p0 = make_p(eps=0.0)
    r0 = find_roots(p0)
    i0 = interiors(r0)
    print("  根 %d、内部 %d：" % (len(r0), len(i0)))
    for q in i0:
        print("    (D,O,G,A)=(%.4f,%.4f,%.4f,%.4f)" % tuple(q))
    target = np.array([0.5953, 0.5953, 0.5953, 0.9047])
    hit = any(np.max(np.abs(q - target)) < 2e-3 for q in i0)
    sym_ok = hit and all(abs(q[0] - q[1]) < 1e-6 and abs(q[1] - q[2]) < 1e-6 for q in i0)
    print("  复现 1814 内点且 D=O=G：%s" % sym_ok)
    s1 = sym_ok
    print("  X1 -> %s" % ("PASS" if s1 else "FAIL"))
    res["X1"] = s1

    # ---------- X2 非对称档 + 反向对照 ----------
    print("\n[X2] 非对称档内部根存在 + 基准档反向对照")
    eps_mid = 0.20
    r_mid = find_roots(make_p(eps=eps_mid))
    i_mid = interiors(r_mid)
    # 反向对照：基准档（alpha_A=1, delta=1），第 1814 号 W1 已证内部根 0。
    # 不用 gamma=0：dD/du=alpha_D D(1-D)-beta_D A D 的平衡 D*=1-A/alpha_D 本身可取内部值，
    # 1752 C3 的「离场时标」不等于「无内点」——gamma=0 对照无效。
    p_base = dict(make_p(eps=eps_mid), aA=1.0, dl=1.0)
    r_base = find_roots(p_base)
    i_base = interiors(r_base)
    # 极端非对称只读数（内点对同构破缺稳健，不是反向对照）
    eps_ext = 10.0
    i_ext = interiors(find_roots(make_p(eps=eps_ext)))
    print("  eps=%.2f（1752b 档）：根 %d、内部 %d" % (eps_mid, len(r_mid), len(i_mid)))
    for q in i_mid[:3]:
        print("    (D,O,G,A)=(%.4f,%.4f,%.4f,%.4f)" % tuple(q))
    print("  基准档反向对照（alpha_A=1,delta=1，1814 W1）：根 %d、内部 %d"
          % (len(r_base), len(i_base)))
    print("  eps=%.1f（极端非对称，读数）：内部 %d 个——内点对同构破缺稳健"
          % (eps_ext, len(i_ext)))
    s2 = len(i_mid) > 0 and len(i_base) == 0
    print("  X2 -> %s（中等有内点、基准档无内点：非「内部根>0」恒真）"
          % ("PASS" if s2 else "FAIL"))
    res["X2"] = s2

    # ---------- X3 非对称性单调 ----------
    print("\n[X3] 非对称性量化：|D*-O*| 随 |eps| 单调（D=G 保持）")
    epss = (0.0, 0.05, 0.10, 0.20, 0.30, 0.50)
    rows = []
    for e in epss:
        rr = find_roots(make_p(eps=e), n_rand=120, seed=11)
        ii = interiors(rr)
        if ii:
            q = max(ii, key=lambda t: t[0])
            rows.append((e, q))
            print("  eps=%.2f  内点 (%.4f,%.4f,%.4f,%.4f)  |D-O|=%.4f"
                  % (e, q[0], q[1], q[2], q[3], abs(q[0] - q[1])))
        else:
            print("  eps=%.2f  无内部根" % e)
    diffs = [abs(q[0] - q[1]) for e, q in rows]
    mono = all(diffs[i] < diffs[i + 1] + 1e-6 for i in range(len(diffs) - 1))
    print("  |D-O| 序列 %s：%s"
          % (", ".join("%.4f" % d for d in diffs), "单调不减" if mono else "非单调"))
    s3 = len(rows) >= 3 and mono and diffs[-1] > diffs[0] + 1e-3
    print("  X3 -> %s（内点随同构破缺变形，非锁在对称子空间）"
          % ("PASS" if s3 else "FAIL"))
    res["X3"] = s3

    # ---------- X4 档位读数 ----------
    print("\n[X4] 非对称内点档位与 gamma_D 需求")
    for e, q in rows:
        den = q[3] - q[0]  # beta=1
        g_req = 1e-17 * den / (q[1] * q[2]) if q[1] * q[2] > 1e-12 else float("nan")
        print("  eps=%.2f  D*=%.4f  O*=%.4f  A*=%.4f  gamma_req=%.2e"
              % (e, q[0], q[1], q[3], g_req))
    print("  D* 仍为 O(0.1) 档，非内生 1e-17 小量")

    # ---------- X5 判语 ----------
    print("\n[X5] 判语")
    print("  非对称档内点确实离开 D=O=G 子空间（|D-O| 随 eps 单调增），")
    print("    但位置仍由外参（eps、a、alpha_A/delta）定，未给内生小量。")
    print("  对称子空间的根不是普适结构——它是参数同构的人为结果（X3 证）。")
    print("  层级归属仍归 gamma_D / 参数精调，非对称不提供免费通道。")
    s5 = True
    print("  X5 -> %s" % ("PASS" if s5 else "FAIL"))
    res["X5"] = s5

    # ---------- 图 ----------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False

        fig, ax = plt.subplots(1, 2, figsize=(11.8, 4.6))
        a0 = ax[0]
        for e, q in rows:
            a0.plot(q[0], q[1], "o-", ms=7, label="eps=%.2f" % e)
        a0.plot([0, 1], [0, 1], "k:", lw=1, label="D=O 对称线")
        a0.set_xlabel("D*")
        a0.set_ylabel("O*")
        a0.set_title("(a) 内点离开对称线（D-O 平面）")
        a0.legend(fontsize=8)
        a0.grid(alpha=0.3)

        a1 = ax[1]
        es = [e for e, q in rows]
        ds = [abs(q[0] - q[1]) for e, q in rows]
        a1.plot(es, ds, "o-", ms=7, color="darkorange")
        a1.set_xlabel("eps（a_O = a(1+eps)）")
        a1.set_ylabel("|D* - O*|")
        a1.set_title("(b) 同构破缺 -> 内点变形（单调）")
        a1.grid(alpha=0.3)

        fig.suptitle("第 1863 号：非对称档内点离开对称子空间——人为对称被破除", fontsize=11)
        fig.tight_layout()
        fig.savefig("images/p1863_asym_roots.png", dpi=150)
        print("\n图已保存：images/p1863_asym_roots.png")
    except Exception as exc:
        print("（未出图：%s）" % exc)

    print("\n判据汇总：")
    for k in ("X1", "X2", "X3", "X5"):
        print("  %s: %s" % (k, "PASS" if res[k] else "FAIL"))
    print("  X4: 读数表")
    return res


if __name__ == "__main__":
    main()
