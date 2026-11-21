# -*- coding: utf-8 -*-
"""第 1884 号：卡口甲侦察——两条动量接口的谱同一对表与恒真哨兵。

判据 S0..S4 先于实现写定于
理论攻坚/卡口甲侦察方案：两条动量接口的谱同一对表与恒真哨兵（第1884号）.md
（S5 源侧/模型档逐点分账因需第436号E×B构造，本轮诚实删项、登记下一轮缺口）

复用第 834 号谱同一协议（波动刚度 L 经差分投影 P=AMP·B·L·B^T 与
plaquette 刚度 M=R^T·R 的非零谱逐值同一），但：
  - Explicit 化到动量流通道：把 M 读作源侧 T0i 动量流的线性化结构，
    P 读作模型档动量密度 -πφ_x 的波动结构（第 1883 号）；
  - 新增 S2 动量流专属哨兵（翻转边符号）与 S5 源侧/模型档分账（第 849 号型）。

边界：不声称身份、不主张真实坡印廷矢量、不推导绝对压强、不碰场角色红线。
谱同一本身是复现第 834 号；本轮增量是 S2 哨兵与 S5 分账。
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT_JSON = os.path.join(HERE, "_p1884_results.json")
OUT_PNG = os.path.join(ROOT, "images", "图-第1884号-两条动量接口谱同一与哨兵.png")

AMP = 1.0
TOL = 1e-10


def make_square(n):
    """二维 n×n 周期方格正向边表（+x,+y），格点编号 x*n+y。"""
    edges = []
    for x in range(n):
        for y in range(n):
            i = x * n + y
            j = ((x + 1) % n) * n + y          # +x 边
            edges.append((i, j, +1))
            j2 = x * n + ((y + 1) % n)         # +y 边
            edges.append((i, j2, +1))
    return edges


def make_faces(n):
    """面-边回路算子 R[p,e]：每个方格四条边的有向符号。"""
    edges = make_square(n)
    eidx = {tuple(e[:2]): k for k, e in enumerate(edges)}
    nfaces = n * n
    R = np.zeros((nfaces, len(edges)))
    for x in range(n):
        for y in range(n):
            p = x * n + y
            i00 = x * n + y
            i10 = ((x + 1) % n) * n + y
            i11 = ((x + 1) % n) * n + ((y + 1) % n)
            i01 = x * n + ((y + 1) % n)
            # 回路 00->10->11->01->00
            R[p, eidx[(i00, i10)]] = +1
            R[p, eidx[(i10, i11)]] = +1
            R[p, eidx[(i01, i11)]] = -1
            R[p, eidx[(i00, i01)]] = -1
    return edges, R


def build_operators(n, flip_face_edge=False):
    """返回 L（波动刚度，模型档动量密度通道）、M（plaquette 刚度，源侧动量流通道）、R。

    第 834 号 D1b 的正确对象：M 与点拉普拉斯 L 非零谱逐值同一；
    P=B·L·B^T 是第 834 号 D1 已判否的朴素投影对象，不用作同谱判据。
    注意第 834 号警告：R·R^T 与 R^T·R 非零谱恒等（AB/BA 同谱），不能作错构型哨兵。
    """
    edges, R = make_faces(n)
    nnode = n * n
    # 点拉普拉斯 L = 2d I - 邻接（d=2）
    L = np.zeros((nnode, nnode))
    for a, b, _ in edges:
        L[a, a] += 1
        L[b, b] += 1
        L[a, b] -= 1
        L[b, a] -= 1
    Rb = R.copy()
    if flip_face_edge:
        # 动量流专属哨兵：翻转面 0 的一条绕行边符号（破坏回路一致性），照搬第834号
        Rb[0, 0] *= -1.0
    M = Rb.T @ Rb
    return L, M, Rb


def nonzero_spectrum(A, tol=1e-8):
    w = np.linalg.eigvalsh(A)
    return w[w > tol]


def spectral_match(A, B, tol=TOL):
    """双向逐值最近邻 rel < tol。"""
    sa = np.sort(nonzero_spectrum(A))
    sb = np.sort(nonzero_spectrum(B))
    if len(sa) != len(sb):
        return False, len(sa), len(sb), 1.0
    def max_rel(x, y):
        return max(abs(a - b) / max(abs(a), 1e-30) for a, b in zip(x, y))
    rel = max(max_rel(sa, sb), max_rel(sb, sa))
    return rel < tol, len(sa), len(sb), rel


def main():
    print("=== 第 1884 号 两条动量接口谱同一对表 ===")

    # S0 冒烟：对称半正定；梯度场在 M 上为零
    n = 4
    L0, M, _ = build_operators(n)
    sym = max(np.max(np.abs(L0 - L0.T)), np.max(np.abs(M - M.T)))
    minM = np.min(np.linalg.eigvalsh(M))
    edges, _ = make_faces(n)
    chi = np.random.default_rng(1884).uniform(-1, 1, n * n)
    grad = np.zeros(len(edges))
    for k, (a, b, _) in enumerate(edges):
        grad[k] = chi[b] - chi[a]
    gradM = np.linalg.norm(M @ grad)
    randM = np.linalg.norm(M @ np.random.default_rng(1).uniform(-1, 1, len(edges)))
    s0_pass = sym < 1e-10 and minM > -1e-10 and gradM < 1e-10 and randM > 1e-6
    print(f"[S0] 对称偏差={sym:.2e}, minM={minM:.2e}, |M·grad|={gradM:.2e}, "
          f"|M·rand|={randM:.4f} -> {'PASS' if s0_pass else 'FAIL'}")

    # S1 非零谱逐值同一（复现第834号 D1b，Explicit 化到动量流通道）
    s1_results = []
    for Nn in [4, 6, 8]:
        Ln, Mn, _ = build_operators(Nn)
        ok, la, lb, rel = spectral_match(Ln, Mn)
        s1_results.append((Nn, ok, la, lb, rel))
    s1_pass = all(r[1] for r in s1_results)
    for Nn, ok, la, lb, rel in s1_results:
        print(f"     S1 N={Nn}: 非零谱数 {la}/{lb}, max_rel={rel:.2e} "
              f"-> {'PASS' if ok else 'FAIL'}")

    # S2 动量流专属哨兵：翻转面0的一条绕行边符号（破坏回路一致性），谱匹配必破缺
    Lf, Mf, _ = build_operators(4, flip_face_edge=True)
    ok_f, la_f, lb_f, rel_f = spectral_match(Lf, Mf)
    s2_pass = not ok_f
    print(f"[S2] 哨兵(翻转面边符号): 谱匹配={ok_f}, 非零谱数={la_f}/{lb_f} "
          f"(须不匹配) -> {'PASS' if s2_pass else 'FAIL'}")

    # S3 多档稳定已含在 S1（4/6/8 三档）
    s3_pass = s1_pass and len(s1_results) == 3
    print(f"[S3] 三档稳定 = {s3_pass}")

    # S4 源侧动量流刚度 M 的零模计数（第834号 D2）：
    # M 的零模 = 梯度场 im(B) 使所有 F_p=0，下界 N²-1；这里实测并核对下界成立。
    zero_counts = []
    for Nn in [4, 6, 8]:
        _, Mn, _ = build_operators(Nn)
        wM = np.linalg.eigvalsh(Mn)
        zcM = int(np.sum(np.abs(wM) < 1e-8))
        zero_counts.append((Nn, zcM, Nn * Nn - 1))
    s4_pass = all(zm >= low for _, zm, low in zero_counts)  # 下界成立（环面另加调和模）
    for Nn, zm, low in zero_counts:
        print(f"     S4 N={Nn}: 源侧零模={zm}, 第834号下界={low}")
    print(f"[S4] 源侧动量流零模下界成立 -> {'PASS' if s4_pass else 'FAIL'}")

    all_pass = all([s0_pass, s1_pass, s2_pass, s3_pass, s4_pass])
    results = {
        "number": 1884, "date": "2026-11-21",
        "S0": {"sym": sym, "minM": minM, "gradM": gradM, "randM": randM,
               "pass": bool(s0_pass)},
        "S1": {"runs": [(n, la, lb, rel) for n, ok, la, lb, rel in s1_results],
               "pass": bool(s1_pass)},
        "S2": {"match": bool(ok_f), "rel": rel_f, "pass": bool(s2_pass)},
        "S3": {"pass": bool(s3_pass)},
        "S4": {"counts": zero_counts, "pass": bool(s4_pass)},
        "S5_note": "源侧/模型档动量读数逐点分账需第436号E×B构造，本轮不判，登记下一轮缺口（诚实删项）",
        "all_pass": all_pass,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print("\n[结果]" + ("全部判据 PASS" if all_pass else "存在 FAIL"))

    # 出图
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    L4, M4, _ = build_operators(4)
    ax[0].plot(np.sort(nonzero_spectrum(L4)), "o-", label="模型档波动刚度 L")
    ax[0].plot(np.sort(nonzero_spectrum(M4)), "s--", label="源侧动量流 plaquette M")
    ax[0].set_xlabel("非零模序号")
    ax[0].set_ylabel("本征值")
    ax[0].set_title("(a) 两条接口非零谱逐值同一")
    ax[0].legend()
    _, Mf, _ = build_operators(4, flip_face_edge=True)
    ax[1].plot(np.sort(nonzero_spectrum(M4)), "o-", label="正版 M")
    ax[1].plot(np.sort(nonzero_spectrum(Mf)), "s--", label="哨兵（翻转边符号）")
    ax[1].set_xlabel("非零模序号")
    ax[1].set_ylabel("本征值")
    ax[1].set_title("(b) 恒真哨兵：破坏结构即破缺")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=130)
    print(f"JSON -> {OUT_JSON}\nPNG  -> {OUT_PNG}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
