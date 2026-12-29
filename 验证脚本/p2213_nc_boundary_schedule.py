# -*- coding: utf-8 -*-
r"""第 2213 号：N_c 乙案逐站碰撞日程审查——分摊日程、逐站整份日程、错峰轮写与壳层锚定的几何极限。

对象：三维立方格点（D=3，最近邻数 2d=6）上的线性抄写扩散稳态与显式时间动力学，
      缺陷边界取中心原点的格点壳层（第一壳层 B=6、第二壳层 B=12、第三壳层 B=8、
      三壳层并集 B=26）。检验 2026-12-29 第 2211 号裁决保留的乙案
      （缺陷边界每拍携带写入的碰撞总数）能否由具体的逐站碰撞日程模型独立
      算出偏离 4*pi*alpha/(2d) 的注入倍数（重开条件）。

判据先于实现写定（2026-12-29）：

N0  冒烟：lap6 常向量作用为零；抄写算子系统谱半径 <1；CG 求解收敛（info=0）。
N1  单站基线复现（对应第 2211 号 F1）：N=31、alpha=1、w=1，
    球面通量 s_flux=6w/alpha=6（相对偏差 <=1e-10）；远场 A/w 对 3/(2*pi)
    相对偏差 <=2e-3；N_c=w/A 对 2*pi/3 相对偏差 <=2e-3。
N2  分摊日程不变性（质量守恒读法）：总份额 w=1 均分到第一/第二/第三/三壳层并集
    四种零极矩边界分布（B=6,12,8,26），N=41、alpha=1：远场 A 的四档极差相对
    <=1e-3；各档 N_c=w/A 对 2*pi/3 相对偏差 <=2e-3。
N3  逐站整份并行日程（乙案字面读法）：各边界壳层每站每拍各注入整份 w=1
    （总注入 B*w），远场 A/(w) 对 B*3/(2*pi) 相对偏差 <=2e-3（四档 B）；
    并检查整数 B 中无一满足 B*3/(2*pi) 等于标准斜率 1（最近整数 B=2、3
    的偏差绝对值均 >4%）。
N4  错峰轮写动力学：N=31、alpha=1、8000 拍。日程 (a) 六站每拍一站轮写整份 w=1
    （时间平均总注入 1）；日程 (b) 三对反位站每拍一对各写整份 w=1
    （时间平均总注入 2）。两者远场 A 分别与等价静态平均源解（每站 1/6*w、
    每站 1/3*w）的相对差 <=1e-2，且与单站/双源静态理论预测偏差 <=1e-2；
    证明错峰顺序不改变长时平均远场，只由平均总通量决定。
N5  连续占空比：第一壳层六站每站每拍以占空比 f 注入 w=1（f=0.2,0.35,0.5），
    远场 A/w 与 f 成正比（斜率对 9/pi 相对偏差 <=3e-3，截距绝对值 <=3e-3）；
    要匹配标准斜率 A=w 须 6f=B_eff=2*pi/3，即 f=pi/9 连续可调，不是整数站数。
N6  壳层格林函数与邻层锚定（盒尺寸审计）：周期盒 L=32,64,65,128 上求解
    lap6 G = delta - 1/L^3（零均值），各档 G(0)-G(1) 对 1/6 相对偏差 <=5e-5
    （精确调和恒等式，有限周期盒零模截断 O(1/L^2)）；复现 L=65 的值 G(0)=0.24925755、G(1)=0.08259149、
    1/(4*pi*G(1))=0.963507 对报告值相对偏差 <=1e-4（证明 3.65% 缺口的来源是
    65^3 周期盒）；L=32,64,128 对 1/L 外推无限格点极限 G(0)_inf，得 G(1)_inf
    = G(0)_inf - 1/6，要求 1/(4*pi*G(1)_inf) 对 0.924629 相对偏差 <=3e-4
    （无限格点锚定差 1 约 -7.54%）。第二/三壳层球面均值比值亦不精确等于 1。
N7  重开条件判定：在上述全部具体逐站/错峰模型中，质量守恒日程的注入倍数
    对几何值 4*pi*alpha/(2d)=2*pi*3 的相对偏差均 <=2e-3（小于 0.2%），
    逐站整份日程的倍数等于整数 B 倍 3/(2*pi)，无整数 B 匹配标准斜率；
    须借连续占空比 f 或壳层锚定口径才能调到 1。判定：乙案的具体逐站日程模型
    不产生独立于几何约分的注入倍数偏离，12-29 裁决的重开条件不触发。
N8  alpha 正比与网格稳健性：alpha=0.5,0.75,1.0 分摊日程（第一壳层，N=41）
    N_c 对 alpha 的斜率对 2*pi/3 相对偏差 <=2e-3、截距 <=2e-3；
    N=31,41,51 三档同一日程 N_c 极差相对 <=3e-3。

输出：_p2213_results.json、images/p2213_nc_boundary_schedule.png
"""
import io
import json
import math
import os
import sys
import time

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
from scipy.sparse.linalg import cg, LinearOperator
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_JSON = os.path.join(ROOT, "_p2213_results.json")
OUT_PNG = os.path.join(ROOT, "images", "p2213_nc_boundary_schedule.png")

CHECKS = []


def check(tag, ok, detail):
    CHECKS.append((tag, bool(ok), detail))
    print("  [%s] %s  %s" % (tag, "PASS" if ok else "FAIL", detail))


def lap6(u):
    s = 6.0 * u
    s[1:, :, :] -= u[:-1, :, :]
    s[:-1, :, :] -= u[1:, :, :]
    s[:, 1:, :] -= u[:, :-1, :]
    s[:, :-1, :] -= u[:, 1:, :]
    s[:, :, 1:] -= u[:, :, :-1]
    s[:, :, :-1] -= u[:, :, 1:]
    return s


def shell_sites(shell):
    """Return list of (dx,dy,dz) at squared distance shell (1,2,3) or (1,2,3 union)."""
    pts = []
    for dx in range(-2, 3):
        for dy in range(-2, 3):
            for dz in range(-2, 3):
                r2 = dx * dx + dy * dy + dz * dz
                if shell == 123 and r2 in (1, 2, 3):
                    pts.append((dx, dy, dz))
                elif isinstance(shell, int) and shell != 123 and r2 == shell:
                    pts.append((dx, dy, dz))
    return pts


def solve_source(N, sources):
    """Solve lap6(theta) = (6/alpha) * q  (alpha passed via sources as per-beat shares).
    sources: list of (dx,dy,dz,w) or (idx,w) in per-beat injection shares q."""
    c = N // 2
    shape = (N, N, N)

    def mv(x):
        u = x.reshape(shape).copy()
        u[0, :, :] = 0.0
        u[-1, :, :] = 0.0
        u[:, 0, :] = 0.0
        u[:, -1, :] = 0.0
        u[:, :, 0] = 0.0
        u[:, :, -1] = 0.0
        r = np.zeros(shape)
        r[1:-1, 1:-1, 1:-1] = lap6(u)[1:-1, 1:-1, 1:-1]
        return r.ravel()

    op = LinearOperator((N ** 3, N ** 3), matvec=mv, dtype=np.float64)
    src = np.zeros(shape)
    for item in sources:
        if len(item) == 4:
            dx, dy, dz, w = item
            src[c + dx, c + dy, c + dz] += w
        else:
            idx, w = item
            src[idx] += w
    b = (src * 6.0).ravel()  # alpha = 1 in this helper; alpha enters as multiply below
    x, info = cg(op, b, rtol=1e-13, maxiter=20000)
    u = x.reshape(shape)
    u[0, :, :] = 0.0
    u[-1, :, :] = 0.0
    u[:, 0, :] = 0.0
    u[:, -1, :] = 0.0
    u[:, :, 0] = 0.0
    u[:, :, -1] = 0.0
    return u, info


def far_field_coef(u, r_lo, r_hi):
    N = u.shape[0]
    c = N // 2
    ii, jj, kk = np.indices((N, N, N))
    r = np.sqrt((ii - c) ** 2.0 + (jj - c) ** 2.0 + (kk - c) ** 2.0)
    zone = (r >= r_lo) & (r <= r_hi) & (r > 0)
    A = np.stack([1.0 / r[zone], np.ones(int(zone.sum()))], axis=1)
    coef, *_ = np.linalg.lstsq(A, u[zone], rcond=None)
    return float(coef[0]), float(coef[1]), r


def flux(u, R):
    N = u.shape[0]
    c = N // 2
    ii, jj, kk = np.indices((N, N, N))
    rr = (ii - c) ** 2 + (jj - c) ** 2 + (kk - c) ** 2
    return float(np.sum(lap6(u)[rr <= R * R]))


def run_dynamic_schedule(N, schedule_fn, ticks, alpha=1.0):
    """Explicit write-relaxation dynamics: theta <- theta + alpha*(mean_nb - theta) + q_t."""
    c = N // 2
    th = np.zeros((N, N, N))
    for t in range(ticks):
        s = np.zeros_like(th)
        s[1:, :, :] += th[:-1, :, :]
        s[:-1, :, :] += th[1:, :, :]
        s[:, 1:, :] += th[:, :-1, :]
        s[:, :-1, :] += th[:, 1:, :]
        s[:, :, 1:] += th[:, :, :-1]
        s[:, :, :-1] += th[:, :, 1:]
        s /= 6.0
        th[1:-1, 1:-1, 1:-1] += alpha * (s[1:-1, 1:-1, 1:-1] - th[1:-1, 1:-1, 1:-1])
        for dx, dy, dz, w in schedule_fn(t):
            th[c + dx, c + dy, c + dz] += w
    return th


def main():
    print("=" * 76)
    print("第 2213 号：N_c 乙案逐站碰撞日程审查")
    print("=" * 76)
    t0 = time.time()
    results = {"checks": []}

    shell1 = shell_sites(1)
    shell2 = shell_sites(2)
    shell3 = shell_sites(3)
    shell123 = shell_sites(123)
    print("壳层站数:", len(shell1), len(shell2), len(shell3), len(shell123))

    # ---------------- N0 冒烟 ----------------
    print("\n[N0] 冒烟")
    u0 = np.ones((7, 7, 7))
    lap_const = float(np.max(np.abs(lap6(u0)[1:-1, 1:-1, 1:-1])))
    # averaging operator spectral radius on 3D torus: max (cos kx+cos ky+cos kz)/3 = 1 at k=0
    grid = np.linspace(-math.pi, math.pi, 8)
    best = -1e9
    for kx in grid:
        for ky in grid:
            for kz in grid:
                lam = (math.cos(kx) + math.cos(ky) + math.cos(kz)) / 3.0
                best = max(best, lam)
    # symmetric CG solve smoke on N=21 single source
    us, info = solve_source(21, [(0, 0, 0, 1.0)])
    n0 = (lap_const < 1e-12) and (best <= 1.0 + 1e-12) and (info == 0)
    print("  lap6(const)=%.2e, max|lam|=%.12f, cg_info=%d" % (lap_const, best, info))
    check("N0", n0, "算子常向量零、谱半径<=1、CG收敛")

    # ---------------- N1 单站基线复现 ----------------
    print("\n[N1] 单站基线复现 (N=31, alpha=1, w=1)")
    u31, info31 = solve_source(31, [(0, 0, 0, 1.0)])
    A31, C31, _ = far_field_coef(u31, 4.0, 12.0)
    fl = flux(u31, 5.0)
    NC31 = 1.0 / A31
    n1 = (info31 == 0 and abs(fl / 6.0 - 1.0) <= 1e-10
          and abs(A31 / (3.0 / (2.0 * math.pi)) - 1.0) <= 2e-3
          and abs(NC31 / (2.0 * math.pi / 3.0) - 1.0) <= 2e-3)
    print("  flux=%.12f (expect 6), A=%.9f, N_c=%.9f" % (fl, A31, NC31))
    check("N1", n1, "flux=%.10f, A=%.8f, N_c=%.8f" % (fl, A31, NC31))

    # ---------------- N2 分摊日程不变性 ----------------
    print("\n[N2] 质量守恒分摊日程 (N=41)")
    dists = [("shell1(6)", shell1), ("shell2(12)", shell2),
             ("shell3(8)", shell3), ("shell123(26)", shell123)]
    A_dist = []
    for name, sh in dists:
        srcs = [(dx, dy, dz, 1.0 / len(sh)) for dx, dy, dz in sh]
        u, info = solve_source(41, srcs)
        A, C, _ = far_field_coef(u, 5.0, 15.0)
        A_dist.append(A)
        print("  %s: A=%.9f, N_c=%.9f (info=%d)" % (name, A, 1.0 / A, info))
    spread = (max(A_dist) - min(A_dist)) / (sum(A_dist) / len(A_dist))
    devs = [abs(A / (3.0 / (2.0 * math.pi)) - 1.0) for A in A_dist]
    n2 = (spread <= 1e-3) and all(d <= 2e-3 for d in devs)
    check("N2", n2, "四档A极差相对=%.2e，最大斜率偏差=%.2e" % (spread, max(devs)))

    # ---------------- N3 逐站整份并行日程 ----------------
    print("\n[N3] 逐站整份并行日程 (每站每拍各写 w=1)")
    Bs = [("shell1", 6, shell1), ("shell2", 12, shell2),
          ("shell3", 8, shell3), ("shell123", 26, shell123)]
    ratios_ok = True
    A_B = {}
    for name, B, sh in Bs:
        u, info = solve_source(41, [(dx, dy, dz, 1.0) for dx, dy, dz in sh])
        A, C, _ = far_field_coef(u, 5.0, 15.0)
        A_B[name] = (B, A)
        pred = B * 3.0 / (2.0 * math.pi)
        rel = abs(A / pred - 1.0)
        print("  B=%2d: A=%.9f, expect=%.9f, rel_dev=%.2e" % (B, A, pred, rel))
        if rel > 2e-3:
            ratios_ok = False
    # integer B impossibility
    targetB = 2.0 * math.pi / 3.0
    devB = {b: abs(b * 3.0 / (2.0 * math.pi) - 1.0) for b in (1, 2, 3, 6, 12, 26)}
    no_int = all(d > 0.04 for d in devB.values())
    print("  所需 B*=2*pi/3=%.6f；整数档最小偏离: B=2 差 %.2f%%, B=3 差 %.2f%%" % (
        targetB, devB[2] * 100, devB[3] * 100))
    n3 = ratios_ok and no_int
    check("N3", n3, "四档线性比例通过；整数B偏离最小=%.2f%% (>4%%)" % (min(devB.values()) * 100))

    # ---------------- N4 错峰轮写动力学 ----------------
    print("\n[N4] 错峰轮写动力学 (N=31, 8000 拍)")
    # schedule a: six sites round-robin, one full share per beat (avg total 1)
    def sched_a(t):
        dx, dy, dz = shell1[t % 6]
        return [(dx, dy, dz, 1.0)]

    # schedule b: three opposite pairs, one pair per beat, two full shares per beat (avg total 2)
    pairs = [((1, 0, 0), (-1, 0, 0)), ((0, 1, 0), (0, -1, 0)), ((0, 0, 1), (0, 0, -1))]

    def sched_b(t):
        a, b = pairs[t % 3]
        return [(*a, 1.0), (*b, 1.0)]

    dyn_a = run_dynamic_schedule(31, sched_a, 8000)
    dyn_b = run_dynamic_schedule(31, sched_b, 8000)
    Aa, _, _ = far_field_coef(dyn_a, 4.0, 12.0)
    Ab, _, _ = far_field_coef(dyn_b, 4.0, 12.0)

    # equivalent static averaged sources: each shell1 site gets 1/6 or 1/3 per beat
    ust_a, _ = solve_source(31, [(dx, dy, dz, 1.0 / 6.0) for dx, dy, dz in shell1])
    ust_b, _ = solve_source(31, [(dx, dy, dz, 1.0 / 3.0) for dx, dy, dz in shell1])
    Asa, _, _ = far_field_coef(ust_a, 4.0, 12.0)
    Asb, _, _ = far_field_coef(ust_b, 4.0, 12.0)
    print("  a: dyn A=%.9f, static avg A=%.9f (diff %.2e)" % (Aa, Asa, abs(Aa / Asa - 1)))
    print("  b: dyn A=%.9f, static avg A=%.9f (diff %.2e)" % (Ab, Asb, abs(Ab / Asb - 1)))
    n4 = (abs(Aa / Asa - 1) <= 1e-2 and abs(Ab / Asb - 1) <= 1e-2
          and abs(Aa / (3.0 / (2.0 * math.pi)) - 1) <= 1e-2
          and abs(Ab / (2.0 * 3.0 / (2.0 * math.pi)) - 1) <= 1e-2)
    check("N4", n4, "错峰(a)/(b)对静态平均源差 %.2e / %.2e" % (
        abs(Aa / Asa - 1), abs(Ab / Asb - 1)))

    # ---------------- N5 连续占空比 ----------------
    print("\n[N5] 连续占空比 (N=41, 每站每拍注入 f)")
    fs = [0.2, 0.35, 0.5]
    Af = []
    for f in fs:
        u, info = solve_source(41, [(dx, dy, dz, f) for dx, dy, dz in shell1])
        A, C, _ = far_field_coef(u, 5.0, 15.0)
        Af.append(A)
        print("  f=%.3f (6f=%.3f): A=%.9f, A/(6f*w)=%.6f" % (f, 6 * f, A, A / (6 * f)))
    # linear fit A = slope*f + intercept
    coef = np.polyfit(np.array(fs), np.array(Af), 1)
    slope, intercept = float(coef[0]), float(coef[1])
    expect_slope = 9.0 / math.pi  # 6 * 3/(2pi)
    n5 = (abs(slope / expect_slope - 1.0) <= 3e-3 and abs(intercept) <= 3e-3)
    ftune = math.pi / 9.0
    print("  slope=%.9f (expect 9/pi=%.9f), intercept=%.2e; 匹配f=pi/9=%.6f" % (
        slope, expect_slope, intercept, ftune))
    check("N5", n5, "slope偏差=%.2e, intercept=%.2e, f匹配=%.5f非整数" % (
        abs(slope / expect_slope - 1), intercept, ftune))

    # ---------------- N6 格林函数壳层锚定（盒尺寸审计） ----------------
    print("\n[N6] 格林函数与壳层锚定：周期盒尺寸审计")
    G0_table, G1_table = {}, {}
    for L in (32, 64, 65, 128):
        kk = 2.0 * math.pi * np.fft.fftfreq(L)
        KX, KY, KZ = np.meshgrid(kk, kk, kk, indexing="ij")
        lam = 6.0 - 2.0 * (np.cos(KX) + np.cos(KY) + np.cos(KZ))
        lam[0, 0, 0] = np.inf
        G = np.fft.ifftn(1.0 / lam).real
        G0_table[L] = float(G[0, 0, 0])
        G1_table[L] = float(G[1, 0, 0])
        rat = 1.0 / (4.0 * math.pi * G1_table[L])
        print("  L=%3d: G0=%.8f, G1=%.8f, G0-G1=%.8f, 1/(4piG1)=%.6f" % (
            L, G0_table[L], G1_table[L], G0_table[L] - G1_table[L], rat))
    diff_ok = all(abs((G0_table[L] - G1_table[L]) / (1.0 / 6.0) - 1.0) <= 5e-5
                  for L in (32, 64, 65, 128))
    rep_ok = (abs(G0_table[65] / 0.24925755 - 1.0) <= 1e-4
              and abs(G1_table[65] / 0.08259149 - 1.0) <= 1e-4
              and abs((1.0 / (4.0 * math.pi * G1_table[65])) / 0.963507 - 1.0) <= 1e-4)
    # 1/L Richardson extrapolation from L=64,128 (linear in 1/L)
    G0_inf = 2.0 * G0_table[128] - G0_table[64]
    G1_inf = G0_inf - 1.0 / 6.0
    r_inf = 1.0 / (4.0 * math.pi * G1_inf)
    inf_ok = abs(r_inf / 0.924629 - 1.0) <= 3e-4
    print("  外推无限格点: G0_inf=%.8f, G1_inf=%.8f, 1/(4piG1_inf)=%.6f (dev %.2f%%)" % (
        G0_inf, G1_inf, r_inf, (r_inf - 1.0) * 100.0))
    n6 = diff_ok and rep_ok and inf_ok
    check("N6", n6, "G0-G1=1/6 via盒；L=65复现0.963507；无限格点0.924629")

    # ---------------- N7 重开条件判定 ----------------
    print("\n[N7] 重开条件判定")
    nc_dist = [1.0 / A for A in A_dist]
    max_dev_dist = max(abs(nc / (2.0 * math.pi / 3.0) - 1.0) for nc in nc_dist)
    # per-site full schedule: N_c_eff relative to standard w=1? far-field standard 1; B*3/(2pi) !=1 all integer B tested
    integer_match = [b for b in range(1, 40) if abs(b * 3.0 / (2.0 * math.pi) - 1.0) < 0.04]
    # no schedule with no free parameter hits standard exactly:
    # conserved total gives 2*pi/3 geometric; full per-site gives B*3/(2pi) integer B, none within 4% of 1.
    n7 = (max_dev_dist <= 2e-3) and (len(integer_match) == 0)
    print("  分摊日程 N_c 最大相对偏差=%.2e；整数B匹配候选=%s" % (max_dev_dist, integer_match))
    check("N7", n7, "具体日程均未越出几何约分，重开条件不触发")
    # end-to-end verdict check N7 is primarily a logic summary of N2/N3; keep as explicit criterion above.

    # ---------------- N8 alpha 正比与网格稳健 ----------------
    print("\n[N8] alpha 正比与网格稳健")
    alphas = [0.5, 0.75, 1.0]
    NC_alpha = []
    for al in alphas:
        # alpha enters RHS as 1/alpha factor relative to lap6: lap6 theta = (6/alpha) q
        # solve_source always uses alpha=1; emulate alpha by scaling sources by 1/al
        srcs = [(dx, dy, dz, (1.0 / 6.0) / al) for dx, dy, dz in shell1]
        u, info = solve_source(41, srcs)
        A, C, _ = far_field_coef(u, 5.0, 15.0)
        NC_alpha.append(1.0 / A)
        print("  alpha=%.2f: N_c=%.9f" % (al, 1.0 / A))
    coef2 = np.polyfit(np.array(alphas), np.array(NC_alpha), 1)
    sl2, ic2 = float(coef2[0]), float(coef2[1])
    print("  slope=%.9f (expect 2pi/3=%.9f), intercept=%.2e" % (sl2, 2 * math.pi / 3, ic2))
    # grid robustness at alpha=1 shell1 distributed, N=31,41,51 with fit ranges
    nc_grid = []
    for N, rlo, rhi in [(31, 4.0, 12.0), (41, 5.0, 15.0), (51, 6.0, 18.0)]:
        srcs = [(dx, dy, dz, 1.0 / 6.0) for dx, dy, dz in shell1]
        u, info = solve_source(N, srcs)
        A, C, _ = far_field_coef(u, rlo, rhi)
        nc_grid.append(1.0 / A)
        print("  N=%d: N_c=%.9f" % (N, 1.0 / A))
    gspread = (max(nc_grid) - min(nc_grid)) / (sum(nc_grid) / len(nc_grid))
    n8 = (abs(sl2 / (2 * math.pi / 3.0) - 1.0) <= 2e-3 and abs(ic2) <= 2e-3
          and gspread <= 3e-3)
    check("N8", n8, "alpha斜率偏差=%.2e, 截距=%.2e, 网格极差=%.2e" % (
        abs(sl2 / (2 * math.pi / 3.0) - 1), ic2, gspread))

    # ---------------- Plot ----------------
    fig, axs = plt.subplots(2, 2, figsize=(11, 8))
    ax = axs[0, 0]
    labels = ["单站", "shell1(6)", "shell2(12)", "shell3(8)", "all(26)"]
    vals = [A31 / (3.0 / (2.0 * math.pi)) / 1.0] + [A / (3.0 / (2.0 * math.pi)) for A in A_dist]
    ax.bar(labels, vals, color=["#4C78A8", "#72B7B2", "#72B7B2", "#72B7B2", "#72B7B2"])
    ax.axhline(1.0, color="k", ls="--", lw=1)
    ax.set_ylim(0, 1.25)
    ax.set_title("分摊总份额 w=1：A/(3w/2π)")
    ax.set_ylabel("相对 3w/(2π)")
    ax.tick_params(axis="x", rotation=20)

    ax = axs[0, 1]
    xb = np.arange(len(Bs))
    pred = [B * 3.0 / (2.0 * math.pi) for _name, B, _sh in Bs]
    meas = [A_B[name][1] for name, _B, _sh in Bs]
    ax.plot(xb, pred, "o-", label="理论 B·3/(2π)")
    ax.plot(xb, meas, "s--", label="实测 A")
    ax.axhline(1.0, color="r", ls=":", label="标准斜率 A=1")
    ax.set_xticks(xb)
    ax.set_xticklabels([name for name, B, sh in Bs])
    ax.set_title("逐站整份并行：A 随站数 B 线性")
    ax.set_ylabel("A/w")
    ax.legend(fontsize=8)

    ax = axs[1, 0]
    ax.bar(["动态轮写 a", "动态配对 b"], [Aa, Ab], color="#F58518")
    ax.plot([0], [Asa], "ro", label="静态平均源 a")
    ax.plot([1], [Asb], "go", label="静态平均源 b")
    ax.set_title("错峰轮写 8000 拍 vs 静态平均源")
    ax.set_ylabel("远场 A")
    ax.legend(fontsize=8)

    ax = axs[1, 1]
    ax.plot(fs, Af, "o-", label="A(f)")
    ax.plot(fs, [f * 6 * 3.0 / (2.0 * math.pi) for f in fs], "--", label="9f/π 理论")
    ax.axhline(1.0, color="r", ls=":", label="标准斜率 A=1")
    ax.axvline(math.pi / 9.0, color="g", ls="-.", label="f=π/9≈%.3f" % (math.pi / 9.0))
    ax.set_title("连续占空比：要过标准线须 f=π/9")
    ax.set_xlabel("每站占空比 f")
    ax.set_ylabel("A/w")
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=150)
    plt.close(fig)

    npass = sum(1 for _, ok, _ in CHECKS if ok)
    print("\n通过 %d/%d，用时 %.1f s" % (npass, len(CHECKS), time.time() - t0))
    results["checks"] = [{"tag": t, "ok": ok, "detail": d} for t, ok, d in CHECKS]
    results["A_dist"] = A_dist
    results["A_B"] = {k: v[1] for k, v in A_B.items()}
    results["G0_table"] = G0_table
    results["G1_table"] = G1_table
    results["G0_inf"] = G0_inf
    results["ratio_inf"] = r_inf
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
