"""第 2121 号 P4-81 统一模型：量子转子链上人头数份额与队齐度份额的关系。

理论期望（先于实现写下；见注记-P4-81统一模型S2）：
  统一模型取一维量子转子链（玻色-哈伯德大 U 极限），人头数 n_m 与朝向 alpha_m 共轭：
      H = U/2 sum n_m^2 - J sum cos(alpha_{m+1}-alpha_m) + sum V_m n_m，固定总粒子数 N。
  V_m = k/2 (m-m_c)^2 为谐振阱，J=1。窗口 M=3。
  人头数份额 p_m = <n_m>/sum<n>。
  队齐度取扣除对角项的窗口相干度：
      |z_m|^2_off = 1/(M(M-1)) sum_{m'≠m'' in win(m)} Re <e^{i alpha_m'} e^{-i alpha_m''}>
  （对角项 <e^{i a}e^{-i a}> = 1-P_0 贡献协议地板 (1-P_0)/M，须扣除）。
  队齐度份额 C_m = |z_m|^2_off / sum。
  探查值（L=8,N=5,k=0.1）：U=0 时 Spearman=+1.000，U=16 时 -1.000，L1 全区 0.07-0.11。

判据：
J1 精确同一判否：十一档（U in {0,0.5,1,2,4,8,16} x k=0.1 加 U=1 x k in {0.05,0.2,0.5,1.0}）
   上 L1(p,C) > 0.03（探查最小 0.071，留 2.4 倍余量）。期望 PASS。
J2 弱相互作用同向：U in {0,0.5}，k=0.1，Spearman(p,C) > 0.95（探查 +1.000）。期望 PASS。
J3 强相互作用反向：U in {8,16}，k=0.1，Spearman(p,C) < -0.9（探查 -0.970、-1.000）。期望 PASS。
J4 U 扫描单调降：k=0.1，U 七档，Spearman(U) 序列对 U 的秩相关 < -0.95
   （探查 1.000,1.000,0.929,0.755,-0.776,-0.970,-1.000）。期望 PASS。
J5 阱强依赖：U=1，k in {0.05,0.1,0.2,0.5}，Spearman 非严格单调升（饱和到 +1 允许相等），
   且 k>=0.2 两档 > 0.99（探查 0.810,0.929,1.000,1.000）。期望 PASS。
J6 恒真对照：每档 200 次随机排列，|Spearman(p,C_perm)| 的中位数 < 0.35 且 95% 分位 < 0.85。
   谐振阱中心对称使 p 成对相等（p_0=p_7 等），Spearman 有效样本数约 5 而非 8，随机排列零分布
   中位数上移到约 0.29（实测），阈值按有效样本数定；单次最大值是小样本涨落，不作判据量。
   期望 PASS。
J7 基态非简并：十一档能隙 E1-E0 > 0.4（探查 L=8 0.53-1.03，L=10 0.45-0.56）。期望 PASS。
J8 尺寸稳定（反向区存在）：L=10,N=6（维 5005），k=0.1，U=0 时 Spearman > 0.9；
   U=64 时 < -0.9（探查 +1.000、-1.000）。期望 PASS。
J9 过渡点尺寸右移：k=0.1，U=8 处 L=8 的 Spearman 比 L=10 更负，差 > 0.15
   （探查 L=8 -0.970，L=10 -0.770，差 0.200）。期望 PASS。这是结构适用条件判据：
   反向区的 U 门槛随系统尺寸升高，J3 的 U in {8,16} 只对 L=8 成立。
"""

import os
import itertools
import numpy as np
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

SEED = 20261221
WIN = 3


def fock_basis(L, N):
    """所有 n_1+...+n_L=N 的非负整数解。"""
    basis = []
    for combo in itertools.combinations_with_replacement(range(L), N):
        n = [0] * L
        for c in combo:
            n[c] += 1
        basis.append(tuple(n))
    return basis


def build_H(basis, L, U, J, V):
    """稠密哈密顿量：对角 U/2 sum n^2 + sum V n，跳跃 -J（转子模型矩阵元 1）。"""
    idx = {s: i for i, s in enumerate(basis)}
    dim = len(basis)
    H = np.zeros((dim, dim))
    for i, s in enumerate(basis):
        H[i, i] = 0.5 * U * sum(x * x for x in s) + sum(V[m] * s[m] for m in range(L))
        for m in range(L - 1):
            if s[m] > 0:
                t = list(s)
                t[m] -= 1
                t[m + 1] += 1
                H[idx[tuple(t)], i] = -J
    return H


def density_and_corr(psi, basis, L):
    """<n_m> 与 G[m,mp]=<e^{i a_m} e^{-i a_mp}>（先在 mp 降，再在 m 升）。"""
    idx = {s: i for i, s in enumerate(basis)}
    nm = np.zeros(L)
    G = np.zeros((L, L), dtype=complex)
    for i, st in enumerate(basis):
        w = abs(psi[i]) ** 2
        for m in range(L):
            nm[m] += st[m] * w
        for mp in range(L):
            if st[mp] == 0:
                continue
            t = list(st)
            t[mp] -= 1
            ci = np.conj(psi[i])
            for m in range(L):
                tt = list(t)
                tt[m] += 1
                G[m, mp] += np.conj(psi[idx[tuple(tt)]]) * ci
    return nm, G


def z2_off(G, L, win):
    """扣除对角项的窗口相干度。"""
    half = win // 2
    out = np.zeros(L)
    for c in range(L):
        lo, hi = max(0, c - half), min(L, c + half + 1)
        W = range(lo, hi)
        n = hi - lo
        if n < 2:
            out[c] = 0.0
            continue
        tot = 0.0
        for m in W:
            for mp in W:
                if m != mp:
                    tot += G[m, mp].real
        out[c] = tot / (n * (n - 1))
    return out


def run(L, N, U, J, k, win=WIN):
    basis = fock_basis(L, N)
    mc = (L - 1) / 2
    V = [0.5 * k * (m - mc) ** 2 for m in range(L)]
    H = build_H(basis, L, U, J, V)
    ev, vec = np.linalg.eigh(H)
    gap = float(ev[1] - ev[0])
    psi = vec[:, 0]
    nm, G = density_and_corr(psi, basis, L)
    p = nm / nm.sum()
    z2 = z2_off(G, L, win)
    C = z2 / z2.sum()
    return p, z2, C, gap


def sp(a, b):
    return float(spearmanr(a, b).statistic)


def l1(a, b):
    return float(0.5 * np.sum(np.abs(np.asarray(a) - np.asarray(b))))


def main():
    L, N = 8, 5
    print("=== 冒烟 ===")
    p0, z20, C0, gap0 = run(L, N, 0.0, 1.0, 0.1)
    print(f"维度={len(fock_basis(L,N))}  U=0 gap={gap0:.3e}  p 对称性 max|p-p_rev|={np.max(np.abs(p0-p0[::-1])):.1e}")
    print(f"z2_off 范围 [{z20.min():.3f},{z20.max():.3f}]  归一 {C0.sum():.12f}")
    # 复现既有读数：U=0,k=0.1 的 Spearman 应为 +1.000（探查值）
    s0 = sp(p0, C0)
    print(f"复现探查：U=0 Spearman={s0:+.3f}（期望 +1.000）")

    print("\n=== 十一档 ===")
    grid = [(U, 0.1) for U in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)] + [(1.0, k) for k in (0.05, 0.2, 0.5, 1.0)]
    data = {}
    for U, k in grid:
        data[(U, k)] = run(L, N, U, 1.0, k)

    print("\n=== 判据表 ===")
    results = {}

    # J1 精确同一判否
    j1_vals = {key: l1(d[0], d[2]) for key, d in data.items()}
    j1_ok = all(v > 0.03 for v in j1_vals.values())
    for key, v in j1_vals.items():
        print(f"J1 U={key[0]:<5} k={key[1]:<5} L1={v:.4f}")
    print(f"J1 汇总 min={min(j1_vals.values()):.4f} 阈值>0.03 -> {'PASS' if j1_ok else 'FAIL'}")
    results["J1"] = j1_ok

    # J2 弱相互作用同向
    j2_vals = [sp(data[(U, 0.1)][0], data[(U, 0.1)][2]) for U in (0.0, 0.5)]
    j2_ok = all(v > 0.95 for v in j2_vals)
    print(f"J2 弱相互作用 Spearman={[f'{v:+.3f}' for v in j2_vals]} 阈值>0.95 -> {'PASS' if j2_ok else 'FAIL'}")
    results["J2"] = j2_ok

    # J3 强相互作用反向
    j3_vals = [sp(data[(U, 0.1)][0], data[(U, 0.1)][2]) for U in (8.0, 16.0)]
    j3_ok = all(v < -0.9 for v in j3_vals)
    print(f"J3 强相互作用 Spearman={[f'{v:+.3f}' for v in j3_vals]} 阈值<-0.9 -> {'PASS' if j3_ok else 'FAIL'}")
    results["J3"] = j3_ok

    # J4 U 扫描单调降
    Us = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
    sU = [sp(data[(U, 0.1)][0], data[(U, 0.1)][2]) for U in Us]
    j4 = sp(Us, sU)
    j4_ok = j4 < -0.95
    print(f"J4 Spearman(U)={[f'{v:+.3f}' for v in sU]} 秩相关={j4:+.3f} 阈值<-0.95 -> {'PASS' if j4_ok else 'FAIL'}")
    results["J4"] = j4_ok

    # J5 阱强依赖（非严格单调：饱和到 +1 允许相等）
    ks = (0.05, 0.1, 0.2, 0.5)
    sk = [sp(data[(1.0, k)][0], data[(1.0, k)][2]) for k in ks]
    mono = all(sk[i] <= sk[i + 1] + 1e-9 for i in range(len(sk) - 1))
    j5_ok = mono and sk[2] > 0.99 and sk[3] > 0.99
    print(f"J5 Spearman(k)={[f'{v:+.3f}' for v in sk]} 非严格单调={mono} -> {'PASS' if j5_ok else 'FAIL'}")
    results["J5"] = j5_ok

    # J6 恒真对照（200 次排列分布：中位数与 95% 分位）
    rng = np.random.default_rng(SEED)
    j6_med, j6_p95 = [], []
    for key, d in data.items():
        vals = [abs(sp(d[0], rng.permutation(d[2]))) for _ in range(200)]
        j6_med.append(float(np.median(vals)))
        j6_p95.append(float(np.percentile(vals, 95)))
    j6_ok = max(j6_med) < 0.35 and max(j6_p95) < 0.85
    print(f"J6 恒真对照 中位数 max={max(j6_med):.3f}（<0.35），95%分位 max={max(j6_p95):.3f}（<0.85） -> {'PASS' if j6_ok else 'FAIL'}")
    results["J6"] = j6_ok

    # J7 基态非简并
    gaps = {key: d[3] for key, d in data.items()}
    j7_ok = min(gaps.values()) > 0.4
    print(f"J7 能隙 min={min(gaps.values()):.3f} 阈值>0.4 -> {'PASS' if j7_ok else 'FAIL'}")
    results["J7"] = j7_ok

    # J8 尺寸稳定 + J9 过渡点尺寸右移
    L2, N2 = 10, 6
    print(f"J8/J9 计算 L={L2} N={N2} 维={len(fock_basis(L2,N2))} ...")
    p2a, _, C2a, gap2a = run(L2, N2, 0.0, 1.0, 0.1)
    p2b, _, C2b, gap2b = run(L2, N2, 64.0, 1.0, 0.1)
    p2c, _, C2c, gap2c = run(L2, N2, 8.0, 1.0, 0.1)
    s2a, s2b, s2c = sp(p2a, C2a), sp(p2b, C2b), sp(p2c, C2c)
    j8_ok = (s2a > 0.9) and (s2b < -0.9) and min(gap2a, gap2b, gap2c) > 0.4
    print(f"J8 L=10: U=0 Spearman={s2a:+.3f}（期望>0.9），U=64 Spearman={s2b:+.3f}（期望<-0.9），"
          f"能隙 min={min(gap2a,gap2b,gap2c):.3f} -> {'PASS' if j8_ok else 'FAIL'}")
    results["J8"] = j8_ok
    sL8_U8 = sp(data[(8.0, 0.1)][0], data[(8.0, 0.1)][2])
    j9_shift = s2c - sL8_U8
    j9_ok = j9_shift > 0.15
    print(f"J9 过渡点右移：L=8 U=8 Spearman={sL8_U8:+.3f}，L=10 U=8 Spearman={s2c:+.3f}，差={j9_shift:+.3f}（>0.15） -> {'PASS' if j9_ok else 'FAIL'}")
    results["J9"] = j9_ok

    print("\n=== 汇总 ===")
    for k in ("J1", "J2", "J3", "J4", "J5", "J6", "J7", "J8", "J9"):
        print(f"{k}: {'PASS' if results[k] else 'FAIL'}")
    npass = sum(1 for v in results.values() if v)
    print(f"判据通过 {npass}/9")

    # ---- 图 ----
    os.makedirs("验证脚本/images", exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.9))
    x = np.arange(L)
    axes[0].plot(x, data[(0.0, 0.1)][0], "o-", label=r"$p_m$ 人头数份额", color="#1a5fb4")
    axes[0].plot(x, data[(0.0, 0.1)][2], "s--", label=r"$C_m$ 队齐度份额", color="#c2570f")
    axes[0].set_title(r"弱相互作用 $U/J=0$：同向")
    axes[0].set_xlabel("格点 m")
    axes[0].legend(fontsize=8)
    axes[1].plot(x, data[(16.0, 0.1)][0], "o-", label=r"$p_m$", color="#1a5fb4")
    axes[1].plot(x, data[(16.0, 0.1)][2], "s--", label=r"$C_m$", color="#c2570f")
    axes[1].set_title(r"强相互作用 $U/J=16$：反向")
    axes[1].set_xlabel("格点 m")
    axes[1].legend(fontsize=8)
    axes[2].plot(Us, sU, "d-", color="#7a3e9d")
    axes[2].axhline(0, color="gray", lw=0.8)
    axes[2].set_xscale("log", base=2)
    axes[2].set_xlabel(r"$U/J$")
    axes[2].set_ylabel(r"Spearman$(p,C)$")
    axes[2].set_title("同向到反向的过渡")
    fig.tight_layout()
    outp = "验证脚本/images/p2121_rotor_unified.png"
    fig.savefig(outp, dpi=150)
    print(f"\n图已存：{outp}")

    if npass != 9:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
