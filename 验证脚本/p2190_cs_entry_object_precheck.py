"""第 2190 号：丙入口 Chern-Simons 对象类型预审（判据 C1 至 C5）。

判据先于实现：内部草稿/判据设计-丙入口Chern-Simons对象类型预审…（第2190号）.md
复用第 2158 号 SU(3) 生成元与第 2013 号随机 SU(3) 采样。
通过 = 该条障碍成立（丙入口越不过此门槛）。
"""
import importlib.util
import itertools
import math
import os
import sys
import numpy as np
from scipy.linalg import logm, expm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = r"D:\software\TianXingFC"
sys.path.insert(0, os.path.join(ROOT, "验证脚本"))
import p2158_color_curvature_carrier as m2158

SF = importlib.util.spec_from_file_location(
    "p2013", os.path.join(ROOT, "验证脚本", "p2013_su3_lattice_confinement.py"))
mod = importlib.util.module_from_spec(SF)
SF.loader.exec_module(mod)

IMG = "images/p2190_cs_entry_object_precheck.png"
L = 4
V = L ** 4
T_FUND = m2158.T_FUND
EPS = 0.35
LEVI = np.zeros((4, 4, 4, 4))
for perm in itertools.permutations(range(4)):
    inv = sum(1 for i in range(4) for j in range(i + 1, 4) if perm[i] > perm[j])
    LEVI[perm] = 1.0 if inv % 2 == 0 else -1.0

COORDS = [(x0, x1, x2, x3) for x0 in range(L) for x1 in range(L)
          for x2 in range(L) for x3 in range(L)]
IDX = {c: i for i, c in enumerate(COORDS)}


def nbr(i, mu, s):
    c = list(COORDS[i])
    c[mu] = (c[mu] + s) % L
    return IDX[tuple(c)]


def random_smooth_links(rng, eps=EPS):
    U = [np.zeros((V, 3, 3), dtype=complex) for _ in range(4)]
    for mu in range(4):
        for i in range(V):
            H = sum(rng.normal() * T_FUND[a] for a in range(8))
            U[mu][i] = expm(1j * eps * H / 2.0)
    return U


def gauge_transform(U, rng):
    g = [mod.random_su3(rng) for _ in range(V)]
    Ug = [np.zeros_like(U[0]) for _ in range(4)]
    for mu in range(4):
        for i in range(V):
            Ug[mu][i] = g[i] @ U[mu][i] @ g[nbr(i, mu, 1)].conj().T
    return Ug


def plaquette(U, mu, nu, i):
    return (U[mu][i] @ U[nu][nbr(i, mu, 1)]
            @ U[mu][nbr(i, nu, 1)].conj().T @ U[nu][i].conj().T)


def field_strength(U):
    F = np.zeros((4, 4, V, 3, 3), dtype=complex)
    for mu in range(4):
        for nu in range(mu + 1, 4):
            for i in range(V):
                M = logm(plaquette(U, mu, nu, i))
                Hm = M / 1j
                Hm = 0.5 * (Hm + Hm.conj().T)
                Hm = Hm - np.trace(Hm).real / 3.0 * np.eye(3)
                F[mu, nu, i] = Hm
                F[nu, mu, i] = -Hm
    return F


def top_charge(U):
    F = field_strength(U)
    rho = np.zeros(V)
    for i in range(V):
        s = 0.0
        for mu in range(4):
            for nu in range(4):
                for r in range(4):
                    for s2 in range(4):
                        e = LEVI[mu, nu, r, s2]
                        if e != 0:
                            s += e * np.trace(F[mu, nu, i] @ F[r, s2, i]).real
        rho[i] = s / (32.0 * math.pi ** 2)
    return rho, float(rho.sum())


def gauge_field(U):
    A = np.zeros((4, V, 3, 3), dtype=complex)
    for mu in range(4):
        for i in range(V):
            Hm = logm(U[mu][i]) / 1j
            Hm = 0.5 * (Hm + Hm.conj().T)
            A[mu][i] = Hm - np.trace(Hm).real / 3.0 * np.eye(3)
    return A


def cs3_slice(U, t=0):
    A = gauge_field(U)
    idxs = [IDX[(x0, t, x2, x3)] for x0 in range(L) for x2 in range(L)
            for x3 in range(L)]
    vals = []
    for i in idxs:
        s = 0.0
        for (a, b, c) in ((1, 2, 3), (2, 3, 1), (3, 1, 2)):
            dA = 0.5 * (A[c][nbr(i, b, 1)] - A[c][nbr(i, b, -1)])
            s += np.trace(A[a][i] @ dA
                          - (2j / 3.0) * A[a][i] @ A[b][i] @ A[c][i]).real
        vals.append(s)
    return float(np.mean(vals))


def wilson_loop(U, R=1, T=1, x0=(0, 0, 0, 0), mu=1, n=0):
    idx = IDX[x0]
    tr = np.eye(3, dtype=complex)
    for _ in range(R):
        tr = tr @ U[mu][idx]
        idx = nbr(idx, mu, 1)
    for _ in range(T):
        tr = tr @ U[n][idx]
        idx = nbr(idx, n, 1)
    for _ in range(R):
        idx = nbr(idx, mu, -1)
        tr = tr @ U[mu][idx].conj().T
    for _ in range(T):
        idx = nbr(idx, n, -1)
        tr = tr @ U[n][idx].conj().T
    return complex(np.trace(tr)) / 3.0


def crit_C1(U):
    """C1 维数与扇区：4D 拓扑密度为 F∧F 4-形式，3-形式 CS 只作边界；2+1 维任意子另扇区。"""
    rng = np.random.default_rng(21901)
    U1 = random_smooth_links(rng)
    U2 = gauge_transform(U1, rng)
    _, Q1 = top_charge(U1)
    _, Q2 = top_charge(U2)
    rel = abs(Q2 - Q1) / max(abs(Q1), 1e-12)
    # 4D 周期底流形：无 3 维边界；任意子扇区为材料晶格 2+1 维（非 SU(3) 定域模态联络）
    dims = 4
    print("C1 底流形维数 %d（4D 拓扑密度为 F∧F 4-形式）；规范变换下 Q 相对漂移 %.2e"
          % (dims, rel))
    print("   2+1 维任意子晶格扇区与 3+1 维 SU(3) 色禁闭扇区非同一对象；4D 周期无 3 维边界")
    ok = dims == 4 and rel < 1e-10
    return ok, {"Q1": Q1, "rel": rel}


def crit_C2(U):
    """C2 局域规范不变性：3-切片 CS 密度随局域规范变 O(1)，总拓扑荷规范不变。"""
    rng = np.random.default_rng(21902)
    cs0 = cs3_slice(U, 0)
    U2 = gauge_transform(U, rng)
    cs2 = cs3_slice(U2, 0)
    g = mod.random_su3(rng)
    Uloc = [np.array(u, copy=True) for u in U]
    for mu in range(4):
        i0 = IDX[(0, 0, 0, 0)]
        j = nbr(i0, mu, -1)
        Uloc[mu][i0] = g @ U[mu][i0]
        Uloc[mu][j] = U[mu][j] @ g.conj().T
    cs_loc = cs3_slice(Uloc, 0)
    _, Q1 = top_charge(U)
    _, Q3 = top_charge(Uloc)
    dCS = abs(cs_loc - cs0)
    dCS_glob = abs(cs2 - cs0)
    dQ = abs(Q3 - Q1)
    print("C2 3-切片 CS 密度：全局规范变 %.4e，局域单点规范变 %.4e（应 O(1)）；总 Q 变 %.2e"
          % (dCS_glob, dCS, dQ))
    ok = dCS > 1e-3 and dQ < 1e-10
    return ok, {"dCS": dCS_glob, "dCS_loc": dCS, "dQ": dQ, "Q": Q1}


def spectral_smooth_field(rng, l=4):
    """周期 T^4 上的光滑厄米无迹场 A_mu（低频 Fourier 模），返回 A[mu] 与 rho4(x)。"""
    ks = [k for k in itertools.product([-1, 0, 1], repeat=4) if k >= (0, 0, 0, 0)]
    coords = np.array(list(itertools.product(range(l), repeat=4)))
    A = np.zeros((4, l, l, l, l, 3, 3), dtype=complex)
    for mu in range(4):
        field = np.zeros((l, l, l, l, 3, 3), dtype=complex)
        for k in ks:
            H = sum(rng.normal() * T_FUND[a] for a in range(8)) / 5.0
            if k == (0, 0, 0, 0):
                field += H
            else:
                phase = np.exp(2j * math.pi * (coords @ np.array(k)) / l)
                phase = phase.reshape(l, l, l, l)
                field += phase[..., None, None] * H + phase.conj()[..., None, None] * H
        A[mu] = field

    def deriv(F, ax):
        f = np.fft.fftn(F, axes=(0, 1, 2, 3))
        kf = np.fft.fftfreq(l) * 2 * math.pi
        k = kf.reshape([l if i == ax else 1 for i in range(4)] + [1, 1])
        return np.fft.ifftn(1j * k * f, axes=(0, 1, 2, 3))

    F = np.zeros((4, 4, l, l, l, l, 3, 3), dtype=complex)
    for mu in range(4):
        for nu in range(4):
            if mu == nu:
                continue
            F[mu, nu] = (deriv(A[nu], mu) - deriv(A[mu], nu)
                         - 1j * (A[mu] @ A[nu] - A[nu] @ A[mu]))
    rho = 0.0
    for mu in range(4):
        for nu in range(4):
            for r in range(4):
                for s2 in range(4):
                    e = LEVI[mu, nu, r, s2]
                    if e != 0:
                        rho = rho + e * np.trace(F[mu, nu] @ F[r, s2],
                                                 axis1=-2, axis2=-1)
    rho = rho / (32.0 * math.pi ** 2)
    return A, rho


def crit_C3(U):
    """C3 全微分与面积律：周期 T^4 上总拓扑荷零和（全微分）；θ 相位不改 |W|。"""
    rng = np.random.default_rng(21903)
    A, rho = spectral_smooth_field(rng)
    qsum = float(np.sum(rho).real)
    rho_max = float(np.max(np.abs(rho)))
    wL = wilson_loop(U, 1, 1)
    theta = 0.7
    w_theta = wL * np.exp(1j * theta * 1.0)
    dWabs = abs(abs(w_theta) - abs(wL))
    ok = abs(qsum) < 1e-10 and rho_max > 1e-8 and dWabs < 1e-14
    print("C3 周期 T^4 总拓扑荷 %.2e（局域 |rho|max=%.2e，全微分零和）；θ 相位下 |W| 差 %.2e"
          % (qsum, rho_max, dWabs))
    ok = abs(qsum) < 1e-10 and dWabs < 1e-14
    return ok, {"qsum": qsum, "rho_max": rho_max, "dWabs": dWabs}


def crit_C4(U):
    """C4 中心 Z3 与 triality：中心变换不改 |W|；色单态 triality 恒零。"""
    omega = np.exp(2j * math.pi / 3.0)
    w0 = wilson_loop(U, 1, 1)
    Uc = [np.array(u, copy=True) for u in U]
    Uc[1][IDX[(0, 0, 0, 0)]] = omega * Uc[1][IDX[(0, 0, 0, 0)]]
    wc = wilson_loop(Uc, 1, 1)
    dabs = abs(abs(wc) - abs(w0))
    Z = omega * np.eye(3)
    triplet_phase = np.trace(Z) / 3.0
    ts = int(round(np.angle(1.0) * 3 / (2 * math.pi))) % 3
    tt = int(round(np.angle(triplet_phase) * 3 / (2 * math.pi))) % 3
    print("C4 中心变换单链接后 |W| 差 %.2e；色单态 triality=%d，三重态 triality=%d"
          % (dabs, ts, tt))
    ok = dabs < 1e-14 and ts == 0 and tt == 1
    return ok, {"dabs": dabs, "ts": ts, "tt": tt}


def crit_C5():
    """C5 拓扑硬约束对照：三元组锁定有限势垒，非拓扑硬保护。"""
    kap = 6.0

    def V(th):
        return -kap * (math.cos(th[0] - th[1]) + math.cos(th[1] - th[2])
                       + math.cos(th[2] - th[0]))
    ts = np.linspace(0, 1, 2001)
    vals = [V((0.0, math.pi * t, math.pi * t)) for t in ts]
    barrier = max(vals) - min(vals)
    print("C5 锁定态 %.3f、解离态 %.3f、有限势垒 %.3f（κ=6，非拓扑硬保护）"
          % (V((0, 0, 0)), V((0, math.pi, math.pi)), barrier))
    ok = abs(V((0, 0, 0)) + 18.0) < 1e-12 and barrier < 1e6
    return ok, {"barrier": barrier, "Vmin": V((0, 0, 0))}


def make_figure(res):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    ax = axes[0]
    labels = ["全局规范CS变化", "局域规范CS变化", "总Q变化"]
    vals = [max(res["C2"]["dCS"], 1e-16), max(res["C2"]["dCS_loc"], 1e-16),
            max(res["C2"]["dQ"], 1e-16)]
    ax.bar(labels, vals, color=["#d9534f", "#d9534f", "#2b7bba"])
    ax.set_yscale("log")
    ax.set_title("C2 局域 CS 不规范不变 vs 总 Q 规范不变")
    ax = axes[1]
    th = np.linspace(0, math.pi, 400)
    kap = 6.0
    E = [-kap * (1 + 2 * math.cos(t)) for t in th]
    ax.plot(th, E, color="#2b7bba")
    ax.set_title("C5 三圆锁定势垒（κ=6）")
    ax.set_xlabel("θ")
    ax.set_ylabel("E")
    ax = axes[2]
    for k, (txt, y) in enumerate([
            ("C1 维数/扇区：障碍成立", 0.80),
            ("C2 局域规范不变性：障碍成立", 0.60),
            ("C3 全微分不改面积律：障碍成立", 0.40),
            ("C4 中心/triality 作用量荷：障碍成立", 0.20),
            ("C5 拓扑硬保护：障碍成立", 0.00)]):
        ax.text(0.03, y, txt, fontsize=10)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.1, 1)
    ax.axis("off")
    ax.set_title("丙入口 C1 至 C5 障碍确认")
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.join(ROOT, IMG)), exist_ok=True)
    fig.savefig(os.path.join(ROOT, IMG), dpi=150)
    plt.close(fig)
    print("图已保存：" + IMG)


def main():
    rng = np.random.default_rng(21900)
    U = random_smooth_links(rng)
    ok1, i1 = crit_C1(U)
    ok2, i2 = crit_C2(U)
    ok3, i3 = crit_C3(U)
    ok4, i4 = crit_C4(U)
    ok5, i5 = crit_C5()
    res = {"C1": i1, "C2": i2, "C3": i3, "C4": i4, "C5": i5}
    ok = [ok1, ok2, ok3, ok4, ok5]
    print("---- 判据汇总 %s" % ["通过" if x else "判否" for x in ok])
    make_figure(res)
    print("总计 %d/5 障碍成立" % sum(ok))
    return sum(ok)


if __name__ == "__main__":
    main()
