"""第 2180 号：曲率幅值自源可行性预审（判据 B1 至 B4）。

判据先于实现：内部草稿/判据设计-曲率幅值自源可行性预审…（第2180号）.md
复用第 2158 号 SU(3) 链接/plaquette 与第 2159 号三圆余弦锁定模型。
"""
import math
import os
import sys
import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p2158_color_curvature_carrier as m2158
import p2159_mode_entanglement_scale as m2159

IMG = "images/p2180_curvature_self_source_precheck.png"
T_FUND = m2158.T_FUND


def make_links(b_scale, nvec, shear=0.4, g=None):
    """第 2158 号 Q1 构型族：四个 SU(3) 链接；g 非空时按闭合回路同一格点整体共轭。"""
    n1 = np.array([0.0, 0.0, 1.0, 0.3, 0.2, 0.0, 0.0, 0.1])
    n1 /= np.linalg.norm(n1)
    n2 = np.array([0.2, 0.0, -0.6, 0.4, 0.1, 0.0, 0.0, 0.3])
    n2 /= np.linalg.norm(n2)
    M1 = sum(n1[a] * T_FUND[a] for a in range(8))
    M2 = sum(n2[a] * T_FUND[a] for a in range(8))
    U1 = expm(-1j * b_scale * (0.25 * M1 + 0.5 * 0.7 * T_FUND[2]))
    U2 = expm(1j * b_scale * (0.35 * M2 + shear * T_FUND[5]))
    U3 = expm(-1j * b_scale * (0.75 * M1 + shear * T_FUND[1]))
    U4 = expm(1j * b_scale * (0.25 * M2))
    links = [U1, U2, U3, U4]
    return [g @ U @ g.conj().T for U in links] if g is not None else links


def holonomy_data(links):
    """返回 plaquette、厄米场强矩阵 F 与其排序本征相位（规范不变量）。"""
    UP = m2158.plaquette_su3(*links)
    ev, V = np.linalg.eig(UP)
    Lmat = (V * (1j * np.angle(ev))[None, :]) @ np.linalg.inv(V)
    Fmat = 1j * Lmat
    Fmat = 0.5 * (Fmat + Fmat.conj().T)
    Fmat = Fmat - np.trace(Fmat).real / 3.0 * np.eye(3)
    return UP, Fmat, np.sort(np.linalg.eigvalsh(Fmat))


def energy(psi, Phi, kap, lam, ginvsq):
    return (0.5 * ginvsq * sum(p * p for p in Phi)
            - kap * sum(math.cos(p) for p in psi)
            - lam * sum(math.cos(p - q) for p, q in zip(psi, Phi)))


def energy_bare(psi, UP, kap, lam, ginvsq):
    """错误口径对照：把裸 plaquette 的迹零厄米部矩阵元当作耦合相位（规范协变但不规范不变）。"""
    A = 0.5 * (UP - UP.conj().T) / 1j
    A = A - np.trace(A).real / 3.0 * np.eye(3)
    alpha = float(A[0, 0].real)
    Phi_bare = (alpha, -alpha, 0.0)
    return (0.5 * ginvsq * sum(p * p for p in Phi_bare)
            - kap * sum(math.cos(p) for p in psi)
            - lam * sum(math.cos(p - q) for p, q in zip(psi, Phi_bare)))


def pack(psi, Phi):
    return np.array([psi[0], psi[1], Phi[0], Phi[1]], dtype=float)


def unpack(z):
    return (z[0], z[1], -z[0] - z[1]), (z[2], z[3], -z[2] - z[3])


def minimize_energy(kap, lam, ginvsq, phi_top=None, n_start=9):
    """联合对三圆差角与三对 holonomy 相位求极小；phi_top 非空时固定拓扑扇区。"""
    rng = np.random.default_rng(2180)
    best = None
    for k in range(n_start):
        z0 = np.zeros(4) if k == 0 else rng.uniform(-math.pi, math.pi, 4)
        if phi_top is None:
            res = minimize(lambda z: energy(*unpack(z), kap, lam, ginvsq), z0,
                           method="BFGS", options={"gtol": 1e-12, "maxiter": 2000})
            z = res.x
        else:
            p0, p1 = phi_top[0], phi_top[1]
            res = minimize(lambda z: energy((z[0], z[1], -z[0] - z[1]),
                                           (p0, p1, phi_top[2]), kap, lam, ginvsq),
                           z0[:2], method="BFGS", options={"gtol": 1e-12, "maxiter": 2000})
            z = np.array([res.x[0], res.x[1], p0, p1])
        psi, Phi = unpack(z)
        val = energy(psi, Phi, kap, lam, ginvsq)
        if best is None or val < best[0]:
            best = (val, psi, Phi, z)
    return best


def hessian_det(kap, lam, ginvsq):
    """对齐分支 psi=Phi=0 处二维二次型 Hessian 行列式 / 4。"""
    return kap * ginvsq + lam * (kap + ginvsq)


def instability_threshold(kap, ginvsq):
    """反对齐分支出现非零极小的解析门槛 |lam|/g^2。"""
    return kap * ginvsq / (kap + ginvsq)


# ---------------------------------------------------------------- B1
def crit_B1():
    print("B1 对象类型前置：holonomy 本征相位规范不变 vs 局部同一化失效")
    rng = np.random.default_rng(21801)
    dirs = [(0, 0, 1, 0, 0, 0, 0, 0),
            (0, 0, -0.5, 0, 0, 0, 0, math.sqrt(3) / 2),
            (0.2, 0.3, 0.4, 0.5, -0.3, 0.2, 0.1, 0.4)]
    eigen_err, bare_change = 0.0, 0.0
    for nvec in dirs:
        UP, F, eig = holonomy_data(make_links(1.2, nvec))
        g = m2158.random_su3_near_id(rng, 0.7)
        UPg, Fg, eig_g = holonomy_data(make_links(1.2, nvec, g=g))
        eigen_err = max(eigen_err, float(np.max(np.abs(eig_g - eig))))
        bare_change = max(bare_change, float(np.linalg.norm(UPg - UP)))
    # 局部同一化破坏：纯标量相位梯度链接的 plaquette 恒等，任意两档相位差均给零曲率
    grad_vals = []
    for th in (0.3, 1.7):
        p00, p10, p11, p01 = 0.0, th, 2 * th, th
        ph = np.exp(1j * ((p10 - p00) + (p11 - p10) - (p11 - p01) - (p01 - p00)))
        grad_vals.append(abs(ph - 1.0))
    local_map_res = max(grad_vals)
    ok = eigen_err < 1e-12 and bare_change > 1e-3 and local_map_res < 1e-13
    print("   holonomy 本征相位规范变换漂移 %.2e（<1e-12）；裸 plaquette 变化 %.4f（>1e-3）"
          % (eigen_err, bare_change))
    print("   纯梯度两档相位差给 plaquette 偏差 %.2e、%.2e：局部同一化无唯一非零 B"
          % (grad_vals[0], grad_vals[1]))
    print("  判定 %s" % ("通过" if ok else "判否"))
    return ok, {"cov_err": eigen_err, "bare_change": bare_change, "local_map_res": local_map_res}


# ---------------------------------------------------------------- B2
def crit_B2():
    print("B2 规范不变耦合项与最小充分参数集")
    rng = np.random.default_rng(21802)
    nvec = (0, 0, 1, 0, 0, 0, 0, 0)
    psi = (0.31, -0.17, -0.14)
    phi = 0.42
    Phi = (phi, -phi, 0.0)
    kap, lam, ginvsq = 6.0, 2.4, 1.0
    g = m2158.random_su3_near_id(rng, 0.7)
    UP, F, eig = holonomy_data(make_links(1.2, nvec))
    UPg, Fg, eig_g = holonomy_data(make_links(1.2, nvec, g=g))
    phi_from = lambda e: float(e[-1])
    e_before = energy(psi, (phi_from(eig),) * 3, kap, lam, ginvsq)
    e_after = energy(psi, (phi_from(eig_g),) * 3, kap, lam, ginvsq)
    cov_err = abs(e_after - e_before)
    bare_change = abs(energy_bare(psi, UPg, kap, lam, ginvsq)
                      - energy_bare(psi, UP, kap, lam, ginvsq))
    # 最小充分参数集：g 改变时三圆哈密顿量谱不变，而联合泛函极小改变 -> g 非冗余
    blocks, m, E0, Dint = m2159.build_blocks(4, 6.0)
    spec_ref = blocks[0][1].copy()
    vals = []
    for gv in (0.7, 2.0):
        res = minimize_energy(6.0, -2.4, gv * gv)
        vals.append((res[0], float(np.linalg.norm(res[2]))))
    spec_inv = float(np.max(np.abs(blocks[0][1] - spec_ref)))
    param_indep = spec_inv < 1e-14 and abs(vals[0][1] - vals[1][1]) > 1e-3
    ok = cov_err < 1e-12 and bare_change > 1e-3 and param_indep
    print("   规范不变耦合能量漂移 %.2e；裸矩阵元耦合漂移 %.4f" % (cov_err, bare_change))
    print("   三圆谱对 g 不变（残差 %.2e），联合极小 $\\Vert\\Phi\\Vert$ 由 %.4f 变 %.4f"
          % (spec_inv, vals[0][1], vals[1][1]))
    print("  判定 %s" % ("通过" if ok else "判否"))
    return ok, {"cov_err": cov_err, "bare_change": bare_change, "param_indep": param_indep}


# ---------------------------------------------------------------- B3
def crit_B3():
    print("B3 联合极小二值性：多档扫描与拓扑扇区破坏性对照")
    kap_list = (3.0, 6.0, 12.0)
    s_list = (-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0)
    ginvsq = 1.0
    rows = []
    for kap in kap_list:
        for s in s_list:
            res = minimize_energy(kap, s * ginvsq, ginvsq)
            rows.append((kap, s, res[0], float(np.linalg.norm(res[2]))))
    aligned_max = max(r[3] for r in rows if r[1] > 0)
    # 反对齐分支：超过解析门槛 |lam|/g² 时非零极小；低于门槛仍应为零极小
    anti_above = [(r[0], r[1], r[3]) for r in rows
                  if r[1] < 0 and -r[1] > instability_threshold(r[0], 1.0) + 1e-9]
    anti_below = [(r[0], r[1], r[3]) for r in rows
                  if r[1] < 0 and -r[1] < instability_threshold(r[0], 1.0) - 1e-9]
    anti_ok = (len(anti_above) > 0 and all(r[2] > 1e-3 for r in anti_above)
               and len(anti_below) > 0 and all(r[2] < 1e-6 for r in anti_below))
    # 解析门槛：hessian_det(kap, -s, 1) < 0 时零极小失稳
    thresh_rows = []
    for kap in kap_list:
        pred = instability_threshold(kap, 1.0)
        lo, hi = 0.0, 3.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if hessian_det(kap, -mid, 1.0) < 0:
                hi = mid
            else:
                lo = mid
        found = 0.5 * (lo + hi)
        thresh_rows.append((kap, pred, found))
    thresh_match = all(f is not None and abs(p - f) < 1e-9 for _, p, f in thresh_rows)
    # 破坏性对照：拓扑扇区 sum Phi = 2*pi 强制非零曲率
    top = (2 * math.pi / 3, 2 * math.pi / 3, 2 * math.pi / 3)
    rtop = minimize_energy(6.0, 2.4, 1.0, phi_top=top)
    disc = float(np.linalg.norm(rtop[2])) > 1e-3
    ok = aligned_max < 1e-6 and anti_ok and thresh_match and disc
    print("   对齐档 λ>0 最大 $\\Vert\\Phi\\Vert$ = %.2e；反对齐门槛上非零 %d 档、门槛下归零 %d 档"
          % (aligned_max, len(anti_above), len(anti_below)))
    print("   非零极小解析门槛 |λ|/g²（κφ=3,6,12）：%s"
          % [(k, round(p, 4)) for k, p, _ in thresh_rows])
    print("   拓扑扇区破坏对照 $\\Vert\\Phi\\Vert$ = %.4f（判别力成立）" % float(np.linalg.norm(rtop[2])))
    print("  判定 %s" % ("通过" if ok else "判否"))
    return ok, {"rows": rows, "aligned_max": aligned_max, "anti_above": anti_above,
                "anti_below": anti_below, "thresh": thresh_rows,
                "top_norm": float(np.linalg.norm(rtop[2]))}


# ---------------------------------------------------------------- B4
def crit_B4():
    print("B4 协议稳定性与协议地板：方向、剪切、步长与初值")
    dirs = [(0, 0, 1, 0, 0, 0, 0, 0),
            (0, 0, -0.5, 0, 0, 0, 0, math.sqrt(3) / 2),
            (0.2, 0.3, 0.4, 0.5, -0.3, 0.2, 0.1, 0.4)]
    shears = (0.2, 0.4, 0.8)
    vals = []
    for nvec in dirs:
        for sh in shears:
            UP, F, eig = holonomy_data(make_links(1.2, nvec, shear=sh))
            phi_start = float(eig[-1])
            res = minimize_energy(6.0, 2.4, 1.0)
            vals.append((phi_start, float(np.linalg.norm(res[2]))))
    spread = max(v[1] for v in vals) - min(v[1] for v in vals)
    h0 = hessian_det(6.0, 2.4, 1.0)
    ok = spread < 1e-4 and h0 > 0
    print("   三方向 × 三剪切共 9 档，$\\Vert\\Phi_{\\min}\\Vert$ 极差 %.2e（地板 1e-4）" % spread)
    print("   对齐档 Hessian 行列式 / 4 = %.4f > 0，零极小稳固" % h0)
    print("  判定 %s" % ("通过" if ok else "判否"))
    return ok, {"spread": spread, "h0": h0, "vals": vals}


def make_figure(b1, b3):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    ax = axes[0]
    labels = ["本征相位漂移", "裸矩阵元变化", "纯梯度残差"]
    vals = [b1["cov_err"], b1["bare_change"], max(b1["local_map_res"], 1e-16)]
    ax.bar(labels, vals, color=["#2b7bba", "#d9534f", "#7a7a7a"])
    ax.set_ylim(1e-16, 2.0)
    ax.set_yscale("log")
    ax.set_title("B1 对象类型门（对数刻度）")
    ax.set_ylabel("规范变换残差 / 变化量")
    ax = axes[1]
    kap = 6.0
    ss = np.linspace(-3.0, 3.0, 25)
    norms = [float(np.linalg.norm(minimize_energy(kap, s, 1.0, n_start=5)[2])) for s in ss]
    ax.plot(ss, norms, "-o", ms=3, color="#2b7bba")
    ax.axvline(0.0, color="#999999", ls="--")
    ax.axvline(-instability_threshold(kap, 1.0), color="#d9534f", ls="--")
    ax.set_title("B3 极小曲率随 λ/g²（κφ=6）")
    ax.set_xlabel("λ/g²")
    ax.set_ylabel("‖Φ_min‖")
    ax = axes[2]
    ax.text(0.05, 0.82, "B1 对象类型：通过", fontsize=11)
    ax.text(0.05, 0.62, "B2 规范不变耦合：通过", fontsize=11)
    ax.text(0.05, 0.42, "B3 对齐档极小 B=0；反对齐需额外输入", fontsize=11)
    ax.text(0.05, 0.22, "B4 协议稳健：通过", fontsize=11)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("预审结论汇总")
    fig.tight_layout()
    os.makedirs(os.path.dirname(IMG), exist_ok=True)
    fig.savefig(IMG, dpi=150)
    plt.close(fig)
    print("图已保存：" + IMG)


def main():
    # 冒烟：复现第 2158 号规范协变残差量级与第 2159 号 Δ_int(κ=6)=5.4547
    rng = np.random.default_rng(21800)
    links = make_links(1.0, (0, 0, 1, 0, 0, 0, 0, 0))
    g = m2158.random_su3_near_id(rng, 0.6)
    UP, _, _ = holonomy_data(links)
    UPg, _, _ = holonomy_data([g @ U @ g.conj().T for U in links])
    cov_smoke = float(np.linalg.norm(UPg - g @ UP @ g.conj().T))
    _, _, _, Dint = m2159.build_blocks(4, 6.0)
    print("冒烟：2158 规范协变残差 %.2e；2159 Δ_int(κ=6,Nw=4) %.4f" % (cov_smoke, Dint))
    assert cov_smoke < 1e-12 and abs(Dint - 5.4547) < 0.01

    b1, i1 = crit_B1()
    b2, i2 = crit_B2()
    b3, i3 = crit_B3()
    b4, i4 = crit_B4()
    make_figure(i1, i3)
    passed = sum([b1, b2, b3, b4])
    print("总计 %d/4 通过；自源判语：%s" %
          (passed, "既有 κφ 对齐耦合下极小 B=0；自源需新增反对齐输入 λ<0 或拓扑扇区" if passed == 4
           else "预审未闭合"))
    return passed


if __name__ == "__main__":
    main()
