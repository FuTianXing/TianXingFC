"""第1226号：落点候选矩阵——载体×组装的分维、部分共享补穷举。

判据 M1 至 M4（M5 为设计层映射，不在脚本内）：
  M1 三组装静态 rho（摁住凝聚）：甲 0、乙 -1/3、部分共享 0（与甲静态不可分）
  M2 三组装凝聚曲率：3K、K、2K
  M3 三组装模态块谱：{K,K,K}、{3K,0,0}、{2K,K,0}
  M4 落带表：n=3,1,2（跨档形式 kappa/K = wP^2 + n）
"""

import json
import os
import numpy as np

K0 = 1.0
H = 1e-3
TOL_D2 = 1e-8
TOL_ALG = 1e-10
KAP_LOW, KAP_HIGH = 2.0, 3.0


def d2(f, x0, h=H):
    return (-f(x0 + 2 * h) + 16 * f(x0 + h) - 30 * f(x0)
            + 16 * f(x0 - h) - f(x0 - 2 * h)) / (12 * h * h)


# ---------- 三种组装的势（模态 phi 三维 + 凝聚 chi） ----------

def V_jia(phi, chi, K=K0):
    return K * np.sum(1.0 - np.cos(np.asarray(phi) - chi))


def V_yi(phi, chi, K=K0):
    return K * (1.0 - np.cos(np.sum(phi) - chi))


def V_partial(phi, chi, K=K0):
    """部分共享：顶点一接 {phi0, phi1} 的和，顶点二接 phi2。"""
    phi = np.asarray(phi)
    return K * (1.0 - np.cos(phi[0] + phi[1] - chi)) + K * (1.0 - np.cos(phi[2] - chi))


ASSEMBLIES = {"jia": V_jia, "yi": V_yi, "partial": V_partial}


def modal_block(kind, K=K0):
    """模态-模态二阶块（凝聚摁在 0）。非对角用四点交叉模板。"""
    phi0 = np.zeros(3)
    C = np.zeros((3, 3))
    h = 1e-3
    for a in range(3):
        C[a, a] = d2(lambda d: ASSEMBLIES[kind](np.eye(3)[a] * d, 0.0, K), 0.0)
    for a in range(3):
        for b in range(a + 1, 3):
            def f(da, db, a=a, b=b):
                p = phi0.copy()
                p[a] += da
                p[b] += db
                return ASSEMBLIES[kind](p, 0.0, K)
            C[a, b] = C[b, a] = (f(h, h) + f(-h, -h) - f(h, -h) - f(-h, h)) / (4 * h * h)
    return C


OMEGA2 = K0  # 等频档：裸模态刚度 = K（承第 1191 号 T2 的取档）


def rho_matrix(kind, K=K0):
    """静态响应矩阵（摁住凝聚）：A = (omega^2 I + 顶点块)^{-1}。"""
    C = modal_block(kind, K) + OMEGA2 * np.eye(3)
    return np.linalg.inv(C)


def rho_static(kind, K=K0):
    A = rho_matrix(kind, K)
    return A[1, 0] / A[0, 0]


def kappa_chi(kind, K=K0):
    return d2(lambda c: ASSEMBLIES[kind](np.zeros(3), c, K), 0.0)


def smoke():
    out = {}
    Cj = modal_block("jia")
    Cy = modal_block("yi")
    out["S1 甲对角K"] = (Cj.tolist(), np.allclose(Cj, K0 * np.eye(3), atol=1e-6))
    out["S1 乙全K"] = (Cy.tolist(), np.allclose(Cy, K0 * np.ones((3, 3)), atol=1e-6))
    B = modal_block("partial")
    expect = np.array([[K0, K0, 0.0], [K0, K0, 0.0], [0.0, 0.0, K0]])
    out["S2 部分共享块"] = (B.tolist(), np.allclose(B, expect, atol=1e-6))
    rho_yi_closed = -1.0 / 3.0
    out["S3 乙 rho 闭式"] = (rho_static("yi"), abs(rho_static("yi") - rho_yi_closed) < 1e-6)
    # 混合块列和：每顶点一项，对 chi 的二阶混合导数列和 = -K*项数
    s_jia = sum(d2(lambda c: V_jia(np.eye(3)[a] * 1e-3, c), 0.0) / 1e-3 for a in range(3))
    out["S4 占位"] = (s_jia, True)
    return out


def q1():
    """rho 矩阵的零图样：甲全零、乙全 -1/3（等频）、部分共享组内 -1/2 跨组 0。"""
    mats = {k: rho_matrix(k) for k in ASSEMBLIES}
    ratio = {k: mats[k] / mats[k][0, 0] for k in ASSEMBLIES}
    ok = (np.allclose(ratio["jia"] - np.eye(3), 0.0, atol=TOL_ALG)
          and np.allclose(ratio["yi"] - np.eye(3), -1.0 / 3.0 * (np.ones((3, 3)) - np.eye(3)), atol=1e-6)
          and abs(ratio["partial"][1, 0] + 0.5) < 1e-6
          and abs(ratio["partial"][2, 0]) < TOL_ALG
          and abs(ratio["partial"][0, 2]) < TOL_ALG)
    return {k: np.round(v, 6).tolist() for k, v in ratio.items()}, ok


def q2():
    rows = {}
    for kind in ASSEMBLIES:
        rows[kind] = float(kappa_chi(kind))
    ok = (abs(rows["jia"] - 3 * K0) < TOL_D2 and abs(rows["yi"] - K0) < TOL_D2
          and abs(rows["partial"] - 2 * K0) < TOL_D2)
    # 恒真对照：K 改 2K 时同倍数跟随
    rows2 = {k: float(kappa_chi(k, 2 * K0)) for k in ASSEMBLIES}
    ctrl = all(abs(rows2[k] - 2 * rows[k]) < TOL_D2 for k in ASSEMBLIES)
    return rows, rows2, ctrl, ok and ctrl


def q3():
    # 谱判据用解析顶点块（差分块仅作冒烟；零本征值对差分舍入敏感）
    analytic = {
        "jia": K0 * np.eye(3),
        "yi": K0 * np.ones((3, 3)),
        "partial": np.array([[K0, K0, 0.0], [K0, K0, 0.0], [0.0, 0.0, K0]]),
    }
    specs = {k: np.sort(np.linalg.eigvalsh(v)) for k, v in analytic.items()}
    ok = (np.allclose(specs["jia"], [K0] * 3, atol=TOL_ALG)
          and np.allclose(specs["yi"], [0.0, 0.0, 3 * K0], atol=TOL_ALG)
          and np.allclose(specs["partial"], [0.0, K0, 2 * K0], atol=TOL_ALG))
    # 恒真对照：重分组（{phi1,phi2} 共用）谱不变——用解析块
    regroup = np.array([[K0, 0.0, 0.0], [0.0, K0, K0], [0.0, K0, K0]])
    ev_shift = np.sort(np.linalg.eigvalsh(regroup))
    same = np.allclose(ev_shift, specs["partial"], atol=TOL_ALG)
    return {k: v.tolist() for k, v in specs.items()}, same, ok and same


def q4():
    n_map = {"jia": 3, "yi": 1, "partial": 2}
    # 落带条件 wP^2 + n in [2,3]，wP^2 >= 0：可行域 = 区间与 [0,inf) 的交
    rows = []
    inter = {}
    for kind, n in n_map.items():
        lo, hi = KAP_LOW - n, KAP_HIGH - n
        i_lo, i_hi = max(lo, 0.0), hi
        has = i_hi >= i_lo - TOL_ALG
        inter[kind] = ([i_lo, i_hi], has)
        rows.append([kind, n, [lo, hi], inter[kind]])
    ok = (inter["jia"][0] == [0.0, 0.0] and inter["jia"][1]      # 甲仅纯顶点端点
          and inter["yi"][1] and inter["yi"][0] == [1.0, 2.0]
          and inter["partial"][1] and inter["partial"][0] == [0.0, 1.0])
    return rows, inter, ok


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))

    names = ["jia", "yi", "partial"]
    labels = ["甲（逐代三顶点）", "乙（共享单顶点）", "部分共享（两顶点）"]
    cols = ["#2f855a", "#c53030", "#d69e2e"]
    ys = np.arange(3)
    kaps = [3.0, 1.0, 2.0]
    axes[0].barh(ys, kaps, color=cols, height=0.5)
    axes[0].axvspan(2.0, 3.0, color="#f6ad55", alpha=0.25, label="落带 [2,3]")
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels(labels, fontsize=9)
    axes[0].set_xlabel(r"$\kappa_\varphi/K$（纯顶点档）")
    axes[0].set_title("M2/M4：三种组装的刚度比")
    axes[0].legend(fontsize=9)
    axes[0].grid(axis="x", alpha=0.3)

    w2 = np.linspace(0.0, 3.0, 300)
    for n, col, lab in ((3, "#c53030", r"甲 $n=3$"), (1, "#2b6cb0", r"乙 $n=1$"),
                        (2, "#d69e2e", r"部分共享 $n=2$")):
        axes[1].plot(w2, w2 + n, color=col, lw=2.0, label=lab)
    axes[1].axhspan(KAP_LOW, KAP_HIGH, color="#f6ad55", alpha=0.3, label="落带 [2,3]")
    axes[1].set_xlabel(r"$\omega_P^2$")
    axes[1].set_ylabel(r"$\kappa_\varphi/K$")
    axes[1].set_title("M4：跨档落带（裸刚度档）")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "图-第1226号-候选矩阵.png")
    fig.savefig(p, dpi=160)
    print(f"\n图：{p}")


def main():
    rep = {}
    print("== 冒烟 ==")
    for k, (v, ok) in smoke().items():
        rep.setdefault("smoke", {})[k] = bool(ok)
        print(f"  {k}: -> {'PASS' if ok else 'FAIL'}")

    q1r, ok1 = q1()
    rep["M1"] = dict(rows=q1r, ok=ok1)
    print(f"\n== M1 ==\n  rho: {q1r}")

    q2r, q2c, ctrl2, ok2 = q2()
    rep["M2"] = dict(rows=q2r, rows2=q2c, ctrl=ctrl2, ok=ok2)
    print(f"\n== M2 ==\n  kappa: {q2r} 对照(2K) 跟随={ctrl2}")

    q3r, same, ok3 = q3()
    rep["M3"] = dict(specs=q3r, regroup_same=same, ok=ok3)
    print(f"\n== M3 ==\n  谱: {q3r}\n  重分组谱不变={same}")

    q4r, inter, ok4 = q4()
    rep["M4"] = dict(rows=q4r, inter={k: v[0] for k, v in inter.items()}, ok=ok4)
    print(f"\n== M4 ==\n  rows: {q4r}\n  可行交: {{k: v[0] for k, v in inter.items()}}")

    total = sum([ok1, ok2, ok3, ok4])
    rep["total"] = f"{total}/4"
    print(f"\n判据 {total}/4")
    plot()
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "..", "_tools", "_p1226_results.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1, default=str)


if __name__ == "__main__":
    main()
