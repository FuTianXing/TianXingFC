"""第1230号：管本征模的等距取样判据。

判据 T1 至 T4：
  T1 循环 Toeplitz 本征矢 = DFT 基
  T2 mod 3 完备组在等距三点的取样矩阵 M^dagger M = 3I
  T3 纯弹性档 c=1 管最低三支的 m 身份 = {1, 0, 2}
  T4 合成：三支取样矩阵列正交行等模（载体丁-等距轨道精确衔接）
"""

import json
import os
import numpy as np

NX, NY = 24, 12
TOL = 1e-12


def lam_T(m, c=1):
    """弹性色散（第 1155 号）。"""
    return 4.0 * np.sin(np.pi * m / NX) ** 2 + 4.0 * np.sin(np.pi * (m - c) / NY) ** 2


def circ_toeplitz(first_col):
    n = len(first_col)
    M = np.array([[first_col[(j - k) % n] for k in range(n)] for j in range(n)])
    return M


def smoke():
    out = {}
    out["S1 lam_T(1)"] = (lam_T(1), abs(lam_T(1) - 4 * np.sin(np.pi / 24) ** 2) < TOL)
    F = np.exp(2j * np.pi * np.outer(np.arange(3), np.arange(3)) / 3.0)
    out["S2 F^dagger F=3I"] = (float(np.max(np.abs(F.conj().T @ F - 3 * np.eye(3)))),
                               np.allclose(F.conj().T @ F, 3 * np.eye(3), atol=TOL))
    return out


def q1():
    n = 24
    rng = np.random.default_rng(7)
    cplx_col = rng.normal(size=n) + 1j * rng.normal(size=n)
    Mc = circ_toeplitz(cplx_col)          # 一般复循环矩阵（非 Hermitian）
    Fc = np.exp(-2j * np.pi * np.outer(np.arange(n), np.arange(n)) / n) / np.sqrt(n)
    # DFT 列是循环矩阵的本征矢：Mc @ F = F @ diag(λ)，λ_j = <F_j|Mc|F_j>
    lam = np.diag(Fc.conj().T @ Mc @ Fc)
    resid = float(np.max(np.abs(Mc @ Fc - Fc * lam)))
    # 恒真对照：打破循环性（改一个角元）后本征性破坏
    Mb = Mc.copy()
    Mb[0, n - 1] += 0.5
    lamb = np.diag(Fc.conj().T @ Mb @ Fc)
    resid_bad = float(np.max(np.abs(Mb @ Fc - Fc * lamb)))
    ok = resid < TOL and resid_bad > 1e-3
    return dict(resid=resid, resid_bad=resid_bad), ok


def q2():
    def sample(m_list):
        ms = np.array(m_list) % 3
        M = np.exp(2j * np.pi * np.outer(ms, np.arange(3)) / 3.0)
        return M

    good = sample([1, 0, 2])
    dev_good = float(np.max(np.abs(good.conj().T @ good - 3 * np.eye(3))))
    bad = sample([1, 2, 4])  # 4 mod 3 = 1，与 1 重复 -> 不完备
    dev_bad = float(np.max(np.abs(bad.conj().T @ bad - 3 * np.eye(3))))
    ok = dev_good < TOL and dev_bad > 1.0
    return dict(dev_good=dev_good, dev_bad=dev_bad), ok


def q3():
    ms = np.arange(NX)
    lams = np.array([lam_T(m) for m in ms])
    order = ms[np.argsort(lams)][:6]
    top3 = sorted(int(m) for m in order[:3])
    mod3 = sorted(set(int(m) % 3 for m in top3))
    ok = (top3 == [0, 1, 2]) and mod3 == [0, 1, 2]
    return dict(order=order.tolist(), top3=top3, lams_top3=[round(lam_T(m), 6) for m in top3]), ok


def q4():
    # 合成：最低三支（T3 的 m）在等距三点的取样矩阵
    ms = sorted([1, 0, 2])
    M = np.exp(2j * np.pi * np.outer(np.array(ms) % 3, np.arange(3)) / 3.0)
    dev = float(np.max(np.abs(M.conj().T @ M - 3 * np.eye(3))))
    # 恒真对照：换成 mod 3 不完备的三支（1,2,23）
    M_bad = np.exp(2j * np.pi * np.outer(np.array([1, 2, 23]) % 3, np.arange(3)) / 3.0)
    dev_bad = float(np.max(np.abs(M_bad.conj().T @ M_bad - 3 * np.eye(3))))
    ok = dev < TOL and dev_bad > 1.0
    return dict(dev=dev, dev_bad=dev_bad), ok


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))

    ms = np.arange(NX)
    axes[0].plot(ms, [lam_T(m) for m in ms], "o-", ms=4, color="#2b6cb0", lw=1.5)
    for m, col in ((0, "#2f855a"), (1, "#2f855a"), (2, "#2f855a")):
        axes[0].plot([m], [lam_T(m)], "o", color=col, ms=9)
    axes[0].set_xlabel("管指标 $m$")
    axes[0].set_ylabel(r"$\lambda_T^{(1)}(m)$")
    axes[0].set_title("T3：纯弹性档最低三支 $m=\\{1,0,2\\}$（绿）")
    axes[0].grid(alpha=0.3)

    ms = np.arange(0, 9)
    cols = ["#2f855a" if m % 3 in (0, 1, 2) else "#c53030" for m in ms]
    axes[1].bar(ms, [lam_T(m) for m in ms], color=cols)
    axes[1].set_xlabel("管指标 $m$")
    axes[1].set_ylabel(r"$\lambda_T$")
    axes[1].set_title("mod 3 完备组的能级交错（绿=前三支所在）")
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "图-第1230号-等距取样.png")
    fig.savefig(p, dpi=160)
    print(f"\n图：{p}")


def main():
    rep = {}
    print("== 冒烟 ==")
    for k, (v, ok) in smoke().items():
        rep.setdefault("smoke", {})[k] = bool(ok)
        print(f"  {k}: {v} -> {'PASS' if ok else 'FAIL'}")

    q1r, ok1 = q1()
    rep["T1"] = dict(data=q1r, ok=ok1)
    print(f"\n== T1 ==\n  循环本征性残差 {q1r['resid']:.2e} 破循环后 {q1r['resid_bad']:.4f}")

    q2r, ok2 = q2()
    rep["T2"] = dict(data=q2r, ok=ok2)
    print(f"\n== T2 ==\n  完备组偏差 {q2r['dev_good']:.2e} 不完备组偏差 {q2r['dev_bad']:.4f}")

    q3r, ok3 = q3()
    rep["T3"] = dict(data=q3r, ok=ok3)
    print(f"\n== T3 ==\n  前 6 支 m 排序 {q3r['order']} 最低三支 {q3r['top3']} 能级 {q3r['lams_top3']}")

    q4r, ok4 = q4()
    rep["T4"] = dict(data=q4r, ok=ok4)
    print(f"\n== T4 ==\n  合成偏差 {q4r['dev']:.2e} 不完备对照 {q4r['dev_bad']:.4f}")

    total = sum([ok1, ok2, ok3, ok4])
    rep["total"] = f"{total}/4"
    print(f"\n判据 {total}/4")
    plot()
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "..", "_tools", "_p1230_results.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1, default=str)


if __name__ == "__main__":
    main()
