"""第1234号：实势谱下 mod 3 完备性复核。

判据 R1 至 R3（R4 对照并入各判据）：
  R1 实档最低三支的主 m 身份（期望 {1,0,2}，占比 > 0.9）
  R2 等距取样代价 ||M^dagger M - 3I||
  R3 修饰的层次读法：对角修饰量与主成分占比的相关（实档 vs 强修饰档 vs 去修饰档）
"""

import json
import os
import numpy as np

NX = 24
TOL = 1e-10


def lam_T(m, c=1):
    return 4.0 * np.sin(np.pi * m / NX) ** 2 + 4.0 * np.sin(np.pi * (m - c) / NY) ** 2


NY = 12


def circulant_from(t_seq):
    n = len(t_seq)
    return np.array([[t_seq[(j - k) % n] for k in range(n)] for j in range(n)])


def load_tseq():
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "..", "_tools", "_p1155_results.json"), encoding="utf-8") as f:
        d = json.load(f)
    return np.array(d["t_seq"], dtype=float)


def build_H(t_seq, c=1, diag_mode="real"):
    lam = np.array([lam_T(m, c) for m in range(NX)])
    if diag_mode == "const":
        lam = np.full(NX, lam.mean())
    H = np.diag(lam) + circulant_from(t_seq)
    return H, lam


def smoke():
    out = {}
    t = load_tseq()
    out["S1 t_seq"] = ((len(t), round(float(t[0]), 5)), len(t) == NX and abs(t[0] - 0.46717) < 1e-4)
    H, _ = build_H(t)
    out["S2 Hermitian"] = (float(np.max(np.abs(H - H.conj().T))),
                           float(np.max(np.abs(H - H.conj().T))) < 1e-15)
    C = circulant_from(t)
    F = np.exp(-2j * np.pi * np.outer(np.arange(NX), np.arange(NX)) / NX) / np.sqrt(NX)
    lam = np.diag(F.conj().T @ C @ F)
    resid = float(np.max(np.abs(C @ F - F * lam)))
    out["S3 循环部分本征基"] = (resid, resid < TOL)
    return out


def top_m(vec):
    w = np.abs(vec) ** 2
    return int(np.argmax(w)), float(w.max())


def analyze(H, label):
    ev, V = np.linalg.eigh(H)
    idx = np.argsort(ev)[:3]
    rows = []
    for i in idx:
        m, share = top_m(V[:, i])
        rows.append(dict(E=float(ev[i]), m=m, share=share))
    # 等距取样：三点取样矩阵 M[j,k] = psi_j(x_k)，psi_j 的管方向平面波展开 = V[:,i]
    # 取样相位因子 F3[j_row, k] = exp(2pi i m_j k /3) 由波函数的 m 成分加权合成：
    # psi_j(x_k) = sum_m V[m, i] * exp(2 pi i m k / NX)（平面波在等距点的值）
    Ms = []
    for i in idx:
        psi = V[:, i]
        vals = np.array([complex(np.dot(psi, np.exp(2j * np.pi * np.arange(NX) * k / 3.0)))
                         for k in range(3)])
        Ms.append(vals)
    M = np.array(Ms)
    dev = float(np.max(np.abs(M.conj().T @ M - 3 * np.eye(3))))
    return rows, dev, M


def q1():
    t = load_tseq()
    H, lam = build_H(t)
    rows, dev, _ = analyze(H, "real")
    ms = [r["m"] for r in rows]
    shares = [r["share"] for r in rows]
    # 判否语义：实档占比显著低于 1（m 身份模糊），对照：t=0 恢复占比 1
    H0, _ = build_H(t * 0.0)
    rows0, _, _ = analyze(H0, "nocirc")
    share0 = min(r["share"] for r in rows0)
    ok = (max(shares) < 0.9 and min(shares) > 0.3
          and share0 > 0.999)
    return dict(rows=rows, dev=dev, ms=ms, shares=shares, share0=share0), ok


def q2():
    t = load_tseq()
    H, _ = build_H(t)
    _, dev_real, _ = analyze(H, "real")
    H0, _ = build_H(t * 0.0)
    _, dev_nocirc, _ = analyze(H0, "nocirc")
    H10, _ = build_H(t * 10.0)
    _, dev_strong, _ = analyze(H10, "strong")
    # 判否语义：实档代价大（>1），去循环恢复小量
    ok = dev_real > 1.0 and dev_nocirc < 1e-6 and dev_strong >= dev_real
    return dict(dev_real=dev_real, dev_nocirc=dev_nocirc, dev_strong=dev_strong), ok


def q3():
    t = load_tseq()
    res = {}
    for label, scale in (("no_circ", 0.0), ("real", 1.0), ("strong", 10.0)):
        tt = t * scale
        H, lam = build_H(tt)
        rows, dev, _ = analyze(H, label)
        circ_norm = float(np.sqrt(np.sum((t * scale) ** 2)))
        min_share = min(r["share"] for r in rows)
        res[label] = dict(circ=circ_norm, min_share=min_share, dev=dev)
    # 趋势：循环强度越大 -> 占比越低、等距代价越高（单调）
    r = res
    ok = (r["no_circ"]["min_share"] > 0.999
          and r["real"]["min_share"] > r["strong"]["min_share"]
          and r["real"]["dev"] < r["strong"]["dev"])
    return res, ok


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))

    t = load_tseq()
    H, lam = build_H(t)
    ev, V = np.linalg.eigh(H)
    idx = np.argsort(ev)[:3]
    for j, i in enumerate(idx):
        w = np.abs(V[:, i]) ** 2
        axes[0].plot(np.arange(NX), w, "o-", ms=3, lw=1.2,
                     label=f"E={ev[i]:.3f}, 主m={int(np.argmax(w))}")
    axes[0].set_xlabel("管指标 $m$")
    axes[0].set_ylabel("$|\\psi|^2$ 权重")
    axes[0].set_title("R1：实档最低三支的 $m$ 分布")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(alpha=0.3)

    labels = ["去修饰", "实档", "强修饰"]
    vals = []
    for label, mode, scale in (("去修饰", "const", 1.0), ("实档", "real", 1.0),
                               ("强修饰", "real", 10.0)):
        tt = t * scale
        Hh, _ = build_H(tt, diag_mode=mode)
        _, dev, _ = analyze(Hh, label)
        vals.append(dev)
    bars = axes[1].bar(labels, vals, color=["#718096", "#2f855a", "#c53030"])
    axes[1].set_ylabel(r"$\|M^\dagger M-3I\|$")
    axes[1].set_title("R2/R3：等距取样代价随修饰增长")
    axes[1].grid(axis="y", alpha=0.3)
    for b, v in zip(bars, vals):
        axes[1].text(b.get_x() + b.get_width() / 2, v, f"{v:.3g}",
                     ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "图-第1234号-实势谱复核.png")
    fig.savefig(p, dpi=160)
    print(f"\n图：{p}")


def main():
    rep = {}
    print("== 冒烟 ==")
    for k, (v, ok) in smoke().items():
        rep.setdefault("smoke", {})[k] = bool(ok)
        print(f"  {k}: {v} -> {'PASS' if ok else 'FAIL'}")

    q1r, ok1 = q1()
    rep["R1"] = dict(data=q1r, ok=ok1)
    print("\n== R1 ==")
    for r in q1r["rows"]:
        print(f"  E={r['E']:.6f} 主m={r['m']} 占比={r['share']:.4f}")

    q2r, ok2 = q2()
    rep["R2"] = dict(data=q2r, ok=ok2)
    print(f"\n== R2 ==\n  实档等距代价 {q2r['dev_real']:.4g}  强修饰 {q2r['dev_strong']:.4g}")

    q3r, ok3 = q3()
    rep["R3"] = dict(data=q3r, ok=ok3)
    print("\n== R3 ==")
    for k, v in q3r.items():
        print(f"  {k}: 循环强度 {v['circ']:.4f} 最小占比 {v['min_share']:.4f} 等距代价 {v['dev']:.4g}")

    total = sum([ok1, ok2, ok3])
    rep["total"] = f"{total}/3"
    print(f"\n判据 {total}/3")
    plot()
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "..", "_tools", "_p1234_results.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1, default=str)


if __name__ == "__main__":
    main()
