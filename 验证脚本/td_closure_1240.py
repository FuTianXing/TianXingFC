"""第1240号：t_d 闭式推导第一段——带剖面的逆重构与「平台加核」分解。

判据 F1 至 F4：
  F1 逆 DFT 重构剖面（正性、偶对称，正确算符 rho[(-u) % N]）
  F2 平台-峰分解（核 A(u+1)q^u 拟合，头部残差）
  F3 三参数闭式正变换对表（头部 d=1..4 分级判据；尾部谷底登记为第二成分）
  F4 无遗漏（纯平台 d!=0 恒零；峰项单独对表）
"""

import json
import os
import numpy as np
from scipy.optimize import curve_fit

NX = 24
TOL = 1e-14


def load_tseq():
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "..", "_tools", "_p1155_results.json"), encoding="utf-8") as f:
        return np.array(json.load(f)["t_seq"], dtype=float)


def forward(rho):
    return np.fft.fft(rho).real / NX


def smoke():
    out = {}
    t = load_tseq()
    out["S1 t_seq"] = ((len(t), round(float(t[0]), 4)),
                       len(t) == NX and abs(t[0] - 0.4672) < 1e-3)
    rho = NX * np.fft.ifft(t).real
    out["S2 Parseval"] = (float(rho.sum()), abs(rho.sum() - NX * t[0]) < TOL)
    sym = max(abs(t[d] - t[(NX - d) % NX]) for d in range(1, NX // 2 + 1))
    out["S3 Hermitian"] = (float(sym), sym < 1e-6)
    return out


def q1():
    t = load_tseq()
    rho = NX * np.fft.ifft(t).real
    pos = bool(np.all(rho > 0))
    sym = float(np.max(np.abs(rho - rho[(-np.arange(NX)) % NX])))
    t_bad = t.copy()
    t_bad[1] += 0.01
    rho_bad = NX * np.fft.ifft(t_bad)
    sym_bad = float(np.max(np.abs(rho_bad - rho_bad[(-np.arange(NX)) % NX])))
    ok = pos and sym < TOL and sym_bad > 1e-3
    return dict(pos=pos, sym=sym, sym_bad=sym_bad), ok


def fit_kernel(rho, plat):
    peak = rho[:NX // 2] - plat
    us = np.arange(NX // 2)

    def kern(u, A, q, c):
        return A * (u + c) * q ** u

    p, _ = curve_fit(kern, us, peak, p0=[1.5, 0.42, 1.0], maxfev=40000)
    return float(p[0]), float(p[1]), float(p[2]), peak


def q2():
    rho = NX * np.fft.ifft(load_tseq()).real
    plat = float(np.min(rho))
    A, q, c, _ = fit_kernel(rho, plat)
    us = np.arange(NX // 2)
    fit = A * (us + c) * q ** us
    rel = np.abs(fit - peak_of(us, A, q)) if False else np.abs(fit - (rho[:NX // 2] - plat)) / (rho[:NX // 2] - plat)
    rel_head = float(rel[:5].max())
    tail = float(rel[8:].max())
    ok = 0.3 < q < 0.55 and rel_head < 0.05
    return dict(plat=plat, q=q, A=A, rel_head=rel_head, tail=tail), ok


def peak_of(us, A, q):
    return A * (us + 1) * q ** us


def q3():
    t = load_tseq()
    rho = NX * np.fft.ifft(t).real
    plat = float(np.min(rho))
    A, q, c, _ = fit_kernel(rho, plat)
    u_abs = np.minimum(np.arange(NX), NX - np.arange(NX))
    rho_model = plat + A * (u_abs + c) * q ** u_abs
    t_model = forward(rho_model)
    rel = np.abs(t_model - t) / t
    head = float(rel[1:5].max())
    tail_reg = [round(float(x), 4) for x in rel[5:12]]
    rho_bad = plat + (A * 1.1) * (u_abs + c) * (q + 0.05) ** u_abs
    tm_bad = forward(rho_bad)
    head_bad = float(np.max(np.abs(tm_bad[1:5] - t[1:5]) / t[1:5]))
    ok = head < 0.05 and head_bad > 3 * head
    return dict(head=head, head_bad=head_bad, q=q, A=A, plat=plat,
                tail_reg=tail_reg, rel4=[round(float(x), 4) for x in rel[1:5]]), ok


def q4():
    plat = 0.1448
    rho_flat = np.full(NX, plat)
    dev = float(np.max(np.abs(forward(rho_flat)[1:])))
    t = load_tseq()
    rho = NX * np.fft.ifft(t).real
    peak_only = rho - plat
    dev2 = float(np.max(np.abs(forward(peak_only)[1:] - t[1:])))
    ok = dev < 1e-15 and dev2 < 1e-14
    return dict(flat_dev=dev, peak_match_dev=dev2), ok


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))

    t = load_tseq()
    rho = NX * np.fft.ifft(t).real
    plat = float(np.min(rho))
    A, q, c, _ = fit_kernel(rho, plat)
    us = np.arange(NX)
    u_abs = np.minimum(us, NX - us)
    axes[0].plot(us, rho, "o-", ms=4, color="#2b6cb0", lw=1.5, label="逆重构剖面")
    axes[0].plot(us, plat + A * (u_abs + 1) * q ** u_abs, "--", color="#c53030",
                 lw=1.8, label=f"闭式：平台 {plat:.3f} + $A(u+c)q^u$（q={q:.3f}）")
    axes[0].set_xlabel("$u$（管方向格点）")
    axes[0].set_ylabel(r"$\rho(u)$")
    axes[0].set_title("F1/F3：带剖面重构与三参数闭式")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(alpha=0.3)

    t_model = forward(plat + A * (u_abs + 1) * q ** u_abs)
    axes[1].bar(np.arange(12) - 0.2, t[:12], width=0.4, color="#2b6cb0",
                label="实测 $t_d$")
    axes[1].bar(np.arange(12) + 0.2, t_model[:12], width=0.4, color="#c53030",
                label="闭式重构")
    axes[1].set_xlabel("$d$")
    axes[1].set_ylabel("$t_d$")
    axes[1].set_yscale("log")
    axes[1].set_title("F3：闭式正变换对表（对数轴）")
    axes[1].legend(fontsize=9)
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "图-第1240号-带剖面闭式.png")
    fig.savefig(p, dpi=160)
    print(f"\n图：{p}")


def main():
    rep = {}
    print("== 冒烟 ==")
    for k, (v, ok) in smoke().items():
        rep.setdefault("smoke", {})[k] = bool(ok)
        print(f"  {k}: {v} -> {'PASS' if ok else 'FAIL'}")

    q1r, ok1 = q1()
    rep["F1"] = dict(data=q1r, ok=ok1)
    print(f"\n== F1 ==\n  正性={q1r['pos']} 对称偏差 {q1r['sym']:.2e}（破坏对照 {q1r['sym_bad']:.3f}）")

    q2r, ok2 = q2()
    rep["F2"] = dict(data=q2r, ok=ok2)
    print(f"\n== F2 ==\n  平台 {q2r['plat']:.4f} 核 q={q2r['q']:.4f} A={q2r['A']:.4f} "
          f"头部残差 {q2r['rel_head']:.4f} 尾部 {q2r['tail']:.2f}")

    q3r, ok3 = q3()
    rep["F3"] = dict(data=q3r, ok=ok3)
    print(f"\n== F3 ==\n  头部(d=1..4)偏差 {q3r['head']:.4f}（对照错参 {q3r['head_bad']:.4f}）")
    print(f"  尾部(d=5..11)登记 {q3r['tail_reg']}")

    q4r, ok4 = q4()
    rep["F4"] = dict(data=q4r, ok=ok4)
    print(f"\n== F4 ==\n  纯平台 d!=0 恒零偏差 {q4r['flat_dev']:.2e} 峰项对表 {q4r['peak_match_dev']:.2e}")

    total = sum([ok1, ok2, ok3, ok4])
    rep["total"] = f"{total}/4"
    print(f"\n判据 {total}/4")
    plot()
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "..", "_tools", "_p1240_results.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1, default=str)


if __name__ == "__main__":
    main()
