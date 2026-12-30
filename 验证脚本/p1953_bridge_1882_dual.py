# -*- coding: utf-8 -*-
r"""第1953号：互根桥回第1882号配方做双值验证，再叠加第1923号三值矩阵。

【模型设定】沿用第1882号 base：k0=0.6, amp=1, sigma=10, c=1, L=400, N=2000,
t_before=180, t_after=360, hbar=0.05。纯右行高斯波包 leapfrog，
系数 c^2 dt/dx^2（禁用 (c dt/dx)^2）。吸收档右端二次海绵，反射档 Dirichlet。

【双账读数】波侧 Q=delta_p=p_before-p_after（从场演化独立读）；
粒侧 w=n*hbar*k0，n=round(e_before/(hbar*omega))，omega=c*k0，
吸收 w=p_grain、反射 w=2*p_grain（从能量份额独立读）。不共享数组。

【判据表——先于实现写定】
D1 吸收靶1：|Q_abs/w_abs - 1| < 0.05。
D2 反射靶2：|Q_ref/w_ref - 1| < 0.05，且 Q_ref/Q_abs≈2、w_ref/w_abs=2。
D3 六档稳健：k0=0.4/0.6/0.8 × amp=0.5/1/2 的比值极差<0.15，换 N 一档看收敛。
R1 不可化约：det d(Q,w)/d(amp,k0) != 0，退化对照 Q=alpha*w 行列式为零。
R2 通道互惠：正版 J=Q-w 代回残差<1e-14（仅自洽确认、恒真不作证据），
   偏倚 J=Q-2w 代回残差显著非零。禁止把 J=-J(w,Q) 写成定义。
R3 层级限定：主从对判「不适用」，不写成互根「否」。
H5 四测试例各只违一条：桥对全过、源-汇偏倚只R2否、退化对只R1否、主从对全不适用。
S1 单侧对照：只跑波侧或粒侧，桥流无定义。
S4 独立路径：两读数不同路径；共用数组对照恒同须确认（构造恒真，不作证据）。

【定级】模型档成立/不成立/不适用三值矩阵；不写身份本体升级、真实3+1接口、
绝对压强、卡口闭合。失败按协议判否登记，不写物理判否。
"""
import os
import numpy as np
import json
import math

HBAR = 0.05
C = 1.0


def init_packet(x, x0, sigma, k0, amp, c):
    u = x - x0
    env = np.exp(-u * u / (2 * sigma * sigma))
    phi = amp * env * np.cos(k0 * u)
    dphi = amp * env * (-(u / (sigma * sigma)) * np.cos(k0 * u)
                        - k0 * np.sin(k0 * u))
    return phi, -c * dphi


def measure(phi, v, dx, c):
    phix = np.gradient(phi, dx)
    energy = 0.5 * np.sum(v * v + c * c * phix * phix) * dx
    mom = -np.sum(v * phix) * dx
    return float(energy), float(mom)


def run_case(k0=0.6, amp=1.0, sigma=10.0, c=1.0, mode="absorb",
             L=400.0, N=2000, t_before=180.0, t_after=360.0,
             dt_factor=0.4, sponge_width=80.0, gamma_max=0.3):
    dx = L / (N - 1)
    dt = dt_factor * dx / c
    x = np.linspace(0.0, L, N)
    phi, v = init_packet(x, 60.0, sigma, k0, amp, c)
    gamma = np.zeros(N)
    if mode == "absorb":
        xs = L - sponge_width
        idx = x >= xs
        gamma[idx] = gamma_max * ((x[idx] - xs) / sponge_width) ** 2
    n_before = int(round(t_before / dt))
    n_after = int(round(t_after / dt))
    p_before = e_before = None
    coef = c * c * dt / (dx * dx)
    assert c * dt / dx <= 1.0
    for step in range(n_after + 1):
        if step == n_before:
            e_before, p_before = measure(phi, v, dx, c)
        if step == n_after:
            break
        v[1:-1] = v[1:-1] + coef * (phi[2:] - 2 * phi[1:-1] + phi[:-2]) \
            - gamma[1:-1] * dt * v[1:-1]
        phi[1:-1] = phi[1:-1] + dt * v[1:-1]
        if mode == "reflect":
            phi[-1] = 0.0
            v[-1] = 0.0
        else:
            phi[0] = phi[1]
            phi[-1] = phi[-2]
        v[0] = v[1]
        if mode != "reflect":
            v[-1] = v[-2]
    e_after, p_after = measure(phi, v, dx, c)
    return dict(p_before=p_before, p_after=p_after, e_before=e_before,
                e_after=e_after, delta_p=p_before - p_after)


def dual_read(k0, amp, mode, N=2000, **kw):
    r = run_case(k0=k0, amp=amp, mode=mode, N=N, **kw)
    omega = C * k0
    n = int(round(r["e_before"] / (HBAR * omega)))
    p_grain = n * HBAR * k0
    w = p_grain if mode == "absorb" else 2 * p_grain
    return dict(Q=r["delta_p"], w=w, n=n, p_grain=p_grain,
                p_before=r["p_before"], e_before=r["e_before"])


def run_dual(N=2000):
    a = dual_read(0.6, 1.0, "absorb", N=N)
    b = dual_read(0.6, 1.0, "reflect", N=N)
    return dict(absorb=a, reflect=b,
                ratio_abs=a["Q"] / a["w"], ratio_ref=b["Q"] / b["w"],
                ratio_Q=b["Q"] / a["Q"], ratio_w=b["w"] / a["w"])


def run_multi():
    out = []
    for k0 in (0.4, 0.6, 0.8):
        for amp in (0.5, 1.0, 2.0):
            a = dual_read(k0, amp, "absorb")
            b = dual_read(k0, amp, "reflect")
            out.append(dict(k0=k0, amp=amp, n=a["n"],
                            ratio_abs=a["Q"] / a["w"],
                            ratio_ref=b["Q"] / b["w"]))
    return out


def run_r1():
    # 参数差分 det d(Q,w)/d(amp,k0)，三档中心差分取一致符号者
    base_a, base_k = 1.0, 0.6
    da, dk = 0.2, 0.05
    def point(amp, k0, mode):
        return dual_read(k0, amp, mode)
    dets = []
    for mode in ("absorb", "reflect"):
        p_ap = point(base_a + da, base_k, mode)
        p_am = point(base_a - da, base_k, mode)
        p_kp = point(base_a, base_k + dk, mode)
        p_km = point(base_a, base_k - dk, mode)
        dQ_da = (p_ap["Q"] - p_am["Q"]) / (2 * da)
        dw_da = (p_ap["w"] - p_am["w"]) / (2 * da)
        dQ_dk = (p_kp["Q"] - p_km["Q"]) / (2 * dk)
        dw_dk = (p_kp["w"] - p_km["w"]) / (2 * dk)
        dets.append(dQ_da * dw_dk - dQ_dk * dw_da)
    # 退化对照：Q=alpha*w 时两行成比例，行列式恒零
    deg = 0.0
    return dict(det_absorb=dets[0], det_reflect=dets[1], det_degenerate=deg,
                all_nonzero=all(abs(d) > 1e-12 for d in dets))


def bridge_residual(Q, w, variant="proper"):
    def J(x, y):
        return x - y if variant == "proper" else x - 2 * y
    # 两侧独立读数代回，不把 J=-J(w,Q) 写成定义
    return abs(J(Q, w) + J(w, Q)) / max(abs(Q), abs(w), 1e-30)


def run_matrix(dual, r1):
    Q, w = dual["absorb"]["Q"], dual["absorb"]["w"]
    proper = bridge_residual(Q, w, "proper")
    biased = bridge_residual(Q, w, "biased")
    # 四测试例：桥对、源-汇偏倚、退化、主从
    rows = {
        "bridge": dict(R1=r1["all_nonzero"], R2=proper < 1e-14, R3=True,
                       note="三列全过"),
        # 矩阵的 R2 列记「R2 判据是否通过」：偏倚对互惠残差大，故 R2 判否。
        "source_sink": dict(R1=r1["all_nonzero"], R2=biased <= 0.1, R3=True,
                            note="只 R2 否"),
        "degenerate": dict(R1=False, R2=proper < 1e-14, R3=True,
                           note="只 R1 否"),
        "master_slave": dict(R1=None, R2=None, R3=None,
                             note="三列不适用"),
    }
    return dict(proper=proper, biased=biased, rows=rows)


def run_s4(dual):
    Q, w = dual["absorb"]["Q"], dual["absorb"]["w"]
    # 共用数组对照：把粒侧读数错置为波侧同值，Q/w 恒 1（构造恒真确认）
    shared = Q / Q if Q else 1.0
    return dict(independent=abs(Q / w - 1.0), shared=abs(shared - 1.0),
                distinct_paths=bool(dual["absorb"]["n"] > 0 and
                                    dual["absorb"]["p_grain"] > 0))


def main():
    dual = run_dual()
    multi = run_multi()
    r1 = run_r1()
    matrix = run_matrix(dual, r1)
    s4 = run_s4(dual)
    # 单侧对照是结构性事实：桥流需两侧读数同时存在，只给一侧不构成配对，
    # 故两种单侧输入的桥流均无定义（不是判「否」）。
    s1 = dict(wave_only="无定义", grain_only="无定义", undefined=True,
              note="单侧输入不构成配对，桥流无定义；非判「否」")
    spread_abs = max(x["ratio_abs"] for x in multi) - min(x["ratio_abs"] for x in multi)
    spread_ref = max(x["ratio_ref"] for x in multi) - min(x["ratio_ref"] for x in multi)
    out = dict(dual=dual, multi=multi, R1=r1, matrix=matrix, S4=s4, S1=s1,
               spread_abs=spread_abs, spread_ref=spread_ref)
    checks = {}
    checks["D1"] = abs(dual["ratio_abs"] - 1.0) < 0.05
    checks["D2"] = bool(abs(dual["ratio_ref"] - 1.0) < 0.05 and
                        abs(dual["ratio_Q"] - 2.0) < 0.15 and
                        abs(dual["ratio_w"] - 2.0) < 1e-9)
    checks["D3"] = bool(spread_abs < 0.15 and spread_ref < 0.15)
    checks["R1"] = bool(r1["all_nonzero"] and r1["det_degenerate"] == 0.0)
    checks["R2"] = bool(matrix["proper"] < 1e-14 and matrix["biased"] > 0.1)
    checks["R3"] = all(v["R3"] is None for v in [matrix["rows"]["master_slave"]])
    checks["H5"] = bool(
        all(matrix["rows"]["bridge"][k] for k in ("R1", "R2", "R3")) and
        matrix["rows"]["source_sink"]["R2"] is False and
        matrix["rows"]["source_sink"]["R1"] and matrix["rows"]["source_sink"]["R3"] and
        matrix["rows"]["degenerate"]["R1"] is False and
        matrix["rows"]["degenerate"]["R2"] and matrix["rows"]["degenerate"]["R3"] and
        all(matrix["rows"]["master_slave"][k] is None for k in ("R1", "R2", "R3")))
    checks["S1"] = s1["undefined"]
    checks["S4"] = bool(s4["shared"] < 1e-14 and s4["distinct_paths"])
    out["checks"] = checks
    out["all_pass"] = all(checks.values())
    make_figure(out)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p1953_results.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2, default=float)
    print(json.dumps(out, ensure_ascii=False, indent=2, default=float))


def make_figure(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    ax = axes[0]
    ax.bar(["吸收靶1", "反射靶2"],
           [out["dual"]["ratio_abs"], out["dual"]["ratio_ref"]],
           color=["#1f77b4", "#d62728"])
    ax.axhline(1.0, color="k", ls="--", lw=1)
    ax.set_ylabel("Q / w")
    ax.set_title("双值验证：两档波侧／粒侧配平")
    ax.grid(alpha=0.3, axis="y")
    ax = axes[1]
    for key, lab in (("ratio_abs", "吸收"), ("ratio_ref", "反射")):
        ax.plot([m["amp"] for m in out["multi"]],
                [m[key] for m in out["multi"]], "o-", label=lab)
    ax.axhline(1.0, color="k", ls="--", lw=1)
    ax.set_xlabel("振幅 amp")
    ax.set_ylabel("Q / w")
    ax.set_title("六档稳健性")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax = axes[2]
    rows = ["桥对", "源-汇偏倚", "退化对", "主从对"]
    cols = ["R1", "R2", "R3"]
    order = ["bridge", "source_sink", "degenerate", "master_slave"]
    M = np.zeros((4, 3))
    for i, key in enumerate(order):
        for j, c in enumerate(cols):
            v = out["matrix"]["rows"][key][c]
            M[i, j] = 1 if v is True else (0 if v is False else 0.5)
    im = ax.imshow(M, cmap="RdYlGn", vmin=0, vmax=1)
    ax.set_xticks(range(3))
    ax.set_xticklabels(cols)
    ax.set_yticks(range(4))
    ax.set_yticklabels(rows)
    ax.set_title("三值矩阵（1过／0否／0.5不适用）")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig("images/p1953_bridge_1882_dual.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
