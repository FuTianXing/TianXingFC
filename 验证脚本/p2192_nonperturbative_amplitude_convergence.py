# -*- coding: utf-8 -*-
"""
p2192_nonperturbative_amplitude_convergence.py -- 三维非线性区非微扰大振幅 A>=1 的格距收敛阶（判据第 2192 号）

背景：第 2186 号在 A=0.4 微扰档、N=16/24/32 确认 G=dw/(A^2*S4/|k|) 连续极限为 -3/64
且按 x=S4/|k|^2 ∝ l_P^2 二阶收敛。本轮在 A=1.0/1.5/2.0（N=32 处 |dw|/w_L=0.18%~0.72%）
用 N=16/24/32/48/64 五档检验是否仍至少二阶、外推系数是否仍为 -3/64 并保持 A^2 标度。

约化：三维单模驻波 theta=A cos(k.x)（m=1，k0=2pi/N）对 [100]/[110]/[111] 按平移对称
严格约化为 1D 环，m_eff=1/2/3，w_L=sqrt(2 m_eff(1-cos k0))，S4/|k|=sqrt(m_eff) k0^3。
频率探针：Q(t) 的前 4 个过零点线性回归反解 w（大振幅长窗谐波拟合受慢调制漂移）。
判据表：
  S1(a) N=8 T=5 A=1.2 三方向 3D 与约化 Q(t) 最大差 <1e-12；线性频率公式差 <1e-12。
  S1(b) N=16 A=1.0 线性规则 T=32，|w_zc-w_L|/w_L <1e-6（Verlet 预算 1.6e-7）。
  S1(c) N=32 A=1.5 过零数 4 vs 6（T=3N），G 相对差 <1e-3（慢调制漂移 ~5e-4）。
  C1 N=32 轴向 A=1.0/1.5/2.0，dw<0 且 |dw| 单调增，A=2 的 |dw|/w_L >0.5%。
  C2 A=1.0/1.5/2.0，N=16..64，割线斜率 S_i=|G_i-G_{i+1}|/(x_i-x_{i+1})，
     S_i>0 且 S_{i+1}/S_i <1.05（p<1 上升；p=1 恒定；p>1 下降）。
  C3 最细三档（N=32/48/64）线性外推 g0(A)：|g0(A)/(-3/64)-1|<5e-4，
     A=1 到 2 的 g0 漂移 <5e-4。
  C4 A=1.5 三方向 [100]/[110]/[111]：各偏差 <5e-4，方向散布 <1e-4。
  C5(a) N=32 A=1.5 线性规则 |w_zc-w_L|/w_L <1e-6。
  C5(b) A=1.5 N=32 面对角：1D 预测 dw=-(3/64)A^2 k0^3 与实测偏差 >10%。
边界：判据稳健（至少二阶与三方向普适在协议 4/6 过零间保持）；射程外：A>=3 更高非微扰档、
缺陷自驱动与缺陷线动力学、辐射形态、量子层、非阿贝尔推广。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

IMG = "D:/software/TianXingFC/images/p2192_nonperturbative_amplitude_convergence.png"
G0 = -3.0 / 64.0
Ns = (16, 24, 32, 48, 64)
PASS, FAIL = [], []


def report(name, ok, detail):
    (PASS if ok else FAIL).append(name)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def accel3(theta, nonlinear=True):
    out = np.zeros_like(theta)
    for ax in range(3):
        fwd = np.roll(theta, -1, axis=ax) - theta
        bwd = theta - np.roll(theta, 1, axis=ax)
        if nonlinear:
            out += np.sin(fwd) - np.sin(bwd)
        else:
            out += fwd - bwd
    return out


def wave3(N, kv):
    x = np.arange(N)
    KX, KY, KZ = np.meshgrid(kv[0] * x, kv[1] * x, kv[2] * x, indexing="ij")
    return np.cos(KX + KY + KZ)


def evolve3d(N, kv, A, dt=0.005, T=5.0, nonlinear=True):
    W = wave3(N, kv)
    th = A * W
    v = np.zeros_like(th)
    nstep = int(round(T / dt))
    Q = np.empty(nstep + 1)
    Q[0] = 2.0 * float(np.sum(th * W)) / N ** 3
    for s in range(nstep):
        v += 0.5 * dt * accel3(th, nonlinear)
        th += dt * v
        v += 0.5 * dt * accel3(th, nonlinear)
        Q[s + 1] = 2.0 * float(np.sum(th * W)) / N ** 3
    return np.arange(nstep + 1) * dt, Q

def evolve1(N, meff, A, dt=0.005, T=60.0, nonlinear=True):
    ns = np.arange(N)
    W = np.cos(2 * np.pi * ns / N)
    th = A * W
    v = np.zeros_like(th)
    nstep = int(round(T / dt))
    Q = np.empty(nstep + 1)
    Q[0] = 2.0 * float(np.sum(th * W)) / N
    for s in range(nstep):
        if nonlinear:
            a1 = meff * (np.sin(np.roll(th, -1) - th) - np.sin(th - np.roll(th, 1)))
        else:
            a1 = meff * ((np.roll(th, -1) - th) - (th - np.roll(th, 1)))
        v += 0.5 * dt * a1
        th += dt * v
        if nonlinear:
            a1 = meff * (np.sin(np.roll(th, -1) - th) - np.sin(th - np.roll(th, 1)))
        else:
            a1 = meff * ((np.roll(th, -1) - th) - (th - np.roll(th, 1)))
        v += 0.5 * dt * a1
        Q[s + 1] = 2.0 * float(np.sum(th * W)) / N
    return np.arange(nstep + 1) * dt, Q


def wlin3d(kv):
    return float(np.sqrt(sum(2.0 * (1.0 - np.cos(k)) for k in kv)))


def wlin1d(N, meff):
    return float(np.sqrt(2.0 * meff * (1.0 - np.cos(2 * np.pi / N))))


def zc_freq(ts, Q, ncross=4):
    zc = []
    for i in range(len(Q) - 1):
        if Q[i] * Q[i + 1] < 0:
            zc.append(ts[i] - Q[i] * (ts[i + 1] - ts[i]) / (Q[i + 1] - Q[i]))
        if len(zc) >= ncross:
            break
    if len(zc) < ncross:
        raise RuntimeError(f"raw crossings {len(zc)} < {ncross}")
    k = np.arange(len(zc))
    slope, intercept = np.polyfit(k, np.array(zc), 1)
    resid = float(np.max(np.abs(np.array(zc) - (intercept + slope * k))))
    return float(np.pi / slope), resid

def run_s1():
    N = 8
    A = 1.2
    T = 5.0
    dirs = (
        ("[100]", (2 * np.pi / N, 0.0, 0.0), 1),
        ("[110]", (2 * np.pi / N, 2 * np.pi / N, 0.0), 2),
        ("[111]", (2 * np.pi / N, 2 * np.pi / N, 2 * np.pi / N), 3),
    )
    diffs = []
    wdiffs = []
    for lab, kv, meff in dirs:
        _, Q3 = evolve3d(N, kv, A, T=T, nonlinear=True)
        _, Q1 = evolve1(N, meff, A, T=T, nonlinear=True)
        diffs.append(float(np.max(np.abs(Q3 - Q1))))
        wdiffs.append(abs(wlin3d(kv) - wlin1d(N, meff)))
    ok = max(diffs) < 1e-12 and max(wdiffs) < 1e-12
    report("S1(a) 3D-约化等价冒烟", ok,
           f"max|Q3D-Q1D|={max(diffs):.2e}; w diff={max(wdiffs):.2e} (thr 1e-12)")

    N = 16
    A = 1.0
    wl = wlin1d(N, 1)
    ts, Q = evolve1(N, 1, A, T=2.0 * N, nonlinear=False)
    wf, resid = zc_freq(ts, Q, 4)
    rel = abs(wf - wl) / wl
    report("S1(b) 线性频率探针", rel < 1e-6,
           f"w_zc={wf:.10f} w_L={wl:.10f} rel={rel:.2e} resid={resid:.2e} (thr 1e-6)")

    N = 32
    A = 1.5
    ts, Q = evolve1(N, 1, A, T=3.0 * N, nonlinear=True)
    w4, _ = zc_freq(ts, Q, 4)
    w6, _ = zc_freq(ts, Q, 6)
    k0 = 2 * np.pi / N
    denom = A ** 2 * k0 ** 3
    G4 = (w4 - wlin1d(N, 1)) / denom
    G6 = (w6 - wlin1d(N, 1)) / denom
    rdiff = abs(G4 - G6) / abs(G4)
    report("S1(c) 探针协议稳定性", rdiff < 1e-3,
           f"G4={G4:.7f} G6={G6:.7f} rel_diff={rdiff:.2e} (thr 1e-3)")

def scan_axial(A):
    xs, Gs, ws, wls = [], [], [], []
    for N in Ns:
        ts, Q = evolve1(N, 1, A, T=2.0 * N, nonlinear=True)
        wf, _ = zc_freq(ts, Q, 4)
        wl = wlin1d(N, 1)
        x = (2 * np.pi / N) ** 2
        G = (wf - wl) / (A ** 2 * x ** 1.5)
        xs.append(x)
        Gs.append(G)
        ws.append(wf)
        wls.append(wl)
    xs = np.array(xs)
    Gs = np.array(Gs)
    S = [float((Gs[i] - Gs[i + 1]) / (xs[i] - xs[i + 1])) for i in range(len(Ns) - 1)]
    c = np.polyfit(xs[-3:], Gs[-3:], 1)
    return {"A": A, "xs": xs, "Gs": Gs, "S": S, "g0": float(c[1]),
            "c1": float(c[0]), "ws": ws, "wls": wls}

def run_main():
    data = {A: scan_axial(A) for A in (1.0, 1.5, 2.0)}
    ok1 = True
    det1 = []
    prev = 0.0
    for A in (1.0, 1.5, 2.0):
        d = data[A]
        dw = d["ws"][2] - d["wls"][2]
        rel = abs(dw) / d["wls"][2]
        ok1 = ok1 and (dw < 0) and (rel > prev)
        prev = rel
        det1.append(f"A={A}: dw={dw:.3e} |dw|/wL={rel:.3e}")
    d2 = data[2.0]
    relA2 = abs(d2["ws"][2] - d2["wls"][2]) / d2["wls"][2]
    ok1 = ok1 and relA2 > 5e-3
    report("C1 非微扰大振幅档确认", ok1, "; ".join(det1) + " (A=2 thr >5e-3)")

    ok2 = True
    det2 = []
    for A in (1.0, 1.5, 2.0):
        d = data[A]
        ratios = [d["S"][i + 1] / d["S"][i] for i in range(len(d["S"]) - 1)]
        good = all(s > 0 for s in d["S"]) and all(r < 1.05 for r in ratios)
        ok2 = ok2 and good
        det2.append(f"A={A}: S_ratio={[round(r, 3) for r in ratios]}")
    report("C2 格距收敛至少二阶", ok2, "; ".join(det2) + " (S ratio <1.05)")

    ok3 = True
    det3 = []
    G0s = {}
    for A in (1.0, 1.5, 2.0):
        d = data[A]
        G0s[A] = d["g0"]
        rel = d["g0"] / G0 - 1.0
        ok3 = ok3 and abs(rel) < 5e-4
        det3.append(f"A={A}: g0={d['g0']:.7f} rel={rel:.2e}")
    drift = abs(G0s[2.0] - G0s[1.0]) / abs(G0)
    ok3 = ok3 and drift < 5e-4
    report("C3 连续极限系数与 A^2 标度", ok3,
           "; ".join(det3) + f"; drift A1->2={drift:.2e} (thr 5e-4)")

    A = 1.5
    g0d = {}
    dir_lines = {}
    det4 = []
    ok4 = True
    for lab, meff in (("[100]", 1), ("[110]", 2), ("[111]", 3)):
        xs, Gs = [], []
        for N in Ns:
            ts, Q = evolve1(N, meff, A, T=2.0 * N, nonlinear=True)
            wf, _ = zc_freq(ts, Q, 4)
            wl = wlin1d(N, meff)
            k0 = 2 * np.pi / N
            x = k0 ** 2
            denom = A ** 2 * np.sqrt(meff) * k0 ** 3
            xs.append(x)
            Gs.append((wf - wl) / denom)
        xs = np.array(xs)
        Gs = np.array(Gs)
        c = np.polyfit(xs[-3:], Gs[-3:], 1)
        g0d[lab] = float(c[1])
        dir_lines[lab] = (xs, Gs, float(c[1]))
        rel = abs(c[1] / G0 - 1.0)
        ok4 = ok4 and rel < 5e-4
        det4.append(f"{lab}: g0={c[1]:.7f} rel={rel:.2e}")
    spread = (max(g0d.values()) - min(g0d.values())) / abs(G0)
    ok4 = ok4 and spread < 1e-4
    report("C4 三方向普适（A=1.5）", ok4,
           "; ".join(det4) + f"; spread={spread:.2e} (thr 1e-4)")

    N = 32
    A = 1.5
    wl = wlin1d(N, 1)
    ts, Q = evolve1(N, 1, A, T=2.0 * N, nonlinear=False)
    wf, _ = zc_freq(ts, Q, 4)
    rel = abs(wf - wl) / wl
    report("C5(a) 线性规则恒真对照", rel < 1e-6, f"rel={rel:.2e} (thr 1e-6)")

    ts2, Q2 = evolve1(N, 2, A, T=2.0 * N, nonlinear=True)
    wf2, _ = zc_freq(ts2, Q2, 4)
    dw_face = wf2 - wlin1d(N, 2)
    k0 = 2 * np.pi / N
    dw_1d = G0 * A ** 2 * k0 ** 3
    dev = abs(dw_face - dw_1d) / abs(dw_face)
    report("C5(b) 1D 错误式判异", dev > 0.10,
           f"dw_face={dw_face:.4e} dw_1D={dw_1d:.4e} dev={dev:.3f} (thr >0.10)")

    for A in (1.0, 1.5, 2.0):
        d = data[A]
        print(f"    A={A}: G=[{', '.join('%.7f' % g for g in d['Gs'])}] "
              f"S=[{', '.join('%.5f' % s for s in d['S'])}] g0={d['g0']:.8f}")
    return data, g0d, dir_lines

def make_figure(data, dir_lines):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    cols = {1.0: "#2a7f2a", 1.5: "#c0392b", 2.0: "#2b6cb0"}
    for A in (1.0, 1.5, 2.0):
        d = data[A]
        c = cols[A]
        ax[0].plot(d["xs"], d["Gs"], "o-", color=c, label=f"A={A}")
        ax[0].plot([0], [d["g0"]], "s", color=c, ms=8)
    ax[0].axhline(G0, color="k", lw=0.8, ls="--")
    ax[0].set_xlabel("x = k0^2")
    ax[0].set_ylabel("G")
    ax[0].set_title("C1-C3 axial G_N vs x")
    ax[0].legend(fontsize=8)

    for A in (1.0, 1.5, 2.0):
        d = data[A]
        c = cols[A]
        dev = np.abs(d["Gs"] - d["g0"])
        ax[1].loglog(d["xs"], dev, "o-", color=c, label=f"A={A}")
    xr = np.array([0.01, 0.16])
    ax[1].loglog(xr, 0.05 * xr, "k--", lw=0.8, label="slope 1")
    ax[1].set_xlabel("x")
    ax[1].set_ylabel("|G_N - g0|")
    ax[1].set_title("deviation vs x")
    ax[1].legend(fontsize=8)

    for lab, c, mk in (("[100]", "#2a7f2a", "o"), ("[110]", "#c0392b", "s"), ("[111]", "#2b6cb0", "^")):
        xs, Gs, g0 = dir_lines[lab]
        ax[2].plot(xs, Gs, mk + "-", color=c, label=lab)
        ax[2].plot([0], [g0], mk, color=c, ms=8)
    ax[2].axhline(G0, color="k", lw=0.8, ls="--")
    ax[2].set_xlabel("x")
    ax[2].set_ylabel("G")
    ax[2].set_title("C4 directions A=1.5")
    ax[2].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(IMG, dpi=150)
    print(f"saved figure: {IMG}")


if __name__ == "__main__":
    print("=" * 72)
    print("criterion 2192: non-perturbative large-amplitude lattice convergence")
    print("=" * 72)
    run_s1()
    data, g0d, dir_lines = run_main()
    make_figure(data, dir_lines)
    print("-" * 72)
    print(f"summary: {len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        raise SystemExit(1)

