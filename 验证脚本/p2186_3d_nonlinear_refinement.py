# -*- coding: utf-8 -*-
"""
p2186_3d_nonlinear_refinement.py —— M3 缺口一余项：三维非线性区的格距细化收敛阶（判据第 2186 号）

【背景】判据第 872 号确认三维软化形态保持（A=0.5/1/1.5 两方向 FFT 读数），
判据第 2174 号确认三维线性色散为精确本征值并给出四阶长波修正与 6:3:2 方向指纹。
未验的是非线性部分的格距细化收敛档：固定物理盒子与波形（模式序号 m=1），加密格点
N=16→24→32（l_P=L/N→0，无量纲 k=2πm/N∝l_P），三维非线性软化频移是否按理论阶收敛。

【理论期望（先于实现推导）】
  三维格点物质侧方程（AMP=1）：
    theta_ddot = Σ_μ [sin(theta_{x+e_μ}-theta_x) - sin(theta_x-theta_{x-e_μ})]
  长波展开（u_μ=∂_μθ）：
    theta_ddot = Σ_μ [∂_μ²θ + (1/12)∂_μ⁴θ - (1/6)∂_μ(u_μ³)] + ...
  驻波初值 θ=A·cos(k·x)、dot θ=0。三次非线性项的基频分量给出
    δω ≡ ω_nl - ω_L = -(3/64)·A²·S4/|k|·[1 + c_1·x + O(x²)]，S4=Σ_μ k_μ⁴，x=S4/|k|²。
  即归一化软化系数 G ≡ δω/(A²·S4/|k|) 连续极限为 g0=-3/64（三方向普适），
  格距修正按 x∝(k l_P)²∝l_P² 缩放（二阶收敛）：G/g0 - 1 = c_1·x + O(x²)。
  振幅标度：δω ∝ A²（四次非线性相对项 O(A²·x)）。

【判据表（先于实现写死；容差预算）】
  S1(a) 3D Verlet 能量守恒（随机小振幅，N=16, dt=0.005, T=10）：
      max|ΔE|/E < 1e-4（Verlet 幅度预算 (dt²/8)ω_max²≈3.75e-5，ω_max=√12）。
  S1(b) 线性频率探针：N=16 轴向、A=0.05 线性演化，|ω_fit-ω_L|/ω_L < 1e-6
      （Verlet 频偏预算 (ωdt)²/24≈1.6e-7，阈留 6 倍）；探针=空间傅里叶投影+含常数项
      的谐波最小二乘拟合（(1,3,5) 次谐波），FFT 网格粗扫+有界精修。
  S1(c) 探针协议稳定性：N=24 轴向 A=0.4 的非线性时间序列，谐波截断 (1,3) 与 (1,3,5)
      两种拟合的频差 < 1e-9（实测 ~1e-11，阈留 100 倍）。
  C1  三方向连续极限系数：方向 [100]、[110]、[111]，N=16/24/32，m=1，A=0.4，T=60。
      由最细两档（N=24、32）按 G 对 x 线性外推得 g0_est；要求
      |g0_est/g0 - 1| < 0.5%（预算：O(x²) 截断误差 |c2|·x1·x2≤2.64e-3 取 0.5%）。
  C2  格距细化二阶收敛：每个方向两对相邻档的 log-log 斜率
      p = ln(|dev_a|/|dev_b|)/ln(x_a/x_b)，dev=G/g0-1；要求 |p-1| < 0.08
      （预算：次阶项 b·x² 使局域斜率偏移 ≤|b|x_max/(1+b x_max)；|b|≤0.35、
      x_max=0.154 给 5.1%，加协议误差取 8%）。
  C3  振幅标度：N=24 轴向 m=1，A=0.15/0.30/0.60；要求 δω<0、|δω| 随 A 单调增，
      且 δω/A² 相对均值的散布 < 0.5%（四次项相对 O(0.1·A²·x)≈0.25% 预算）。
  C4(a) 恒真对照：线性规则（sin→Δ）N=24 轴向 A=0.4，|ω_fit-ω_L|/ω_L < 1e-6。
  C4(b) 1D 错误式判异：面对角 N=24 A=0.4 的实测 δω 对 1D 预测 -(3/64)A²k_0³
      偏差 > 10%（渐近差 1-1/√2≈29.3%，有限 k 修正后约 28%）。

【边界声明】
  判据稳健：g0 与收敛阶为解析恒等式的数值确认，探针协议已锁定；振幅标度与 1D 判异
  基准带读数层典型。射程外：三维非线性区格距细化的非微扰大振幅（A≳1）收敛、
  三维缺陷线形态、时间边 A^0 与量子层。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

IMG = r"D:\software\TianXingFC\images\p2186_3d_nonlinear_refinement.png"
AMP = 1.0
G0 = -3.0 / 64.0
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
    return AMP * out


def energy3(theta, v):
    e = 0.5 * float(np.sum(v * v))
    for ax in range(3):
        e += AMP * float(np.sum(1.0 - np.cos(np.roll(theta, -1, axis=ax) - theta)))
    return e


def wave3(N, kv):
    x = np.arange(N)
    KX, KY, KZ = np.meshgrid(kv[0] * x, kv[1] * x, kv[2] * x, indexing="ij")
    return np.cos(KX + KY + KZ)


def evolve_probe(N, kv, A, dt=0.005, T=60.0, nonlinear=True):
    """独立演化并逐拍记录空间投影 Q(t)=2/N³ Σ θ·cos(k·x)。"""
    W = wave3(N, kv)
    th = A * W
    v = np.zeros_like(th)
    n = int(round(T / dt))
    ts = np.empty(n + 1)
    Q = np.empty(n + 1)
    Q[0] = 2.0 * float(np.sum(th * W)) / N ** 3
    ts[0] = 0.0
    for s in range(n):
        a = accel3(th, nonlinear)
        v += 0.5 * dt * a
        th += dt * v
        a = accel3(th, nonlinear)
        v += 0.5 * dt * a
        Q[s + 1] = 2.0 * float(np.sum(th * W)) / N ** 3
        ts[s + 1] = (s + 1) * dt
    return ts, Q


def fit_freq(t, q, w0, harm=(1, 3, 5)):
    """含常数项的谐波最小二乘：Q(t)=a0+Σ_m [a_m cos(mωt)+b_m sin(mωt)]。"""
    def sse(w):
        cols = [np.ones_like(t)]
        for m in harm:
            cols.append(np.cos(m * w * t))
            cols.append(np.sin(m * w * t))
        M = np.column_stack(cols)
        coef, *_ = np.linalg.lstsq(M, q, rcond=None)
        r = q - M @ coef
        return float(r @ r)

    grid = np.linspace(w0 * 0.94, w0 * 1.06, 121)
    vals = [sse(w) for w in grid]
    wg = grid[int(np.argmin(vals))]
    step = grid[1] - grid[0]
    res = minimize_scalar(sse, bounds=(wg - step, wg + step), method="bounded",
                          options={"xatol": 1e-12})
    return float(res.x), float(res.fun)


def w_lin_of(kv):
    return float(np.sqrt(sum(2.0 * AMP * (1.0 - np.cos(k)) for k in kv)))


# ---------------- S1 冒烟 ----------------

def run_s1():
    rng = np.random.default_rng(20261227)
    N = 16
    th = 0.1 * rng.standard_normal((N, N, N))
    th -= th.mean()
    v = np.zeros_like(th)
    E0 = energy3(th, v)
    drift = 0.0
    dt, n = 0.005, int(10.0 / 0.005)
    for _ in range(n):
        a = accel3(th, True)
        v += 0.5 * dt * a
        th += dt * v
        a = accel3(th, True)
        v += 0.5 * dt * a
        drift = max(drift, abs(energy3(th, v) - E0) / E0)
    report("S1(a) 3D 能量守恒冒烟", drift < 1e-4,
           f"max|dE|/E={drift:.2e}（阈 1e-4，Verlet 预算 3.75e-5）")

    kv = (2 * np.pi / 16, 0.0, 0.0)
    wL = w_lin_of(kv)
    ts, Q = evolve_probe(16, kv, 0.05, T=30.0, nonlinear=False)
    wf, _ = fit_freq(ts, Q, wL)
    rel = abs(wf - wL) / wL
    report("S1(b) 线性频率探针", rel < 1e-6,
           f"w_fit={wf:.10f} w_L={wL:.10f} rel={rel:.2e}（阈 1e-6，Verlet 预算 1.6e-7）")


# ---------------- C1/C2 三方向格距细化 ----------------

def run_c1_c2():
    A, T = 0.4, 60.0
    dirs = {
        "轴向 [100]": lambda N: (2 * np.pi * 1 / N, 0.0, 0.0),
        "面对角 [110]": lambda N: (2 * np.pi * 1 / N, 2 * np.pi * 1 / N, 0.0),
        "体对角 [111]": lambda N: (2 * np.pi * 1 / N, 2 * np.pi * 1 / N, 2 * np.pi * 1 / N),
    }
    Ns = [16, 24, 32]
    res = {}
    harm_ok = None
    for label, kfun in dirs.items():
        rows = []
        for N in Ns:
            kv = kfun(N)
            wL = w_lin_of(kv)
            S4 = float(sum(k ** 4 for k in kv))
            kn = float(np.sqrt(sum(k ** 2 for k in kv)))
            x = S4 / kn ** 2
            ts, Q = evolve_probe(N, kv, A, T=T, nonlinear=True)
            wf, sse = fit_freq(ts, Q, wL, harm=(1, 3, 5))
            if label == "轴向 [100]" and N == 24:
                wf2, _ = fit_freq(ts, Q, wL, harm=(1, 3))
                harm_ok = abs(wf - wf2)
            dw = wf - wL
            G = dw / (A ** 2 * S4 / kn)
            rows.append({"N": N, "kv": kv, "x": x, "dw": dw, "G": G, "sse": sse})
        # 最细两档（按 x 升序的最后两档）
        r_s = sorted(rows, key=lambda r: r["x"])
        g_est = (r_s[0]["G"] * r_s[1]["x"] - r_s[1]["G"] * r_s[0]["x"]) / (
            r_s[1]["x"] - r_s[0]["x"])
        rows.sort(key=lambda r: -r["x"])   # N=16,24,32
        slopes = []
        for a, b in ((rows[0], rows[1]), (rows[1], rows[2])):
            deva = a["G"] / G0 - 1.0
            devb = b["G"] / G0 - 1.0
            p = np.log(abs(deva / devb)) / np.log(a["x"] / b["x"])
            slopes.append(float(p))
        res[label] = {"rows": rows, "g_est": g_est, "slopes": slopes}
    report("S1(c) 探针协议稳定性（谐波截断 (1,3) vs (1,3,5)）", harm_ok < 1e-9,
           f"频差={harm_ok:.2e}（阈 1e-9）")

    ok1 = True
    det1 = []
    for label, r in res.items():
        relest = r["g_est"] / G0 - 1.0
        ok1 &= abs(relest) < 5e-3
        det1.append(f"{label}: g0_est={r['g_est']:.7f} rel={relest:.2e}")
    report("C1 三方向连续极限系数 = -3/64", ok1, "；".join(det1) + "（阈 0.5%）")

    ok2 = True
    det2 = []
    for label, r in res.items():
        sl = r["slopes"]
        ok2 &= all(abs(p - 1.0) < 0.08 for p in sl)
        det2.append(f"{label}: p=[{sl[0]:.4f},{sl[1]:.4f}]")
    report("C2 格距细化二阶收敛阶（dev∝x∝k²∝l_P²）", ok2,
           "；".join(det2) + "（阈 |p-1|<0.08）")

    # 打印三方向各档细节
    for label, r in res.items():
        ss = "，".join(
            f"N={q['N']} x={q['x']:.5f} G={q['G']:.6f}" for q in r["rows"])
        print(f"    {label}: {ss}")
    return res


# ---------------- C3 振幅标度 ----------------

def run_c3():
    N = 24
    kv = (2 * np.pi / N, 0.0, 0.0)
    wL = w_lin_of(kv)
    S4 = float(sum(k ** 4 for k in kv))
    kn = float(np.sqrt(sum(k ** 2 for k in kv)))
    As = [0.15, 0.30, 0.60]
    vals, dws = [], []
    for A in As:
        ts, Q = evolve_probe(N, kv, A, T=60.0, nonlinear=True)
        wf, _ = fit_freq(ts, Q, wL)
        dw = wf - wL
        dws.append(dw)
        vals.append(dw / A ** 2)
    vals = np.array(vals)
    mean = float(vals.mean())
    spread = float(np.max(np.abs(vals - mean / 1.0) / abs(mean)))
    mono = all(dws[i] < 0 for i in range(len(dws))) and all(
        abs(dws[i + 1]) > abs(dws[i]) for i in range(len(dws) - 1))
    ok = mono and spread < 5e-3
    report("C3 振幅标度 A² 与软化单调性", ok,
           f"dw/A²={['%.5e' % v for v in vals]} 散布={spread:.2e}（阈 5e-3）；单调={mono}")
    return As, vals


# ---------------- C4 恒真与错误式对照 ----------------

def run_c4(res):
    N = 24
    kv = (2 * np.pi / N, 0.0, 0.0)
    wL = w_lin_of(kv)
    ts, Q = evolve_probe(N, kv, 0.4, T=60.0, nonlinear=False)
    wf, _ = fit_freq(ts, Q, wL)
    rel = abs(wf - wL) / wL
    report("C4(a) 恒真对照：线性规则零频移", rel < 1e-6,
           f"rel={rel:.2e}（阈 1e-6）")

    face = res["面对角 [110]"]["rows"]
    r24 = [q for q in face if q["N"] == 24][0]
    k0 = 2 * np.pi / N
    pred_1d = G0 * 0.4 ** 2 * k0 ** 3
    dev = abs(r24["dw"] - pred_1d) / abs(r24["dw"])
    report("C4(b) 1D 错误式判异（面对角）", dev > 0.10,
           f"实测 dw={r24['dw']:.4e}，1D 预测={pred_1d:.4e}，偏差={dev:.3f}（阈 >0.10）")


# ---------------- 出图 ----------------

def make_figure(res, As, amp_vals):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    colors = {"轴向 [100]": "#2a7f2a", "面对角 [110]": "#c0392b", "体对角 [111]": "#2b6cb0"}
    for label, r in res.items():
        c = colors[label]
        rows = sorted(r["rows"], key=lambda q: q["x"])
        xs = [q["x"] for q in rows]
        Gs = [q["G"] / G0 for q in rows]
        ax[0].plot(xs, Gs, "o-", color=c, label=label)
        ax[0].plot([0], [r["g_est"] / G0], "s", color=c, ms=8)
        ax[1].loglog(xs, [abs(g - 1.0) for g in Gs], "o-", color=c, label=label)
    ax[0].axhline(1.0, color="k", lw=0.8, ls="--")
    ax[0].set_xlabel(r"$x=S_4/\vert k\vert^2$")
    ax[0].set_ylabel(r"$G/g_0$")
    ax[0].set_title("C1/C2 三维非线性软化的格距细化")
    ax[0].legend(fontsize=7)
    xx = np.array([0.03, 0.2])
    ax[1].loglog(xx, 0.12 * xx, "k--", lw=0.9, label="斜率 1（二阶收敛）")
    ax[1].set_xlabel(r"$x=S_4/\vert k\vert^2$")
    ax[1].set_ylabel(r"$\vert G/g_0-1\vert$")
    ax[1].set_title("C2 收敛阶（log-log）")
    ax[1].legend(fontsize=7)
    ax[2].plot(As, amp_vals, "o-", color="#2a7f2a")
    ax[2].axhline(np.mean(amp_vals), color="k", lw=0.8, ls="--")
    ax[2].set_xlabel("振幅 A（rad）")
    ax[2].set_ylabel(r"$\delta\omega/A^2$")
    ax[2].set_title("C3 振幅标度 A²")
    plt.tight_layout()
    plt.savefig(IMG, dpi=150)
    print(f"图已存：{IMG}")


if __name__ == "__main__":
    print("=" * 72)
    print("判据第 2186 号：三维非线性区的格距细化收敛阶")
    print("=" * 72)
    run_s1()
    res = run_c1_c2()
    As, amp_vals = run_c3()
    run_c4(res)
    make_figure(res, As, amp_vals)
    print("-" * 72)
    print(f"汇总：{len(PASS)} 项通过，{len(FAIL)} 项失败")
    if FAIL:
        print("失败项：", FAIL)
