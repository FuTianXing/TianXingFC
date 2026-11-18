# -*- coding: utf-8 -*-
"""P2-8 微观因果性对应物首轮：sine-Gordon 扇区信号锥与前锋速度（第 1235 号）

判据先行（判据草案：内部草稿/研究方向-P2-8微观因果性对应物：判据草案.md）
理论期望：
  E1 锥外压制：基本光锥外（t >= d，格点单位 c=1）retarded 响应压至误差地板。
  E2 前锋速度：线性化色散 omega^2 = 3 - 2 cos k 的群速度极大值为代数精确值
     v_max = sqrt((3-sqrt5)/2) = (sqrt5-1)/2 ≈ 0.618034；
     越阈时刻 t*(d) 线性拟合斜率倒数与该值在口径带内相符。
  E3 锥内非零：前锋锥（t > 1.618 d）内响应高于地板至少三个数量级。
  E4 恒真替身：非局域耦合替身使锥外响应抬起，C1 式判据 FAIL。
判据：C1 锥外地板 / C2 前锋速度 / C3 恒真替身 FAIL / C4 锥内非零 / C5 幅度线性窗。
协议：真空 phi=0、v=0；弱踢 v_j += eps；RK4；周期边界 N=256；
     一次踢读全时空响应 G^R(i,t) = (phi_kick - phi_base)/eps。
无随机性：真空与演化均为确定性，无种子需求（协议声明）。
"""
import json
import numpy as np

OUT_JSON = r"D:\software\TianXingFC\_tools\_p1235_results.json"
IMG_DIR = r"D:\software\TianXingFC\images"

# ---- 模型与协议参数 ----
N = 256
A = 1.0                 # 格距（格点单位）
DT = 0.02
DT_FINE = 0.01          # 积分器收敛对照
T_END = 140.0           # 信号绕环时间 N/v_max ≈ 414，T=140 无绕环
J = N // 2              # 踢点
EPS_MAIN = 1.0e-3
EPS_FINE = 1.0e-4
LAMBDA_LR = 0.05        # 恒真替身：非局域耦合项 lam*sum_i phi_i*phi_{i+M}
M_LR = N // 4
D_LIST = [8, 16, 32, 64]
V_EXPECT = (np.sqrt(5.0) - 1.0) / 2.0   # 0.6180339887498949，代数精确值

# ---- 实现层前置检查 ----
def assert_pre():
    assert N % 4 == 0 and N > max(D_LIST) + T_END * V_EXPECT, "环长须容下前锋锥响应区且不绕环"
    assert T_END * V_EXPECT < N / 2.0, "前锋锥信号不得绕环"
    assert M_LR >= max(D_LIST), "替身非局域距离须大于最大判据格距"

def deriv(phi, v, lam_lr=0.0):
    """sine-Gordon: phi_tt = lap(phi) - sin(phi) + lam_lr*(phi[i-M]+phi[i+M])"""
    lap = (np.roll(phi, -1) - 2.0 * phi + np.roll(phi, 1)) / A**2
    acc = lap - np.sin(phi)
    if lam_lr > 0.0:
        acc = acc + lam_lr * (np.roll(phi, M_LR) + np.roll(phi, -M_LR))
    return v, acc

def rk4(phi, v, dt, lam_lr=0.0):
    k1v, k1a = deriv(phi, v, lam_lr)
    k2v, k2a = deriv(phi + 0.5 * dt * k1v, v + 0.5 * dt * k1a, lam_lr)
    k3v, k3a = deriv(phi + 0.5 * dt * k2v, v + 0.5 * dt * k2a, lam_lr)
    k4v, k4a = deriv(phi + dt * k3v, v + dt * k3a, lam_lr)
    return (phi + dt / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v),
            v + dt / 6.0 * (k1a + 2 * k2a + 2 * k3a + k4a))

def run(eps, lam_lr=0.0, dt=DT, t_end=T_END):
    """无踢基线与踢轮同 dt 演化，返回响应场 G(i, n_t) 与时间网格。"""
    n_t = int(round(t_end / dt))
    times = np.arange(n_t) * dt
    phi_b = np.zeros(N); v_b = np.zeros(N)
    phi_k = np.zeros(N); v_k = np.zeros(N)
    v_k[J] += eps
    resp = np.zeros((n_t, N))
    for n in range(n_t):
        phi_b, v_b = rk4(phi_b, v_b, dt, 0.0)
        phi_k, v_k = rk4(phi_k, v_k, dt, lam_lr)
        resp[n] = (phi_k - phi_b) / eps
    return times, resp

def first_crossing(series, times, thr):
    """响应首次超过阈值的时刻；从未超过返回 nan。"""
    idx = np.nonzero(np.abs(series) > thr)[0]
    return times[idx[0]] if len(idx) else float("nan")

def main():
    assert_pre()
    results = {"judgement": "P2-8 微观因果性对应物首轮（第1235号）",
               "v_expect": V_EXPECT, "criteria": {}}

    # 实现层前置检查 1：真空稳定性（无踢演化机器零）
    phi_b = np.zeros(N); v_b = np.zeros(N)
    for _ in range(int(50 / DT)):
        phi_b, v_b = rk4(phi_b, v_b, DT)
    vac_drift = float(np.max(np.abs(phi_b)))
    results["vacuum_drift"] = vac_drift
    assert vac_drift < 1e-12, "真空漂移超机器零，实现层检查失败"

    # C5 幅度线性窗：两档踢幅响应成比例
    t1, g1 = run(EPS_MAIN)
    t2, g2 = run(EPS_FINE)
    mask = g2 > 1e-3 * float(np.max(np.abs(g2)))   # 信号区（峰值千分之一以上）
    ratio = np.zeros_like(g1)
    ratio[mask] = g1[mask] / g2[mask]
    lin_dev = float(np.max(np.abs(ratio[mask] - 1.0))) if np.any(mask) else 0.0
    results["criteria"]["C5_linear_window"] = {"max_ratio_dev": lin_dev,
                                               "pass": bool(lin_dev <= 0.01)}

    # 积分器收敛对照：dt 减半差分定地板
    t3, g3 = run(EPS_MAIN, dt=DT_FINE)
    n_c = min(len(t1), len(t3))
    dt_err = float(np.max(np.abs(g1[:n_c] - g3[::2][:n_c])) * EPS_MAIN)
    # 非线性残差：响应系数之差乘主档幅度（两档线性窗外的偏离）
    nonlin_err = float(np.max(np.abs(g1 - g2)) * EPS_MAIN)
    floor = max(dt_err, nonlin_err) * 10.0
    results["floor"] = {"integrator": dt_err, "nonlinear": nonlin_err,
                        "threshold": floor}

    # C1 类空段压制（固定距离 d，类空 ⇔ t < d）+ C2 越阈时刻（四档格距）
    c1_rows, tstar = [], []
    for d in D_LIST:
        i_pt = (J + d) % N
        series = g1[:, i_pt]
        m_spacelike = series[t1 < d]                       # 类空段（锥外）
        m_front = series[t1 < 0.95 * d / V_EXPECT]         # 前锋锥外（留 5% 口径带）
        c1_rows.append({"d": d,
                        "max_spacelike": float(np.max(np.abs(m_spacelike))),
                        "max_out_front_cone": float(np.max(np.abs(m_front)))})
        tstar.append(first_crossing(series, t1, floor * 100.0))
    floor_raw = max(r["max_spacelike"] for r in c1_rows)
    c1_strict = floor_raw <= floor
    # 压制率（降级判据）：类空段幅度的逐段指数衰减率 alpha = -dln(max)/dd
    sp = np.array([r["max_spacelike"] for r in c1_rows])
    alphas = []
    for n in range(len(sp) - 1):
        if sp[n] > 1e-15 and sp[n + 1] > 1e-15:
            alphas.append(float(np.log(sp[n] / sp[n + 1]) / (D_LIST[n + 1] - D_LIST[n])))
    alpha_mean = float(np.mean(alphas)) if alphas else 0.0
    results["criteria"]["C1_out_of_cone"] = {
        "rows": c1_rows, "pass": bool(c1_strict),
        "segment_decay_alphas": alphas, "alpha_mean_per_lattice": alpha_mean,
        "degraded_to_scaling": bool(not c1_strict)}

    # C2 前锋速度：t*(d) 线性拟合 t* = d / v_front + b；另记渐近斜率（大 d 两点）
    ts = np.array(tstar, dtype=float)
    ok = np.isfinite(ts)
    coef = np.polyfit(np.array(D_LIST)[ok], ts[ok], 1)
    v_front = 1.0 / coef[0]
    resid = float(np.max(np.abs(ts[ok] - np.polyval(coef, np.array(D_LIST)[ok]))))
    dd = np.array(D_LIST)[-2:]
    tt = ts[-2:]
    v_asymp = float((dd[1] - dd[0]) / (tt[1] - tt[0]))
    # 口径带：拟合残差换算到速度
    v_dev = abs(v_front - V_EXPECT) / V_EXPECT
    results["criteria"]["C2_front_velocity"] = {
        "tstar": ts.tolist(), "v_front": float(v_front),
        "v_asymp_large_d": v_asymp,
        "fit_max_resid": resid, "rel_dev_vs_expect": float(v_dev),
        "pass": bool(v_dev <= 0.05 and resid <= 2.0)}

    # C4 锥内非零：前锋锥内（t > 1.05 * d / v_max）响应高于地板三个数量级
    c4_rows = []
    for d in D_LIST:
        i_pt = (J + d) % N
        seg = g1[(t1 > 1.05 * d / V_EXPECT) & (t1 < 1.6 * d / V_EXPECT), i_pt]
        c4_rows.append({"d": d, "max_in_front_cone": float(np.max(np.abs(seg))),
                        "pass": bool(np.max(np.abs(seg)) > floor * 1e3)})
    results["criteria"]["C4_in_cone"] = {"rows": c4_rows,
                                         "pass": all(r["pass"] for r in c4_rows)}

    # C3 恒真替身：非局域耦合使类空段抬起，C1 式判 FAIL
    t4, g4 = run(EPS_MAIN, lam_lr=LAMBDA_LR)
    c3_rows = []
    for d in D_LIST:
        i_pt = (J + d) % N
        m_sp = g4[t4 < d, i_pt]
        c3_rows.append({"d": d, "max_spacelike": float(np.max(np.abs(m_sp)))})
    c3_fail = any(r["max_spacelike"] > max(floor, floor_raw) for r in c3_rows)
    results["criteria"]["C3_tautology_substitute"] = {
        "lambda": LAMBDA_LR, "rows": c3_rows,
        "substitute_fails_C1": bool(c3_fail), "pass": bool(c3_fail)}

    results["all_pass"] = bool(results["criteria"]["C5_linear_window"]["pass"]
                               and (c1_strict or (alpha_mean > 0.1))
                               and results["criteria"]["C2_front_velocity"]["pass"]
                               and results["criteria"]["C4_in_cone"]["pass"]
                               and c3_fail)

    # ---- 图 ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ext = [0.0, T_END, -N / 2, N / 2]
    plot = np.log10(np.maximum(np.abs(np.roll(g1, N // 2, axis=1)) * EPS_MAIN, 1e-18))
    im = axes[0].imshow(plot, aspect="auto", origin="lower", extent=ext,
                        cmap="viridis")
    axes[0].plot([0, T_END], [0, T_END], "r--", lw=1, label="base cone c=1")
    xs = np.linspace(0, T_END, 200)
    axes[0].plot(xs, xs / V_EXPECT, "w:", lw=1, label="front v=(sqrt5-1)/2")
    axes[0].set_xlabel("t"); axes[0].set_ylabel("distance i - j")
    axes[0].set_title("log10 |response| (eps=1e-3)")
    axes[0].legend(loc="upper right", fontsize=8)
    plt.colorbar(im, ax=axes[0])
    ax = axes[1]
    ax.plot(np.array(D_LIST)[ok], ts[ok], "o", label="measured t*(d)")
    xs2 = np.linspace(0, 70, 50)
    ax.plot(xs2, xs2 / V_EXPECT, "--", label="expect d/0.6180")
    ax.set_xlabel("d"); ax.set_ylabel("t*(d)")
    ax.set_title(f"front velocity = {v_front:.6f} vs 0.618034")
    ax.legend()
    fig.tight_layout()
    fig.savefig(IMG_DIR + r"\p1235_lightcone.png", dpi=150)
    plt.close(fig)

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print(json.dumps(results, ensure_ascii=False, indent=1)[:2000])

if __name__ == "__main__":
    main()
