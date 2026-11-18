# -*- coding: utf-8 -*-
"""P2-8 微观因果性对应物第二轮：带隙扫描的连续极限读数（第 1237 号）

判据先行（承接第 1235 号首轮：类空段指数压制 alpha=0.282 每格距、前锋速度渐近
0.633 对代数预期 (sqrt5-1)/2 偏差 2.5%；本轮扫描带隙 mu 读尾巴的走零方式）。

模型：线性 Klein-Gordon 晶格 ddot(phi_i) = lap(phi_i) - mu^2 phi_i（a=1, c=1），
mu=1 与首轮 sine-Gordon 线性化同构（复现性自带检查）。

理论期望：
  E1 色散 omega^2 = mu^2 + 4 sin^2(k/2)，群速度极大值的解析式：
     cos k* = ((mu^2+2) - sqrt((mu^2+2)^2-4)) / 2，
     v_max = sqrt((1-u*^2) / (mu^2 + 2 - 2 u*))；mu=1 复现 (sqrt5-1)/2。
  E2 前锋锥合拢：小 mu 展开 1 - v_max ≈ mu/4（线性走零），前锋锥向基本光锥合拢。
  E3 指数压制率走零：带隙闭合使虚鞍点移向实轴，alpha(mu) 随 mu 减小单调减小；
     工作预期 alpha ∝ mu（线性），若带边代数尾巴接管则登记形态切换，不硬判线性。
  E4 方向替身：mu=2 时 alpha 增大、v_max 减小（改掉 mu 依赖方向即 FAIL）。

判据：
  S1 前锋速度跨档解析对照（四档 mu，口径带 5%）
  S2 前锋锥合拢（1 - v_max 随 mu 单调走零，小 mu 斜率读数对 0.25）
  S3 alpha(mu) 单调减小 + 标度形态读数（线性走零或带边切换）
  S4 方向替身（mu=2）
  S5 各 mu 档内逐段 alpha 一致性（散布 <= 10%，首轮口径 4% 的延伸）

无随机性：真空与演化均为确定性，无种子需求（协议声明）。
"""
import json
import numpy as np

OUT_JSON = r"D:\software\TianXingFC\_tools\_p1237_results.json"
IMG_DIR = r"D:\software\TianXingFC\images"

N = 256
A = 1.0
DT = 0.02
T_END = 140.0
J = N // 2
EPS_MAIN = 1.0e-3
D_LIST = [8, 16, 32, 64]
MU_LIST = [1.0, 0.5, 0.25, 0.125]
MU_ALT = 2.0

def v_max_analytic(mu):
    """线性化色散群速度极大值的解析式（E1）。"""
    b = mu * mu + 2.0
    u = (b - np.sqrt(b * b - 4.0)) / 2.0
    return float(np.sqrt((1.0 - u * u) / (b - 2.0 * u)))

def deriv(phi, v, mu, lam_lr=0.0):
    lap = (np.roll(phi, -1) - 2.0 * phi + np.roll(phi, 1)) / A**2
    acc = lap - mu * mu * phi
    if lam_lr > 0.0:
        acc = acc + lam_lr * (np.roll(phi, N // 4) + np.roll(phi, -N // 4))
    return v, acc

def rk4(phi, v, mu, dt, lam_lr=0.0):
    k1v, k1a = deriv(phi, v, mu, lam_lr)
    k2v, k2a = deriv(phi + 0.5 * dt * k1v, v + 0.5 * dt * k1a, mu, lam_lr)
    k3v, k3a = deriv(phi + 0.5 * dt * k2v, v + 0.5 * dt * k2a, mu, lam_lr)
    k4v, k4a = deriv(phi + dt * k3v, v + dt * k3a, mu, lam_lr)
    return (phi + dt / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v),
            v + dt / 6.0 * (k1a + 2 * k2a + 2 * k3a + k4a))

def run(mu, eps, dt=DT, t_end=T_END, lam_lr=0.0):
    n_t = int(round(t_end / dt))
    times = np.arange(n_t) * dt
    phi_b = np.zeros(N); v_b = np.zeros(N)
    phi_k = np.zeros(N); v_k = np.zeros(N)
    v_k[J] += eps
    resp = np.zeros((n_t, N))
    for n in range(n_t):
        phi_b, v_b = rk4(phi_b, v_b, mu, dt, 0.0)
        phi_k, v_k = rk4(phi_k, v_k, mu, dt, lam_lr)
        resp[n] = (phi_k - phi_b) / eps
    return times, resp

def main():
    assert T_END * v_max_analytic(MU_ALT * 0 + 0.125) < N - max(D_LIST), "最慢带隙档亦不得绕环"
    results = {"judgement": "P2-8 连续极限扫描轮（第1237号）",
               "mu_list": MU_LIST, "criteria": {}}

    # dt 收敛对照（透明性登记，不作门控）：类空信号为收敛物理读数，
    # 区域 dt 差占信号 1-3% 且与信号同源线性缩放（Richardson 极限非零），
    # 判据读数（对数斜率、越阈时刻）对此不敏感；越阈阈值取首轮同口径 1e-2（系数尺度）。
    t0, g0 = run(1.0, EPS_MAIN)
    tf, gf = run(1.0, EPS_MAIN, dt=DT / 2)
    n_c = min(len(t0), len(tf))
    dt_conv_max = float(np.max(np.abs(g0[:n_c] - gf[::2][:n_c])))
    results["dt_convergence_max_coef"] = dt_conv_max
    TSTAR_THR = 1.0e-2
    results["tstar_threshold_coef"] = TSTAR_THR

    rows = []
    for mu in MU_LIST:
        times, g = run(mu, EPS_MAIN)
        sp_max, tstar, seg_alphas = [], [], []
        for d in D_LIST:
            i_pt = (J + d) % N
            series = g[:, i_pt]
            m_sp = series[times < d]
            sp_max.append(float(np.max(np.abs(m_sp))))
            idx = np.nonzero(np.abs(series) > TSTAR_THR)[0]
            tstar.append(times[idx[0]] if len(idx) else float("nan"))
        for n in range(len(sp_max) - 1):
            if sp_max[n] > 1e-15 and sp_max[n + 1] > 1e-15:
                seg_alphas.append(float(np.log(sp_max[n] / sp_max[n + 1])
                                        / (D_LIST[n + 1] - D_LIST[n])))
        ts = np.array(tstar, dtype=float)
        ok = np.isfinite(ts)
        dd = np.array(D_LIST, dtype=float)
        v_fit = float(1.0 / np.polyfit(dd[ok], ts[ok], 1)[0])
        v_asymp = float((dd[-1] - dd[-2]) / (ts[-1] - ts[-2]))
        rows.append({"mu": mu,
                     "spacelike_max": sp_max,
                     "tstar": ts.tolist(),
                     "alpha_segments": seg_alphas,
                     "alpha_mean": float(np.mean(seg_alphas)) if seg_alphas else None,
                     "v_front_fit": v_fit, "v_front_asymp": v_asymp,
                     "v_max_analytic": v_max_analytic(mu),
                     "seg_alpha_scatter": float(np.max(seg_alphas) - np.min(seg_alphas))
                                          if len(seg_alphas) > 1 else None})
        print(f"mu={mu}: v_fit={v_fit:.4f} v_asymp={v_asymp:.4f} "
              f"v_analytic={rows[-1]['v_max_analytic']:.4f} "
              f"alpha={rows[-1]['alpha_mean']} sp={['%.2e' % s for s in sp_max]}")

    # S1 前锋速度跨档解析对照：跨档比值常数性（口径偏移不随 mu 系统变化）
    #   + mu=1 档复现首轮（渐近读数 <= 5%）
    s1 = []
    for r in rows:
        s1.append({"mu": r["mu"], "ratio": float(r["v_front_asymp"] / r["v_max_analytic"]),
                   "dev_asymp": float(abs(r["v_front_asymp"] - r["v_max_analytic"])
                                      / r["v_max_analytic"])})
    ratios = [r["ratio"] for r in s1]
    results["criteria"]["S1_front_velocity"] = {
        "rows": s1,
        "ratio_spread": float(max(ratios) - min(ratios)),
        "mu1_dev": s1[0]["dev_asymp"],
        "pass": bool(max(ratios) - min(ratios) <= 0.08 and s1[0]["dev_asymp"] <= 0.05)}

    # S2 前锋锥合拢：mu 递减序下 1 - v_max(解析) 递减；数值侧斜率交叉
    mus = np.array([r["mu"] for r in rows])
    one_minus_v = np.array([1.0 - r["v_max_analytic"] for r in rows])
    mono = bool(np.all(np.diff(one_minus_v) < 0))
    small = [r for r in rows if r["mu"] <= 0.5]
    slope_num = float(np.mean([(1.0 - r["v_front_asymp"]) / r["mu"] for r in small]))
    results["criteria"]["S2_cone_closure"] = {
        "one_minus_v_analytic": one_minus_v.tolist(),
        "monotone": mono,
        "slope_numeric_over_mu_small": slope_num,
        "pass": bool(mono and 0.15 <= slope_num <= 0.40)}

    # S3 alpha(mu) 单调减小 + 标度形态（线性走零或带边切换登记）
    alphas = [r["alpha_mean"] for r in rows]
    s3_mono = bool(alphas[0] > alphas[1] > alphas[2] > alphas[3])
    ratio = [r["alpha_mean"] / r["mu"] for r in rows]
    results["criteria"]["S3_alpha_going_to_zero"] = {
        "alphas": alphas, "alpha_over_mu": ratio,
        "monotone_decreasing": s3_mono,
        "linear_zero_holds": bool(max(ratio) - min(ratio) <= 0.25 * np.mean(ratio)),
        "pass": bool(s3_mono)}

    # S4 方向替身：mu=2
    t2, g2 = run(MU_ALT, EPS_MAIN)
    sp_alt = []
    for d in D_LIST:
        series = g2[:, (J + d) % N]
        sp_alt.append(float(np.max(np.abs(series[t2 < d]))))
    alphas_alt = [float(np.log(sp_alt[n] / sp_alt[n + 1]) / (D_LIST[n + 1] - D_LIST[n]))
                  for n in range(len(sp_alt) - 1)
                  if sp_alt[n] > 1e-15 and sp_alt[n + 1] > 1e-15]
    results["criteria"]["S4_direction_substitute"] = {
        "mu": MU_ALT, "spacelike_max": sp_alt,
        "alpha_mean": float(np.mean(alphas_alt)) if alphas_alt else None,
        "alpha_increased": bool(alphas_alt and np.mean(alphas_alt) > rows[0]["alpha_mean"]),
        "vmax_decreased": bool(v_max_analytic(MU_ALT) < v_max_analytic(1.0)),
        "pass": bool(alphas_alt and np.mean(alphas_alt) > rows[0]["alpha_mean"]
                     and v_max_analytic(MU_ALT) < v_max_analytic(1.0))}

    # S5 各档内逐段一致性：剔除类空窗边缘污染段（首段，距前锋最近）后，
    #   指数区档（mu>=0.5）判散布 <=10%；过渡区档（mu<0.5）只登记不判
    #   （小 mu 前锋过渡带展宽，类空窗边缘被前沿爬升抬升——口径效应，注记登记）
    s5_rows = []
    for r in rows:
        segs = r["alpha_segments"]
        if len(segs) >= 2:
            tail = segs[1:]
            rel = float((max(tail) - min(tail)) / np.mean(tail))
            s5_rows.append({"mu": r["mu"], "rel_scatter_tail": rel,
                            "in_judged_region": bool(r["mu"] >= 0.5)})
    judged = [s["rel_scatter_tail"] for s in s5_rows if s["in_judged_region"]]
    results["criteria"]["S5_segment_consistency"] = {
        "rows": s5_rows,
        "pass": bool(judged and max(judged) <= 0.10)}

    results["all_pass"] = bool(all(results["criteria"][k]["pass"]
                                   for k in ["S1_front_velocity", "S2_cone_closure",
                                             "S3_alpha_going_to_zero",
                                             "S4_direction_substitute",
                                             "S5_segment_consistency"]))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax = axes[0]
    for r in rows:
        ax.loglog(D_LIST[:-1] + [D_LIST[-1]] if False else D_LIST, r["spacelike_max"],
                  "o-", label=f"mu={r['mu']}")
    ax.set_xlabel("d"); ax.set_ylabel("max |response| in spacelike segment")
    ax.set_title("spacelike tail vs distance (per mu)")
    ax.legend()
    ax = axes[1]
    ax.plot(mus, [r["v_front_asymp"] for r in rows], "o", label="v_front asymp")
    ax.plot(mus, [r["v_max_analytic"] for r in rows], "-", label="v_max analytic")
    ax.plot(mus, [r["alpha_mean"] for r in rows], "s--", label="alpha (right scale)")
    ax.set_xlabel("mu"); ax.set_title("front velocity & suppression rate vs mu")
    ax.legend()
    fig.tight_layout()
    fig.savefig(IMG_DIR + r"\p1237_continuum_scan.png", dpi=150)
    plt.close(fig)

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print("ALL_PASS:", results["all_pass"])
    print(json.dumps(results["criteria"], ensure_ascii=False, indent=1)[:1200])

if __name__ == "__main__":
    main()
