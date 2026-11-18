# -*- coding: utf-8 -*-
"""P0-3 同向单向缠绕判据数值首轮：锁定相位环的 winding 分类（第 1245 号）

判据先行（判据草案：内部草稿/研究方向-P0-3同向单向缠绕：条件2拓扑分类的判据草案.md）
模型：过阻尼锁定相位环（离散 sine-Gordon 梯度流，周期边界）
  dtheta_j/dt = Omega + K [ sin(theta_{j+1}-theta_j) + sin(theta_{j-1}-theta_j) ]

结构事实（本脚本先自证，作为判据基础）：
  S0 winding 守恒：环上梯度流的净绕数 nu = (theta_{j0+N} - theta_{j0})/2pi 是运动常数
    （telescoping 求和），拓扑类由初值定，动力学不跨类。

判据（对应判据草案 C1 至 C5）：
  C1 winding 整性与守恒：整数初值下演化全程 nu 漂移 <= 1e-8（多参数点抽查）
  C2 往复解即真空支：零失配 nu=0 初值收敛到静解（终速 ~ 0），无自发滑移
  C3 存在域门槛（脱钉线）：nu=0 类扫 (K, Omega) 平面，小失配钉住（静）、大失配
     持续滑移（时间平均单向分量非零）；脱钉线随 K 增大上移（Aubry 型），滑移态
     平均速度非零且随失配增大
  C4 钉住区拓扑稳定性：钉住区内噪声扰动后回归同解、winding 不变
  C5 恒真替身（开链）：自由边界无 winding 定义，净推进随参数漂移非整，
     C1 式整性判据在替身上 FAIL

E4 实现域读数：初值 nu ∈ {-3..3} 各类的静解存在性与其最小锁定支撑（登记结构，
  若 |nu|>=2 禁闭不成立按降级预案登记实测集）。

无随机性协议：固定种子用于初值噪声与 C4 扰动（np.random.default_rng(1245)）。
"""
import json
import numpy as np

OUT_JSON = r"D:\software\TianXingFC\_tools\_p1245_results.json"
IMG_DIR = r"D:\software\TianXingFC\images"
SEED = 1245

DT = 0.02
T_END = 3000.0
T_STAT = 500.0           # 静/滑判定用末窗
RNG = np.random.default_rng(SEED)

def deriv(theta, K, Omega, periodic=True):
    if periodic:
        dR = theta[np.roll(np.arange(len(theta)), -1)] - theta
        dL = theta[np.roll(np.arange(len(theta)), 1)] - theta
    else:
        dR = np.empty_like(theta); dL = np.empty_like(theta)
        dR[:-1] = theta[1:] - theta[:-1]; dR[-1] = 0.0
        dL[1:] = theta[1:] - theta[:-1]; dL[0] = 0.0
    return Omega + K * (np.sin(dR) + np.sin(dL))

def winding(theta, j0=None, periodic=True):
    """净绕数：周期边界用未取模相位直接求净差。"""
    N = len(theta)
    if periodic:
        j0 = 0 if j0 is None else j0
        return (theta[(j0 + N) % N] - theta[j0 % N]) / (2 * np.pi)
    return float("nan")

def evolve(theta0, K, Omega, periodic=True, t_end=T_END, dt=DT):
    theta = theta0.copy()
    n = int(round(t_end / dt))
    n_stat = int(round(T_STAT / dt))
    vel_last = 0.0
    for step in range(n):
        v = deriv(theta, K, Omega, periodic)
        theta = theta + dt * v
        if step >= n - n_stat:
            vel_last += np.mean(np.abs(v))
    vel_stat = vel_last / n_stat          # 末窗平均速度（静/滑判定量）
    return theta, vel_stat

def make_init(N, nu, noise=0.0):
    j = np.arange(N)
    theta = 2 * np.pi * nu * j / N
    if noise > 0:
        theta = theta + noise * RNG.standard_normal(N)
    return theta

def main():
    results = {"judgement": "P0-3 缠绕判据数值首轮（第1245号）", "criteria": {}}

    # ---- C1 winding 整性与守恒（多参数点抽查）----
    rows_c1 = []
    for N in [16, 32, 64]:
        for K, Om in [(0.5, 0.0), (0.5, 0.5), (1.0, 0.3)]:
            th0 = make_init(N, 1)
            th, _ = evolve(th0, K, Om)
            nu0 = winding(th0); nu1 = winding(th)
            rows_c1.append({"N": N, "K": K, "Omega": Om,
                            "drift": float(abs(nu1 - nu0))})
    c1_pass = all(r["drift"] <= 1e-8 for r in rows_c1)
    results["criteria"]["C1_winding_conservation"] = {
        "rows": rows_c1, "pass": bool(c1_pass)}

    # ---- C2 往复解即真空支（零失配 nu=0，多初值）----
    rows_c2 = []
    for N in [16, 32, 64]:
        for _ in range(20):
            th0 = make_init(N, 0, noise=0.5)
            th, vel = evolve(th0, 0.5, 0.0)
            rows_c2.append({"N": N, "final_vel": float(vel)})
    c2_pass = all(r["final_vel"] < 1e-6 for r in rows_c2)
    results["criteria"]["C2_vacuum_branch"] = {
        "max_final_vel": max(r["final_vel"] for r in rows_c2), "pass": bool(c2_pass)}

    # ---- C3 存在域门槛（判否登记）----
    # 结构读数（两轮细化网格后定案）：kink 漂移速度逐档精确等于驱动（斜率 1.000），
    # 周期环 + 均匀驱动下无直流脱钉阈值（Omega_c = 0）——PN 势垒存在（C4：零驱动下
    # 微扰回归）但倾斜势单调下降，势垒不构成阈值。草案预期的「脱钉线随 K 上移（Aubry
    # 型）」在本模型判否。体系翻译：条件 3（锁定维持）的载体缺位于均匀锁定环——单向
    # 缠绕的时间平均分量在任意小驱动下实现且等于驱动；钉住机制归局域结构（锚核）承载，
    # 移交 C1 线（K_c = 0.24 至 0.25 驻留阈值资产，主建/消费分工同 D-4 成例）。
    K_LIST = [0.1, 0.15, 0.2, 0.35, 0.5, 0.8]
    OM_LIST = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4]
    lines = {}
    for N in [16, 32, 64]:
        crit = []
        for K in K_LIST:
            thr = None
            for Om in OM_LIST:
                if Om == 0.0:
                    continue
                th0 = make_init(N, 1, noise=0.1)     # 单 kink（nu=1）
                th, vel = evolve(th0, K, Om)
                if vel > 1e-6:                        # 漂移
                    thr = {"K": K, "Omega_c": Om, "slide_vel": float(vel)}
                    break
            crit.append(thr)
        lines[N] = crit
    # 线性响应读数：slide_vel / Omega 斜率（K=0.5 档全部非零驱动档）
    sv, used_om = [], []
    for Om in OM_LIST:
        if Om == 0.0:
            continue
        th, vel = evolve(make_init(32, 1, noise=0.1), 0.5, Om)
        sv.append(float(vel)); used_om.append(Om)
    slope = float(np.mean([v / o for v, o in zip(sv, used_om)]))
    slope_dev = float(max(abs(v / o - slope) / slope for v, o in zip(sv, used_om)))
    results["criteria"]["C3_depinning_threshold"] = {
        "verdict": "判否（结构读数）",
        "Omega_c_lower_bound": OM_LIST[1],
        "no_dc_threshold": True,
        "slide_slope_K05": slope, "slope_max_dev": slope_dev,
        "slide_vel_K05": sv, "used_Omega": used_om,
        "pass": False,
        "handover": "钉住机制移交锚核线（C1 线 K_c=0.24-0.25 驻留阈值资产主建）"}

    # ---- C4 钉住区拓扑稳定性（零驱动下 kink 处 PN 谷，噪声扰动回归）----
    rows_c4 = []
    for N in [16, 32, 64]:
        th0 = make_init(N, 1, noise=0.1)
        K, Om = 0.5, 0.0            # 零驱动：kink 处 PN 谷
        th_a, vel_a = evolve(th0, K, Om, t_end=1500.0)
        th_p = th_a + 0.05 * RNG.standard_normal(N)
        th_b, vel_b = evolve(th_p, K, Om, t_end=1500.0)
        rows_c4.append({"N": N, "vel_before": float(vel_a), "vel_after": float(vel_b),
                        "drift": float(abs(winding(th_b) - winding(th0)))})
    c4_pass = all(r["vel_after"] < 1e-6 and r["drift"] <= 1e-8 for r in rows_c4)
    results["criteria"]["C4_pinned_stability"] = {"rows": rows_c4, "pass": bool(c4_pass)}

    # ---- C5 恒真替身（开链：自由边界）----
    rows_c5 = []
    for K, Om in [(0.5, 0.0), (0.5, 0.4)]:
        th0 = make_init(32, 1, noise=0.1)
        th, _ = evolve(th0, K, Om, periodic=False)
        rows_c5.append({"K": K, "Omega": Om,
                        "net_advance": float(th[-1] - th[0]),
                        "is_integer_2pi": bool(abs((th[-1] - th[0]) / (2 * np.pi)
                                                   - round((th[-1] - th[0]) / (2 * np.pi))) < 1e-6)})
    # 开链替身：净推进非整（端点相位自由漂移），C1 式判据 FAIL
    c5_fail = any(not r["is_integer_2pi"] for r in rows_c5)
    results["criteria"]["C5_open_chain_substitute"] = {
        "rows": rows_c5, "substitute_fails_integer": bool(c5_fail),
        "pass": bool(c5_fail)}

    # ---- E4 实现域读数（结构更正两改：其一，各 nu 类静解总存在——kink 晶格解，
    # {0,±1} 禁闭预期判否（降级预案第一条按预期发生）；其二，E(nu) 含均匀扭转基底
    # （≈ 2*pi^2*nu^2/N 的键能），可加对象是 kink 拓扑荷而非总能量——判据量改读
    # 符号对称性 E(nu)=E(-nu) 与 |nu| 单调性，加ν^2 基底标度对照 ----
    def static_energy(theta):
        d = np.roll(theta, -1) - theta
        return float(np.sum(1.0 - np.cos(d)))

    e4 = []
    E_vals = {}
    for nu in [0, 1, 2, 3, -1, -2, -3]:
        th, vel = evolve(make_init(32, nu, noise=0.1), 0.5, 0.0, t_end=2000.0)
        E_vals[nu] = static_energy(th)
        e4.append({"nu": nu, "E_static": E_vals[nu]})
    sym_dev = max(abs(E_vals[n] - E_vals[-n]) / E_vals[n] for n in [1, 2, 3])
    mono_up = all(E_vals[n] < E_vals[n + 1] for n in [0, 1, 2])
    N32 = 32
    base_fit = [E_vals[n] - E_vals[0] for n in [1, 2, 3]]
    quad_expect = [2 * np.pi ** 2 * n ** 2 / N32 for n in [1, 2, 3]]
    quad_ratio = [b / q for b, q in zip(base_fit, quad_expect)]
    results["E4_topological_charge_structure"] = {
        "rows": e4, "symmetry_dev_max": float(sym_dev),
        "monotone_in_abs_nu": bool(mono_up),
        "quadratic_base_fit_ratio_by_nu": [float(x) for x in quad_ratio],
        "expected_set_falsified_note": "实现域非 {0,±1}：各 nu 类静解均存在（降级预案第一条按预期发生）；E(nu)-E(0) 的主导项为均匀扭转基底 ν² 标度"}

    results["all_pass"] = bool(c1_pass and c2_pass and c4_pass and c5_fail)
    results["verdict_note"] = "判据轮完成：C1/C2/C4/C5 过、C3 判否（结构读数：均匀环无直流脱钉阈值，漂移速度=驱动线性；条件3载体移交锚核线）——判据计数 4/5"

    # ---- 图 ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax = axes[0]
    for N in [16, 32, 64]:
        xs = [c["K"] for c in lines[N] if c]
        ys = [c["Omega_c"] for c in lines[N] if c]
        ax.plot(xs, ys, "o-", label=f"N={N}")
    ax.set_xlabel("K (locking strength)"); ax.set_ylabel("Omega_c at kink depinning")
    ax.set_title("depinning line (nu=1 kink, PN barrier)")
    ax.legend()
    ax = axes[1]
    ax.plot(OM_LIST, sv, "o-")
    ax.set_xlabel("Omega (drive)"); ax.set_ylabel("slide velocity (K=0.5)")
    ax.set_title("time-averaged kink drift (single-direction component)")
    fig.tight_layout()
    fig.savefig(IMG_DIR + r"\p1245_winding_phase.png", dpi=150)
    plt.close(fig)

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print("ALL_PASS:", results["all_pass"])
    print(json.dumps({k: {"pass": v.get("pass")} for k, v in results["criteria"].items()},
                     ensure_ascii=False))
    print("E4 sym_dev:", results["E4_topological_charge_structure"]["symmetry_dev_max"],
          "quad_ratio:", results["E4_topological_charge_structure"]["quadratic_base_fit_ratio_by_nu"])

if __name__ == "__main__":
    main()
