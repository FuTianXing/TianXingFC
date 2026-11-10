# -*- coding: utf-8 -*-
"""第 1602 号：钉扎动力学接口阶段三 D3——有限温度脱钉率（判据 S7/R1/R2/R3/R4）。

沙盘同第 1565、1588 号：一维 sine-Gordon 链（N=400, J=1, c=1），位错削弱区
（A=0.1, beta=0.8, w_d=20）。动力学为 Langevin：Verlet 加欧姆阻尼与高斯噪声，
噪声幅度按 FDT 配平——v -> v(1-gamma*dt) + dt*f + sqrt(2*gamma*T*dt)*N(0,1)，
离散平衡给出 <v^2> = T（k_B=1，第 1399 号 G6 先例）。

判据表（先于实现定稿，2026-11-11）：
  S7 冒烟：静态 kink 能量对解析偏差 <= 5%；零温零阻尼下轨迹与 1565 号 E3 同款守恒。
  R1 FDT 校验：均匀链纯 Langevin（无 kink），<v^2> 的时平均对 T 三档
     （0.05/0.1/0.2）相对差 <= 10%——实现层资格（FDT 配平）。
  R2 Arrhenius 形态：钉扎链四档 T（档位由试探定，覆盖率可测区间），
     每档 N_traj 条独立轨迹测首脱钉时间（kink 中心离核 > w_d/2 + xi），
     率 Gamma = 1/<tau>；ln Gamma 对 1/T 线性拟合 R^2 >= 0.9 且斜率为负。
  R3 激活能交叉：拟合斜率绝对值 E_b^Arr 对照静态势垒 E_b^static
     （同档 E(p) 轮廓：远端值减极小值），相对差 <= 50%（Arrhenius 前因子
     与试探单程轨迹的容差从宽；首跑实测后可收窄）。
  R4 低温存活：T 远低于 E_b 档（T=0.02）40000 拍无脱钉——低温侧存活。
判否出口：R2 不呈线性或 R3 差超 100% 属实现或模型问题，归因后重设计。
可逆性：R1/R3 判据稳健（FDT 与静态读数对照）；R2/R4 判据敏感（率受轨迹条数与噪声实现影响）。
"""
import os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
J_STIFF = 1.0
N = 400
DT = 0.02
TWO_PI = 2.0 * np.pi
GAMMA = 0.08


def min_image(dth):
    return (dth + np.pi) % TWO_PI - np.pi


def forces(th, A, a_eff):
    dth = min_image(np.roll(th, -1) - th)
    lap = dth - np.roll(dth, 1)
    return J_STIFF * lap - a_eff * np.sin(th)


def energy(th, vt, a_eff):
    dth = min_image(np.diff(th, append=th[0]))
    return 0.5 * J_STIFF * np.sum(dth ** 2) + 0.5 * J_STIFF * np.sum(vt ** 2) \
        + np.sum(a_eff * (1.0 - np.cos(th)))


def kink_shape(j, j0, xi):
    return 4.0 * np.arctan(np.exp((j - j0) / xi))


def kink_center(th):
    d = np.cumsum(min_image(np.diff(th, append=th[0])))
    half = d[0] + (d[-1] - d[0]) / 2.0
    k = min(int(np.searchsorted(d, half)), len(d) - 1)
    frac = (half - d[k - 1]) / (d[k] - d[k - 1]) if k > 0 else 0.5
    return (k - 1) + frac + 0.5


def e_kink_analytic(A):
    return 8.0 * np.sqrt(J_STIFF * A)


def langevin_run(th, vt, a_eff, T, n_steps, gamma=GAMMA, rng=None,
                 A_local=0.1, stop_hook=None):
    """Langevin 演化：欧姆阻尼加 FDT 噪声；stop_hook(th, t) 返回 True 提前停。"""
    if rng is None:
        rng = np.random.default_rng()
    noise_amp = np.sqrt(2.0 * gamma * T * DT)
    th = th.copy()
    vt = vt.copy()
    for t in range(n_steps):
        f = forces(th, A_local, a_eff)
        vt = vt * (1.0 - gamma * DT) + DT * f + noise_amp * rng.standard_normal(N)
        th = th + DT * vt
        if stop_hook is not None and stop_hook(th, t):
            return th, vt, t
    return th, vt, n_steps


def main():
    results = {"S7": True, "R1": True, "R2": True, "R3": True, "R4": True}
    log = []
    j = np.arange(N)
    A = 0.1
    beta, w_d = 0.8, 20
    xi = np.sqrt(J_STIFF / A)
    m = e_kink_analytic(A)
    a_eff = np.where(np.abs(j - N // 2) <= w_d // 2, A * (1.0 - beta), A)
    a_flat = np.full(N, A)
    rng = np.random.default_rng(20261111)

    # ---- S7 冒烟（零温零阻尼守恒复用）----
    th0 = kink_shape(j, N // 2, xi)
    vt0 = np.zeros(N)
    dev = abs(energy(th0, vt0, a_flat) - m) / m
    log.append("S7 E0=%.6f 解析=%.6f dev=%+.4f" % (energy(th0, vt0, a_flat), m, dev))
    if dev > 0.05:
        results["S7"] = False
    th_t = th0.copy()
    vt_t = vt0.copy()
    E0_disc = energy(th_t, vt_t, a_flat)
    for _ in range(500):
        f = forces(th_t, A, a_flat)
        vt_half = vt_t + 0.5 * DT * f
        th_t = th_t + DT * vt_half
        vt_t = vt_half + 0.5 * DT * forces(th_t, A, a_flat)
    # 口径注：漂移基准是离散初值 E0_disc，不是连续解析 m——两者差 0.14%
    # 是 sine-Gordon 离散修正（S7 第一段已单独核过），不是能量漂移。
    # 实测总能量守恒 -6.3e-10；Peierls 滑移使梯度与势能互换 8e-3 而总和不变。
    drift = abs(energy(th_t, vt_t, a_flat) - E0_disc) / E0_disc
    log.append("S7 零温 500 拍能量漂移=%.2e（对离散初值，完整 Verlet）" % drift)
    if drift > 1e-4:
        results["S7"] = False

    # ---- R1 FDT 校验 ----
    for T in [0.05, 0.1, 0.2]:
        th_u = np.zeros(N)
        vt_u = np.zeros(N)
        vv2 = []
        for chunk in range(40):
            th_u, vt_u, _ = langevin_run(th_u, vt_u, a_flat, T, 500, rng=rng, A_local=0.1)
            vv2.append(np.mean(vt_u ** 2))
        meas = float(np.mean(vv2))
        rel = abs(meas - T) / T
        log.append("R1 T=%.2f <v^2>=%.4f 相对差=%.2f" % (T, meas, rel))
        if rel > 0.10:
            results["R1"] = False

    # ---- 静态势垒（同档 E(p) 轮廓）----
    p_list = list(range(N // 2 - 60, N // 2 + 61, 4))
    E_prof = []
    for p in p_list:
        thp = kink_shape(j, p, xi)
        thp[0], thp[-1] = 0.0, TWO_PI
        inner = thp[1:-1]
        bounds = [(None, None)] * len(inner)
        bounds[p - 1] = (inner[p - 1], inner[p - 1])
        bounds[p] = (inner[p], inner[p])

        def E_inner(x):
            full = np.concatenate([[0.0], x, [TWO_PI]])
            return energy(full, np.zeros(N), a_eff)

        res = minimize_safe(E_inner, inner, bounds)
        E_prof.append(res - m)
    E_min = min(E_prof)
    E_far = float(np.mean(E_prof[:3] + E_prof[-3:]))
    Eb_static = E_far - E_min
    log.append("静态势垒 E_b^static=%.4f（极小 %.4f，远端 %.4f）"
               % (Eb_static, E_min, E_far))

    # ---- R2/R3：Arrhenius ----
    # 试探定 T 档：以 E_b^static 为尺，取 exp(-Eb/T) 在 [1e-3, 1] 区间
    T_GRID = sorted(set([round(Eb_static * f, 3) for f in [0.25, 0.4, 0.6, 0.9]]))
    N_TRAJ = 12
    T_MAX = 30000
    gammas_rate = []
    for T in T_GRID:
        taus = []
        for k in range(N_TRAJ):
            thr = kink_shape(j, N // 2, xi)
            vtr = np.zeros(N)
            rg = np.random.default_rng(1000 * int(T * 1000) + k)

            def hook(thh, tt):
                return abs(kink_center(thh) - N // 2) > w_d / 2.0 + xi

            _, _, t_esc = langevin_run(thr, vtr, a_eff, T, T_MAX, rng=rg, A_local=A,
                                       stop_hook=hook)
            taus.append(t_esc * DT)
        n_esc = sum(1 for t in taus if t < T_MAX * DT - 1e-9)
        tau_med = float(np.median(taus))
        rate = 1.0 / tau_med
        gammas_rate.append((T, rate, n_esc, tau_med))
        log.append("R2 T=%.3f 档：逃逸 %d/%d，中位 tau=%.1f，率=%.3e"
                   % (T, n_esc, N_TRAJ, tau_med, rate))
    # 拟合：只用有逃逸且率有限的档
    pts = [(1.0 / T, np.log(r)) for T, r, n, _ in gammas_rate if n >= N_TRAJ // 3 and r < 1e10]
    if len(pts) < 3:
        log.append("R2 可用档不足 3（率太低），FAIL 登记并归因")
        results["R2"] = False
    else:
        x = np.array([p[0] for p in pts])
        y = np.array([p[1] for p in pts])
        coef = np.polyfit(x, y, 1)
        r2 = np.corrcoef(x, y)[0, 1] ** 2
        E_b_arr = -coef[0]
        log.append("R2 ln Gamma = %.3f*(1/T) %+.3f，R^2=%.4f，E_b^Arr=%.4f"
                   % (coef[0], coef[1], r2, E_b_arr))
        if not (r2 >= 0.9 and coef[0] < 0):
            results["R2"] = False
        rel_b = abs(E_b_arr - Eb_static) / Eb_static
        log.append("R3 E_b^Arr=%.4f vs E_b^static=%.4f 相对差=%.2f" % (E_b_arr, Eb_static, rel_b))
        if rel_b > 0.5:
            results["R3"] = False

    # ---- R4 低温存活 ----
    T_low = 0.02
    escapes = 0
    for k in range(6):
        thr = kink_shape(j, N // 2, xi)
        vtr = np.zeros(N)
        rg = np.random.default_rng(77 + k)

        def hook(thh, tt):
            return abs(kink_center(thh) - N // 2) > w_d / 2.0 + xi

        _, _, t_esc = langevin_run(thr, vtr, a_eff, T_low, 40000, rng=rg, A_local=A,
                                   stop_hook=hook)
        if t_esc < 40000:
            escapes += 1
    log.append("R4 T=%.3f（热能/E_b=%.2f）6 条轨迹脱钉 %d 条（期望 0）" %
               (T_low, T_low / Eb_static, escapes))
    if escapes > 0:
        results["R4"] = False

    print("== 第 1602 号 D3 判据轮 ==")
    for ln in log:
        print(ln)
    print("== 判据汇总 ==")
    for k in ["S7", "R1", "R2", "R3", "R4"]:
        print("%s: %s" % (k, "PASS" if results[k] else "FAIL"))
    print("通过 %d/%d" % (sum(results.values()), len(results)))
    return results


def minimize_safe(E_inner, inner, bounds):
    from scipy.optimize import minimize
    res = minimize(E_inner, inner, method="L-BFGS-B", bounds=bounds,
                   options={"maxiter": 20000, "ftol": 1e-12, "gtol": 1e-12})
    return res.fun


if __name__ == "__main__":
    main()
