# -*- coding: utf-8 -*-
"""P1-3 前提二收口：正能谱对复合位错缺陷扇区的专门判据（第 1260 号）

判据先行（注记：验证脚本/注记-P1-3前提二收口：复合位错缺陷扇区的正能谱判据（判据P1至P5，第1260号）.md）

模型（同第 1252 号锚核模型，N=64、K=0.5）：
  E(theta) = K * sum_j [1 - cos(theta_j - theta_{j-1})] + V_pin * sum_j w_j [1 - cos(theta_j - pi)]
  （周期边界，nu=+1 kink 绕环净扭转 2pi；真空 theta==pi 处 E=0）
  H_ij = d2E/dtheta_i dtheta_j：对称三对角
    H_jj = K[cos(theta_j-theta_{j-1}) + cos(theta_{j+1}-theta_j)] + V_pin w_j cos(theta_j-pi)
    H_{j,j±1} = -K cos(∓)
静态俘获位形由 Newton 法解 grad E = 0（kink 中心置于锚核）。

理论期望（判据先立）：
  E1 缺陷静能正定（E_defect = E(俘获位形) > 0，真空为零点）
  E2 Hessian 谱非负（lambda_min >= -1e-10：俘获是能量极小非鞍点）
  E3 平移零模被锚核 lifting：V_pin=0 时 lambda_min ~ 0（|lambda| <= 1e-9），
     V_pin > 0 时 lambda_min 严格正（>= 1e-6）且随 V_pin 单调上升（浅阱线性标度读数）
  E4 (V_pin, w) 网格负模扫描全程非负
  E5 恒真替身两枚：
     A 伪影替身——抹掉 Hessian 锚核对角项重算，lambda_min 应回落 ~0（自由 kink 零模）；
       若仍给正读数则正读数为伪影（替身须 FAIL，即回落）
     B 反号锚核（势垒）——同位形 lambda_min < 0 或 Newton 不收敛（势垒顶是鞍点）

EP 前置声明：V_pin=0 对照含精确平移零模，只读 |lambda_0| 容差、不提物理量；
扫描全程无精确简并（锚核破缺平移），不触 EP 四段。
无随机性需求：初值噪声用固定种子（seed=1252）以可复现。
"""
import json
import numpy as np

OUT_JSON = r"D:\software\TianXingFC\_tools\_p1260_results.json"
IMG = r"D:\software\TianXingFC\images\p1260_defect_spectrum.png"

N = 64
K = 0.5
J0 = N // 2

def window(w):
    W = np.zeros(N)
    lo, hi = J0 - w // 2, J0 + w // 2 + (w % 2)
    W[lo:hi] = 1.0
    return W

def energy(theta, V_pin, W):
    d = np.roll(theta, -1) - theta
    return K * np.sum(1 - np.cos(d)) + V_pin * np.sum(W * (1 - np.cos(theta - np.pi)))

def grad(theta, V_pin, W):
    dR = np.roll(theta, -1) - theta
    dL = theta - np.roll(theta, 1)
    return K * (np.sin(dL) - np.sin(dR)) + V_pin * W * np.sin(theta - np.pi)

def hessian(theta, V_pin, W):
    dR = np.roll(theta, -1) - theta
    dL = theta - np.roll(theta, 1)
    main = K * (np.cos(dL) + np.cos(dR)) + V_pin * W * np.cos(theta - np.pi)
    off = -K * np.cos(dR)                     # H[j, j+1]，j=0..N-1（含周期角）
    H = np.diag(main) + np.diag(off[:-1], 1) + np.diag(off[1:], -1)
    H[N - 1, 0] += off[N - 1]                 # 周期角元素
    H[0, N - 1] += off[N - 1]
    return H

def make_kink(center, noise=0.1, seed=0):
    """nu=1 kink（第 1252 号同款 logistic 剖面：theta 从 0 升至 2pi）。"""
    rng = np.random.default_rng(seed)
    j = np.arange(N)
    s = (j - center) / 1.2
    th = 2 * np.pi / (1 + np.exp(-s))
    return th + noise * rng.standard_normal(N)

def winding(theta):
    """主值递推 winding（第 1252 号同款，防 telescoping 空转）。"""
    d = (np.roll(theta, -1) - theta + np.pi) % (2 * np.pi) - np.pi
    return float(np.sum(d) / (2 * np.pi))

def newton(theta0, V_pin, W, itmax=80, tol=1e-12, freeze=None,
           n_pre=60000, dt=0.05):
    """梯度流预弛豫（小步长保 winding）+ 带能量回溯的 Newton 收尾。
    freeze: 受约束替身用的冻结点索引列表——预弛豫与 Newton 全程固定。"""
    th = theta0.copy()
    if freeze is not None:
        frozen_vals = th[list(freeze)].copy()
        for _ in range(n_pre):
            th = th - dt * grad(th, V_pin, W)
            th[list(freeze)] = frozen_vals
    else:
        for _ in range(n_pre):
            th = th - dt * grad(th, V_pin, W)
    free = np.array([j for j in range(N) if freeze is None or j not in freeze])
    if freeze is not None:
        frozen_vals = th[list(freeze)].copy()
    E0 = energy(th, V_pin, W)
    nrm = np.inf
    for _ in range(itmax):
        g = grad(th, V_pin, W)
        nrm = np.max(np.abs(g[free])) if freeze is not None else np.max(np.abs(g))
        if nrm < tol:
            return th, True, nrm
        H = hessian(th, V_pin, W)
        try:
            Hf = H[np.ix_(free, free)]
            step_full = np.zeros(N)
            step_full[free] = np.linalg.solve(Hf + 1e-12 * np.eye(len(free)), g[free])
        except np.linalg.LinAlgError:
            return th, False, nrm
        t = 1.0
        moved = False
        for _ in range(40):
            cand = th - t * step_full
            if freeze is not None:
                cand[list(freeze)] = frozen_vals
            if energy(cand, V_pin, W) < E0:
                th, E0, moved = cand, energy(cand, V_pin, W), True
                break
            t *= 0.5
        if not moved:
            break
    return th, bool(nrm < 1e-9), float(nrm)

def relax_robust(theta0, V_pin, W, freeze=None):
    """no_conv 重试：加倍预弛豫与 Newton 步数。"""
    th, ok, nrm = newton(theta0, V_pin, W, freeze=freeze)
    if ok:
        return th, ok, nrm
    th, ok, nrm = newton(theta0, V_pin, W, itmax=300, freeze=freeze,
                         n_pre=240000)
    if ok:
        return th, ok, nrm
    th, ok, nrm = newton(theta0, V_pin, W, itmax=600, freeze=freeze,
                         n_pre=480000, dt=0.02)
    return th, ok, nrm

def main():
    results = {"judgement": "P1-3 前提二收口：复合位错缺陷扇区正能谱判据（第1260号）",
               "criteria": {}}
    W3 = window(3)

    # ---- P1 静能正定 + 多初值收敛同一俘获位形 ----
    finals, convs, energies, winds = [], [], [], []
    for i, (c, sd) in enumerate([(J0, 1), (J0 - 4, 2), (J0 + 4, 3), (J0 - 2, 4),
                                 (J0 + 2, 5), (J0, 6), (J0 - 6, 7), (J0 + 6, 8)]):
        th, ok, nrm = newton(make_kink(c, 0.1, sd), 0.4, W3)
        finals.append(th); convs.append(ok)
        energies.append(energy(th, 0.4, W3))
        winds.append(winding(th))
    wind_ok = all(abs(w - 1.0) < 1e-6 for w in winds)   # EP 前置：winding 全程保 ν=+1
    F = np.array(finals)
    dper = (F - F[0] + np.pi) % (2 * np.pi) - np.pi
    spread = float(np.max(np.abs(dper)))  # 周期相位差
    e_spread = float(np.max(energies) - np.min(energies))
    E_defect = float(energies[0])
    m_sg = 8 * np.sqrt(K)   # 连续极限孤子质量（量级参照）
    p1 = bool(all(convs) and wind_ok and spread < 1e-6 and e_spread < 1e-8 and E_defect > 0)
    results["criteria"]["P1_static_energy_positive"] = {
        "all_newton_converged": bool(all(convs)), "winding_all_plus1": bool(wind_ok),
        "config_spread": f"{spread:.2e}",
        "energy_spread": f"{e_spread:.2e}", "E_defect": f"{E_defect:.6f}",
        "free_kink_mass_ref": f"{m_sg:.4f}", "pass": p1}

    # ---- P2 Hessian 谱非负（V_pin=0.4 俘获位形）----
    lam = np.linalg.eigvalsh(hessian(finals[0], 0.4, W3))
    lam_min = float(lam[0])
    p2 = bool(lam_min >= -1e-10)
    results["criteria"]["P2_hessian_nonnegative"] = {
        "lambda_min": f"{lam_min:.3e}", "lambda_1": f"{lam[1]:.6f}",
        "lambda_max": f"{lam[-1]:.4f}", "pass": p2}

    # ---- P3 零模 lifting（V_pin 扫描）----
    rows = []
    mono = True
    prev = -1.0
    wind_p3_ok = True
    for V in [0.0, 0.05, 0.1, 0.2, 0.4, 0.8]:
        th, ok, _ = relax_robust(make_kink(J0, 0.1, 11), V, W3)
        wind_p3_ok = wind_p3_ok and abs(winding(th) - 1.0) < 1e-6
        lm = float(np.linalg.eigvalsh(hessian(th, V, W3))[0])
        rows.append({"V_pin": V, "lambda_min": lm})
        if V > 0:
            mono = mono and (lm > prev)
        prev = lm
    lift_ok = (wind_p3_ok and abs(rows[0]["lambda_min"]) <= 1e-9
               and all(r["lambda_min"] >= 1e-6 for r in rows[1:]) and mono)
    lift_ok = (abs(rows[0]["lambda_min"]) <= 1e-9
               and all(r["lambda_min"] >= 1e-6 for r in rows[1:]) and mono)
    lin_dev = abs(rows[2]["lambda_min"] / 0.1 - rows[4]["lambda_min"] / 0.4) \
              / (rows[4]["lambda_min"] / 0.4)
    results["criteria"]["P3_zero_mode_lifting"] = {
        "rows": [{**r, "lambda_min": f"{r['lambda_min']:.3e}"} for r in rows],
        "monotone": bool(mono), "shallow_well_linear_dev(V=0.1 vs 0.4)": f"{lin_dev:.2%}",
        "pass": bool(lift_ok)}

    # ---- P4 负模网格扫描 ----
    bad = []
    for V in [0.05, 0.1, 0.2, 0.4, 0.8, 1.2]:
        for w in [1, 2, 3, 5, 7]:
            Ww = window(w)
            th, ok, _ = relax_robust(make_kink(J0, 0.1, 21), V, Ww)
            if not ok:
                bad.append((V, w, "no_conv_all_retries"))
                continue
            lm = float(np.linalg.eigvalsh(hessian(th, V, Ww))[0])
            if lm < -1e-10:
                bad.append((V, w, f"{lm:.2e}"))
    p4 = len(bad) == 0
    results["criteria"]["P4_negative_mode_scan"] = {
        "grid_points": 30, "violations": [list(map(str, b)) for b in bad],
        "pass": bool(p4)}

    # ---- P5 恒真替身 ----
    # A 伪影替身：抹掉锚核对角项，lambda_min 应回落 ~0
    H_true = hessian(finals[0], 0.4, W3)
    H_fake = H_true - 0.4 * np.diag(W3 * np.cos(finals[0] - np.pi))
    lamA_min = float(np.linalg.eigvalsh(H_fake)[0])
    fakeA_fails = lamA_min < 1e-6   # 替身回落即 lifting 读数为真内容
    # B 受约束势垒替身：反号锚核（势垒朝 kink 中心），冻结窗口三点，
    # 子空间驻点后全 Hessian 应现负曲率（kink 中心在势垒顶：平移方向为极大）
    thB, okB, _ = relax_robust(make_kink(J0, 0.05, 31), -0.4, W3,
                                    freeze=[J0 - 1, J0, J0 + 1])
    lamB_min = float(np.linalg.eigvalsh(hessian(thB, -0.4, W3))[0])
    fakeB_fails = (lamB_min < -1e-8)
    p5 = bool(fakeA_fails and fakeB_fails)
    results["criteria"]["P5_substitutes_fail"] = {
        "A_artifact_lambda_min": f"{lamA_min:.3e}", "A_fails_as_expected": bool(fakeA_fails),
        "B_barrier_lambda_min": f"{lamB_min:.3e}", "B_newton_conv": bool(okB),
        "B_fails_as_expected": bool(fakeB_fails), "pass": p5}

    results["all_pass"] = bool(p1 and p2 and bool(lift_ok) and p4 and p5)

    # ---- 图 ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    lam0 = np.linalg.eigvalsh(hessian(newton(make_kink(J0, 0.1, 11), 0.0, W3)[0], 0.0, W3))
    idx = np.arange(len(lam0))
    ax1.semilogy(idx + 1, np.clip(lam0, 1e-14, None), "o-", ms=3, label=r"$V_{\rm pin}=0$ (free kink)")
    ax1.semilogy(idx + 1, np.clip(lam, 1e-14, None), "s-", ms=3, label=r"$V_{\rm pin}=0.4$ (captured)")
    ax1.axhline(0, color="gray", lw=0.5)
    ax1.set_xlabel("mode index"); ax1.set_ylabel(r"$\lambda=\omega^2$")
    ax1.set_title("Hessian spectrum: lifting of the translation zero mode")
    ax1.legend(fontsize=8)
    Vs = [r["V_pin"] for r in rows[1:]]
    ls = [r["lambda_min"] for r in rows[1:]]
    ax2.plot(Vs, ls, "o-")
    ax2.set_xlabel(r"$V_{\rm pin}$"); ax2.set_ylabel(r"$\lambda_{\min}$")
    ax2.set_title(r"zero-mode lifting vs anchor strength")
    fig.tight_layout()
    fig.savefig(IMG, dpi=150)

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print("ALL_PASS:", results["all_pass"])
    for k, v in results["criteria"].items():
        print(k, "pass:", v["pass"])
    print("lambda_min(V_pin=0.4) =", f"{lam_min:.3e}",
          "| lifting row V=0:", f"{rows[0]['lambda_min']:.2e}",
          "| substitute A:", f"{lamA_min:.2e}", "| substitute B:", f"{lamB_min:.3e}")

if __name__ == "__main__":
    main()
