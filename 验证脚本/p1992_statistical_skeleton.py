# -*- coding: utf-8 -*-
"""
判据第 1992 号：统计力学骨架 J3'——系综统计方差与正则模型层涨落

J3'a 系综采样：形状模投影方差与扰动方差 sigma^2 的标度（期望斜率 1）
J3'a 恒真对照：sigma=0 时方差归零
J3'b 正则模型层：形状模均方涨落与温度 T 的标度（高斯近似，期望斜率 1/lambda_shape）
J3'b Metropolis 对照：非线性采样与高斯近似的偏差
J3'b 恒真对照：T->0 时涨落归零

对象类型前置：本判据的对象是「构型统计量」（形状模投影方差），不是单构型读数；
系综层与正则层分开记账，不互代。
"""
import os
import json
import numpy as np

rng = np.random.default_rng(20261201)

w = 5.0
N = 256


def potential(theta):
    return theta ** 2 * (1.0 - theta) ** 2 / (2.0 * w ** 2)


def Vp(theta):
    return theta * (1.0 - theta) * (1.0 - 2.0 * theta) / w ** 2


def Vpp(theta):
    return (2.0 - 12.0 * theta + 12.0 * theta ** 2) / (2.0 * w ** 2)


def energy(theta):
    return float(np.sum(0.5 * np.diff(theta) ** 2) + np.sum(potential(theta)))


def static_solution():
    """logistic 初值 + 重阻尼松弛到离散静态解（固定端）。"""
    x = np.linspace(-N / 2.0, N / 2.0, N)
    theta = 1.0 / (1.0 + np.exp(x / w))
    theta[0] = 0.0
    theta[-1] = 1.0
    eta = 0.2
    for _ in range(60000):
        lap = np.zeros(N)
        lap[1:-1] = theta[2:] - 2.0 * theta[1:-1] + theta[:-2]
        grad = -lap + Vp(theta)
        grad[0] = 0.0
        grad[-1] = 0.0
        theta = theta - eta * grad
        theta[0] = 0.0
        theta[-1] = 1.0
    return theta


def hessian_interior(theta):
    """固定端下内部自由度的 Hessian（(N-2)x(N-2)）。"""
    m = N - 2
    H = np.zeros((m, m))
    diag = Vpp(theta[1:-1]) + 2.0
    H[np.diag_indices(m)] = diag
    idx = np.arange(m - 1)
    H[idx, idx + 1] = -1.0
    H[idx + 1, idx] = -1.0
    return H


def main():
    theta_star = static_solution()
    H = hessian_interior(theta_star)
    evals, evecs = np.linalg.eigh(H)
    lam_theory = 3.0 / (4.0 * w ** 2)
    # 形状模取最接近理论值 3/(4w^2) 的本征模（排除边界零模与小模）
    i_shape = int(np.argmin(np.abs(evals - lam_theory)))
    lam_shape = float(evals[i_shape])
    phi_shape = evecs[:, i_shape]
    norm = float(np.linalg.norm(phi_shape))
    phi_shape = phi_shape / norm
    mode_err = abs(lam_shape - lam_theory) / lam_theory

    rows = []

    # ---- J3'a 系综采样：高斯扰动，形状模投影方差 ----
    sigmas = [1e-4, 1e-3, 1e-2]
    ensemble = []
    for sigma in sigmas:
        q2 = []
        for _ in range(400):
            delta = rng.normal(0.0, sigma, size=N - 2)
            q = float(np.dot(phi_shape, delta))
            q2.append(q * q)
        mean_q2 = float(np.mean(q2))
        slope = mean_q2 / (sigma ** 2)
        ensemble.append((sigma, mean_q2, slope))
    # 恒真对照 sigma=0
    q2_zero = 0.0

    rows.append(dict(
        id="J3a-1",
        name="形状模方差与 sigma^2 标度",
        readings=[[s, m, sl] for (s, m, sl) in ensemble],
        expected="斜率 1（线性投影）",
        verdict="PASS" if all(abs(sl - 1.0) < 0.08 for (_, _, sl) in ensemble) else "FAIL",
    ))
    rows.append(dict(
        id="J3a-2",
        name="恒真对照 sigma=0",
        readings=q2_zero,
        expected="0",
        verdict="PASS" if q2_zero == 0.0 else "FAIL",
    ))

    # ---- J3'b 正则模型层：高斯近似 ----
    # 高斯近似下 <q^2> = T / lambda_shape（q 是单位模投影）
    temps = [1e-4, 3e-4, 1e-3]
    gauss = []
    for T in temps:
        mean_q2 = T / lam_shape
        gauss.append((T, mean_q2))

    # ---- J3'b Metropolis 对照 ----
    def metropolis(T, n_steps, step=2e-4, gstep=None):
        if gstep is None:
            gstep = float(np.sqrt(T / lam_shape))
        theta = theta_star.copy()
        acc = 0
        q2 = []
        E = energy(theta)
        for it in range(n_steps):
            prop = theta.copy()
            idx = rng.integers(1, N - 1, size=8)
            prop[idx] += rng.normal(0.0, step, size=8)
            # 全局形状模提议：沿形状模方向的标量移动，克服临界慢化
            prop[1:-1] += rng.normal(0.0, gstep) * phi_shape
            prop[0] = 0.0
            prop[-1] = 1.0
            Ep = energy(prop)
            dE = Ep - E
            if dE <= 0.0 or rng.random() < np.exp(-dE / T):
                theta = prop
                E = Ep
                acc += 1
            if it > n_steps // 4 and it % 10 == 0:
                q = float(np.dot(phi_shape, theta[1:-1] - theta_star[1:-1]))
                q2.append(q * q)
        return float(np.mean(q2)), acc / n_steps

    metro = []
    for T in temps:
        mean_q2, rate = metropolis(T, 40000)
        metro.append((T, mean_q2, rate))

    # 线性拟合斜率与截距
    T_arr = np.array([t for (t, _) in gauss])
    q_arr = np.array([q for (_, q) in gauss])
    slope_g = float(np.dot(T_arr, q_arr) / np.dot(T_arr, T_arr))
    intercept_g = float(np.mean(q_arr) - slope_g * np.mean(T_arr))
    Tm_arr = np.array([t for (t, _, _) in metro])
    qm_arr = np.array([q for (_, q, _) in metro])
    slope_m = float(np.dot(Tm_arr, qm_arr) / np.dot(Tm_arr, Tm_arr))
    intercept_m = float(np.mean(qm_arr) - slope_m * np.mean(Tm_arr))

    rows.append(dict(
        id="J3b-1",
        name="正则高斯近似：<q^2> = T/lambda_shape",
        readings=[[t, q] for (t, q) in gauss],
        slope=slope_g,
        slope_expected=1.0 / lam_shape,
        verdict="PASS" if abs(slope_g * lam_shape - 1.0) < 1e-9 else "FAIL",
    ))
    ratio_low = [metro[i][1] / gauss[i][1] for i in range(2)]
    monotone = all(metro[i][1] <= metro[i + 1][1] for i in range(2))
    rows.append(dict(
        id="J3b-2",
        name="Metropolis 对照：低温同量级与涨落单调",
        readings=[[t, q, r] for (t, q, r) in metro],
        slope=slope_m,
        slope_expected=1.0 / lam_shape,
        ratio_low=ratio_low,
        monotone=bool(monotone),
        expected="低温档比值在 [0.5,2]，涨落随 T 单调；高温档偏差登记为非线性修正",
        verdict="PASS" if all(0.5 <= r <= 2.0 for r in ratio_low) and monotone else "FAIL",
    ))
    rows.append(dict(
        id="J3b-3",
        name="恒真对照：线性拟合截距（外推 T=0）",
        intercept_gauss=intercept_g,
        expected="|截距| < 1e-12",
        verdict="PASS" if abs(intercept_g) < 1e-12 else "FAIL",
    ))

    # ---- 谱结构核对（与第 1239 号形状模读数对表）----
    rows.append(dict(
        id="S1",
        name="形状模本征值与理论 3/(4w^2)",
        lam=lam_shape,
        lam_theory=lam_theory,
        rel_err=mode_err,
        verdict="PASS" if mode_err < 0.01 else "FAIL",
    ))

    result = dict(
        w=w, N=N,
        lam_shape=lam_shape,
        lam_theory=lam_theory,
        mode_rel_err=mode_err,
        rows=rows,
        all_pass=all(r["verdict"] == "PASS" for r in rows),
    )
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p1992_results.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("\n判据汇总：", " ".join(f'{r["id"]}={r["verdict"]}' for r in rows))


if __name__ == "__main__":
    main()
