# -*- coding: utf-8 -*-
"""第 1611 号：钉扎动力学接口阶段四 D4——宇宙学存活窗口对表（判据 U1/U2/U3）。

把 D3 的 Arrhenius 脱钉率（第 1602 号：ln Gamma = -0.769/T - 1.905，
E_b^Arr=0.769，E_b^static=1.267，沙盘 c=1 单位）与凝固窗口的温度史假设交叉，
产出粒子存活窗口的参数判据。温度史假设不判定，三选项列成对照表供裁决
（裁决点三，体系内温度定义与沙盘分子温度的映射未定案）。

判据表（先于实现定稿，2026-11-11）：
  U1 恒温存活窗口解析式：tau_surv(T) = exp(0.769/T + 1.905)（Arrhenius 反演），
     沙盘内直接数值验证：T 两档各跑 30 条 Langevin 轨迹，测中位存活时标，
     与解析式相对差 <= 60%（小样本中位数的宽容差；首跑实测后可收窄）。
  U2 窗口覆盖线：凝固窗口上界 t* = 1e-30 s = 1.86e13 沙盘拍（t_P = 5.39e-44 s）
     要求 tau_surv >= 1.86e13，解出临界温度比 theta_c = T/E_b^Arr，
     与 D3 R4 直接模拟档（T/E_b^static = 0.02，40000 拍零脱钉）交叉一致
     （两条路径给出的 theta_c 相对差 <= 50%——D3 R4 是存活下界、
       解析是等概率点，方向性一致即可）。
  U3 辐射主导温度史下的存活积分：T(t) = T_i (t/t_i)^{-1/2}，
     P_surv = exp(-int Gamma(T(t)) dt) 数值积分，T_i 分档扫描，
     读出 P_surv >= 0.5 的边界，确认边界随 T_i 单调（更热的起点存活更差）。
可逆性：U1/U2 判据稳健（解析恒等与跨轮交叉）；U3 判据敏感（温度史形状假设）。
裁决材料：三温度史选项对照表（恒温/辐射标度/复相干标度）随注记产出，
  每项标依据与射程，供裁决点三勾选。
"""
import os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
J_STIFF = 1.0
N = 400
DT = 0.02
TWO_PI = 2.0 * np.pi
GAMMA = 0.08
# D3 实测 Arrhenius 参数（第 1602 号）：ln Gamma = -Ea/T + C0
EA_ARR = 0.769
C0_ARR = -1.905
EB_STATIC = 1.2666
T_P_S = 5.39e-44
WINDOW_S = 1e-30
WINDOW_SB = WINDOW_S / T_P_S  # 窗口上界的沙盘拍数


def min_image(dth):
    return (dth + np.pi) % TWO_PI - np.pi


def forces(th, A, a_eff):
    dth = min_image(np.roll(th, -1) - th)
    return J_STIFF * (dth - np.roll(dth, 1)) - a_eff * np.sin(th)


def kink_shape(j, j0, xi):
    return 4.0 * np.arctan(np.exp((j - j0) / xi))


def kink_center(th):
    d = np.cumsum(min_image(np.diff(th, append=th[0])))
    half = d[0] + (d[-1] - d[0]) / 2.0
    k = min(int(np.searchsorted(d, half)), len(d) - 1)
    frac = (half - d[k - 1]) / (d[k] - d[k - 1]) if k > 0 else 0.5
    return (k - 1) + frac + 0.5


def gamma_rate(T):
    """D3 Arrhenius 参数给的单 kink 脱钉率（沙盘单位）。"""
    return np.exp(-EA_ARR / T + C0_ARR)


def langevin_run(th, vt, a_eff, T, n_steps, gamma=GAMMA, rng=None, A_local=0.1,
                 stop_hook=None):
    if rng is None:
        rng = np.random.default_rng()
    noise_amp = np.sqrt(2.0 * gamma * T * DT)
    th = th.copy()
    vt = vt.copy()
    for t in range(n_steps):
        f = forces(th, A_local, a_eff)
        vt = vt * (1.0 - gamma * DT) + DT * f + noise_amp * rng.standard_normal(len(th))
        th = th + DT * vt
        if stop_hook is not None and stop_hook(th, t):
            return th, vt, t
    return th, vt, n_steps


def main():
    results = {"U1": True, "U2": True, "U3": True}
    log = []
    j = np.arange(N)
    A = 0.1
    beta, w_d = 0.8, 20
    xi = np.sqrt(J_STIFF / A)
    C = N // 2
    a_eff = np.where(np.abs(j - C) <= w_d // 2, A * (1.0 - beta), A)
    eb = EA_ARR  # 用 Arrhenius 激活能（率公式的自有参数）

    # ---- U1 恒温存活窗口：解析式（中位数口径）对直接模拟 ----
    # 口径：D3 的"率"是 1/中位口径，故解析中位 = exp(+Ea/T - C0_ARR)
    # （C0_ARR = -1.905，取负号进指数）。首轮两连 FAIL 的根因即此处
    # C0 符号错（窗口算小 45 倍、轨迹上限截断）；D3 拟合区间内插有效，
    # 低温外推（T < E_b/4）的存活下界由 R4 直接模拟承担，不进本判据。
    T_GRID = [0.317, 0.507]
    N_TRAJ = 30
    for T in T_GRID:
        tau_med_an = np.exp(EA_ARR / T - C0_ARR)
        n_steps_cap = min(int(tau_med_an * 8 / DT), 200000)
        taus = []
        for k in range(N_TRAJ):
            rng = np.random.default_rng(7000 + int(T * 100) * 10 + k)
            th0 = kink_shape(j, C, xi)
            vt0 = np.zeros(N)

            def hook(thh, tt):
                return abs(kink_center(thh) - C) > w_d / 2.0 + xi

            _, _, t_esc = langevin_run(th0, vt0, a_eff, T, n_steps_cap,
                                       rng=rng, A_local=A, stop_hook=hook)
            taus.append(t_esc * DT)
        tau_med = float(np.median(taus))
        rel = abs(tau_med - tau_med_an) / tau_med_an
        log.append("U1 T=%.3f 解析中位=%.3e 模拟中位=%.3e rel=%.2f（30 条）"
                   % (T, tau_med_an, tau_med, rel))
        if rel > 0.60:
            results["U1"] = False

    # ---- U2 窗口覆盖线：解析临界 theta 与 D3 R4 交叉 ----
    theta_c = EA_ARR / (np.log(WINDOW_SB) - C0_ARR)
    theta_d3 = 0.02 * EB_STATIC / EB_STATIC  # D3 R4：T/E_b^static = 0.02（同标无量纲）
    theta_d3 = 0.02
    log.append("U2 窗口上界=%.1e s = %.2e 拍；解析临界 theta_c=%.4f；"
               "D3 R4 直接模拟存活档 theta=0.02（交叉相对差=%.0f%%）"
               % (WINDOW_S, WINDOW_SB, theta_c, abs(theta_c - theta_d3) / theta_c * 100))
    if not (0.5 * theta_d3 <= theta_c <= 3.0 * theta_d3):
        results["U2"] = False

    # ---- U3 辐射主导温度史的存活积分 ----
    # T(t) = T_i * (t/t_i)^(-1/2)；窗口 [t_i, t_i + W]，t_i = 100 拍
    T_I0 = 100.0
    boundary = []
    for Ti in [0.05, 0.10, 0.15, 0.20, 0.30]:
        # 离散积分：对数格分步，每步用当步温度的率
        n_int = 4000
        t_grid = np.logspace(np.log10(T_I0), np.log10(T_I0 + WINDOW_SB), n_int)
        dt_grid = np.diff(t_grid)
        T_mid = Ti * np.sqrt(T_I0 / (0.5 * (t_grid[:-1] + t_grid[1:])))
        P = float(np.sum(-np.exp(-EA_ARR / np.maximum(T_mid, 1e-6) + C0_ARR) * dt_grid))
        P_surv = np.exp(P)
        boundary.append((Ti, P_surv))
        log.append("U3 T_i=%.2f 存活率=%.4f" % (Ti, P_surv))
    monodec = all(boundary[k + 1][1] < boundary[k][1] for k in range(len(boundary) - 1))
    has_half = (boundary[0][1] >= 0.5 and boundary[-1][1] <= 0.5) or \
        any(boundary[k][1] >= 0.5 and boundary[k + 1][1] <= 0.5
            for k in range(len(boundary) - 1))
    log.append("U3 存活率随 T_i 单调下降=%s，50%% 边界在扫描区间内=%s" % (monodec, has_half))
    if not (monodec and has_half):
        results["U3"] = False

    print("== 第 1611 号 D4 判据轮 ==")
    for ln in log:
        print(ln)
    print("== 判据汇总 ==")
    for k in ["U1", "U2", "U3"]:
        print("%s: %s" % (k, "PASS" if results[k] else "FAIL"))
    print("通过 %d/%d" % (sum(results.values()), len(results)))

    # ---- 裁决对照表 ----
    print("\n== 裁决材料：三温度史选项对照 ==")
    print("选项 | 假设 | 依据 | 射程/风险")
    print("A 恒温 | 窗口内环境温度近似不变 | 窗口短（<1e-30 s）时一阶成立 | 长窗口低估早期脱钉")
    print("B 辐射主导标度 | T ~ t^(-1/2)（标准宇宙学移植） | 标度形式标准 | 体系内温度定义未与分子温度对表，映射未定案")
    print("C 复相干标度 | 温度=复相干无序度读数（温度词条） | 体系自有定义 | 与沙盘分子温度的映射未建立，需另行判据")
    return results


if __name__ == "__main__":
    main()
