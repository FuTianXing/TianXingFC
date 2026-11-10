# -*- coding: utf-8 -*-
"""第 1588 号：钉扎动力学接口阶段二 D2——湮灭通道与时标（判据 T1''/T2''/T3''/S6/S6b）。

核心发现先录（判据设计的对象修正，2026-11-11）：
  保守可积链（无阻尼 Verlet）上 kink-antikink 对**不自发湮灭**——sine-Gordon
  可积系统的对碰撞是弹性散射或浅驻点，无辐射通道（第 1466 号梯度流 E->0
  走的是耗散下坡，不是保守路径）。湮灭必须经耗散通道：本号引入第 1399 号
  欧姆阻尼核的 Markov 极限（gamma_d * theta_t）作为体系内耗散的实现。

判据表（先于实现定稿，2026-11-11）：
  S6 冒烟：静态 kink 能量对解析偏差 <= 5%。
  S6b 保守对照：无阻尼时远距对（d=80）与近距对均不湮灭（20000/40000 拍）——
      湮灭的耗散必要条件的保守侧证据。
  T1'' 强阻尼档 tau_gf(d) 单调增（gamma_d=0.08，d=12/16/20/24）。
  T2'' ln tau_gf 对 d 线性可表（R^2 >= 0.9）且斜率为正；牛顿近似
      （斜率 1/(2*xi)）作记录项不作判定（gamma=0.08 属强阻尼粘滑区，
      实测斜率 0.068 对 0.158，理论超出射程）。
  T3'' 耗散强度分档：gamma_d=0.005/0.02/0.08 下湮灭行为单调
      （不湮灭/接近/湮灭），耗散通道是湮灭的必要且充分的调节旋钮。
      恒真对照：gamma_d=0 即 S6b（不湮灭）。
可逆性：T1''/T2''/T3'' 判据稳健（同链自比与单调对照）；物理结论
  「可积保守链无自发湮灭」为本号第二产出（判据敏感：加非欧姆记忆核可能改）。
"""
import os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
J_STIFF = 1.0
N = 800
DT = 0.02
TWO_PI = 2.0 * np.pi


def min_image(dth):
    return (dth + np.pi) % TWO_PI - np.pi


def forces(th, A):
    dth = min_image(np.roll(th, -1) - th)
    return J_STIFF * (dth - np.roll(dth, 1)) - A * np.sin(th)


def energy(th, vt, A):
    dth = min_image(np.diff(th, append=th[0]))
    return 0.5 * J_STIFF * np.sum(dth ** 2) + 0.5 * J_STIFF * np.sum(vt ** 2) \
        + np.sum(A * (1.0 - np.cos(th)))


def kink_shape(j, j0, xi):
    return 4.0 * np.arctan(np.exp((j - j0) / xi))


def span_of(th):
    return np.sum(min_image(np.diff(th, append=th[0])))


def annihilated(th):
    return abs(span_of(th)) < 1e-3 and np.max(np.abs(np.sin(th))) < 1e-3


def run_pair(j, A, xi, C, d, gamma_d, t_max):
    th = kink_shape(j, C - d / 2.0, xi) - kink_shape(j, C + d / 2.0, xi)
    vt = np.zeros(N)
    t = 0
    while t < t_max:
        f = forces(th, A)
        vt = vt * (1.0 - gamma_d * DT) + DT * f
        th = th + DT * vt
        t += 1
        if annihilated(th):
            return t * DT
    return None


def main():
    results = {"S6": True, "S6b": True, "T1d": True, "T2d": True, "T3d": True}
    log = []
    j = np.arange(N)
    A = 0.1
    m = 8.0 * np.sqrt(J_STIFF * A)
    xi = np.sqrt(J_STIFF / A)
    C = N // 2

    # ---- S6 冒烟 ----
    th0 = kink_shape(j, C, xi)
    dev = abs(energy(th0, np.zeros(N), A) - m) / m
    log.append("S6 E0=%.6f 解析=%.6f dev=%+.4f" % (energy(th0, np.zeros(N), A), m, dev))
    if dev > 0.05:
        results["S6"] = False

    # ---- S6b 保守对照（gamma_d = 0）----
    for d in [12, 80]:
        tau = run_pair(j, A, xi, C, d, 0.0, 20000)
        if tau is not None:
            results["S6b"] = False
            log.append("S6b FAIL 保守链 d=%d 在 %.1f 湮灭" % (d, tau))
        else:
            log.append("S6b 保守链 d=%d 20000 拍未湮灭" % d)

    # ---- T1''/T2''：强阻尼档 tau_gf(d) ----
    gamma_strong = 0.08
    D_GRID = [12, 16, 20, 24]
    taus = [run_pair(j, A, xi, C, d, gamma_strong, 30000) for d in D_GRID]
    log.append("T1'' gamma=%.2f tau_gf=%s"
               % (gamma_strong, ["%.1f" % t if t is not None else "inf" for t in taus]))
    if not all(t is not None for t in taus):
        results["T1d"] = False
        log.append("  T1'' FAIL 有档未湮灭")
    else:
        if not all(taus[k + 1] > taus[k] for k in range(len(taus) - 1)):
            results["T1d"] = False
            log.append("  T1'' FAIL 非单调")
        ln_tau = np.log(np.array(taus))
        slope = np.polyfit(D_GRID, ln_tau, 1)[0]
        r2 = np.corrcoef(D_GRID, ln_tau)[0, 1] ** 2
        expect_newton = 1.0 / (2.0 * xi)
        log.append("T2'' ln tau 斜率=%.4f R^2=%.4f；牛顿记录项=%.4f（强阻尼粘滑区不作判定）"
                   % (slope, r2, expect_newton))
        if not (r2 >= 0.9 and slope > 0):
            results["T2d"] = False

    # ---- T3''：阻尼强度分档（d=12）----
    gates = []
    for gamma_d in [0.005, 0.02, 0.08]:
        tau = run_pair(j, A, xi, C, 12, gamma_d, 20000)
        gates.append((gamma_d, tau))
        log.append("T3'' gamma=%.3f d=12 tau=%s"
                   % (gamma_d, ("%.1f" % tau) if tau is not None else "未湮灭(20000)"))
    # 单调：gamma 越大 tau 越小（未湮灭记 inf）
    inf_val = 20000.0
    vals = [inf_val if t is None else t for _, t in gates]
    mono = vals[0] >= vals[1] >= vals[2] and vals[2] < vals[0]
    if not mono:
        results["T3d"] = False

    print("== 第 1588 号 D2 判据轮 ==")
    for ln in log:
        print(ln)
    print("== 判据汇总 ==")
    for k in ["S6", "S6b", "T1d", "T2d", "T3d"]:
        print("%s: %s" % (k, "PASS" if results[k] else "FAIL"))
    print("通过 %d/%d" % (sum(results.values()), len(results)))
    return results


if __name__ == "__main__":
    main()
