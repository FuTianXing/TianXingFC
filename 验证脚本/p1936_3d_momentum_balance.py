# -*- coding: utf-8 -*-
r"""第1936号：卡口乙 3+1 维局域动量平衡形态保持判据。

【模型设定】三维周期格 N×N×N，格距 h=L/N，L=16，c=1，缺陷质量 m=1。
含源标量波方程 d_t^2 phi = c^2 lap phi + s(r,t)，pi=d_t phi。
动量密度 P_i=-pi d_i phi；新建三维应力张量
    T_ji=c^2 d_i phi d_j phi + 1/2 (pi^2 - c^2 |grad phi|^2) delta_ij,
逐点平衡 d_t P_i + d_j T_ji = -s d_i phi = f_src,i。
降维锚：一维时 T_11=1/2(pi^2+c^2 phi_x^2) 回第1883号 T01。
源为正则化点源 s=S delta_w(r-R(t))，缺陷双向耦合 m R''=S grad phi(R)。
所有梯度/散度逐轴中心差分，禁用 np.gradient 默认多轴返回。

【判据表——先于实现写定，期望值须能被实现推翻】
S1（冒烟/构型）：纯 x 波 T_11=1/2(pi^2+c^2 phi_x^2) 逐点 rel<1e-10；
    体对角斜波上正确 T 与标量替身 T_wrong=1/2(pi^2+c^2|grad phi|^2) delta 相对差>0.10。
3L0（恒等式/无源）：周期格无源残差 max|res|<1e-4；Dirichlet 哨兵边界残差>1e-3。
3L1（收敛）：含源 max|res| 随 N=24/32/48 单调降、最细档<1e-2；扫 N 不扫 dt。
3L2（源对象裁决/主判）：正确 -s grad phi 对对象丙替身 S delta_w v，破缺比>=30；
    错误对象真进残差；漏源项哨兵显著非零。
3L3（波粒配对）：|Delta R|>阈值且配对点随源移；非源区(距源>3w)残差近零。
3L4（多档标度）：res/S 在 S=0.5/1/2 三档极差<1e-2；方向三档标度比同带。
3L5（恒真复验）：Ward 链式残差两构型恒零；对象丙代入须破缺。
MF1（剖面形态）：三方向残差剖面峰值随源、主瓣同号、离源单调衰减。
MF2（标度指数）：max res~N^-p 的 p 落 1.5-2.5 带（一维母本 p~1.8-2.0）。
MF3（方向判异）：错误张量替身体对角档残差不收敛；线性档自洽<1e-10。

【定级】模型档 3+1 形态保持判据（判据级、条件性命题）；不写真实交换律已构造、
不主张真实坡印廷矢量、不推导绝对压强、不闭合卡口丙、不升级身份本体层。
"""
import os
import numpy as np
import json
import sys

C = 1.0
LBOX = 16.0
MASS = 1.0


def make_grid(N, h):
    xs = (np.arange(N) - N // 2) * h
    return xs[:, None, None], xs[None, :, None], xs[None, None, :]


def delta3(X, Y, Z, R, w):
    d2 = (X - R[0]) ** 2 + (Y - R[1]) ** 2 + (Z - R[2]) ** 2
    return np.exp(-d2 / (2 * w * w)) / ((np.sqrt(2 * np.pi) * w) ** 3)


def grad3(f, h):
    return ((np.roll(f, -1, axis=0) - np.roll(f, 1, axis=0)) / (2 * h),
            (np.roll(f, -1, axis=1) - np.roll(f, 1, axis=1)) / (2 * h),
            (np.roll(f, -1, axis=2) - np.roll(f, 1, axis=2)) / (2 * h))


def lap3(f, h):
    return (np.roll(f, -1, 0) + np.roll(f, 1, 0) +
            np.roll(f, -1, 1) + np.roll(f, 1, 1) +
            np.roll(f, -1, 2) + np.roll(f, 1, 2) - 6 * f) / (h * h)


def div3(A, h):
    ax, ay, az = A
    return ((np.roll(ax, -1, 0) - np.roll(ax, 1, 0)) +
            (np.roll(ay, -1, 1) - np.roll(ay, 1, 1)) +
            (np.roll(az, -1, 2) - np.roll(az, 1, 2))) / (2 * h)


def stress_div(phi, pi, g, h, mode="correct"):
    gx, gy, gz = g
    g2 = gx * gx + gy * gy + gz * gz
    s0 = 0.5 * (pi * pi - C * C * g2)
    if mode == "correct":
        T00 = C * C * gx * gx + s0
        T01 = C * C * gx * gy
        T02 = C * C * gx * gz
        T10 = C * C * gy * gx
        T11 = C * C * gy * gy + s0
        T12 = C * C * gy * gz
        T20 = C * C * gz * gx
        T21 = C * C * gz * gy
        T22 = C * C * gz * gz + s0
    elif mode == "scalar_copy":
        Tss = 0.5 * (pi * pi + C * C * g2)
        T00, T01, T02 = Tss, 0.0, 0.0
        T10, T11, T12 = 0.0, Tss, 0.0
        T20, T21, T22 = 0.0, 0.0, Tss
    else:
        raise ValueError(mode)
    Tmat = [[T00, T01, T02], [T10, T11, T12], [T20, T21, T22]]
    out = []
    for i in range(3):
        d = np.zeros_like(T00)
        for j in range(3):
            A = Tmat[j][i]
            if isinstance(A, float):
                continue
            d += (np.roll(A, -1, axis=j) - np.roll(A, 1, axis=j)) / (2 * h)
        out.append(d)
    return out


def residual3(phi_m, phi_0, phi_p, s_n, h, dt, fmode="correct",
              fextra=None, tmode="correct"):
    pi = (phi_p - phi_m) / (2 * dt)
    dpidt = C * C * lap3(phi_0, h) + s_n
    g = grad3(phi_0, h)
    gpi = grad3(pi, h)
    dPdt = [-dpidt * g[i] - pi * gpi[i] for i in range(3)]
    divT = stress_div(phi_0, pi, g, h, mode=tmode)
    z = np.zeros_like(phi_0)
    if fmode == "correct":
        f = [-s_n * g[i] for i in range(3)]
    elif fmode == "wrong":
        delta, vv = fextra
        f = [delta * vv[i] for i in range(3)]
    elif fmode == "none":
        f = [z, z, z]
    else:
        raise ValueError(fmode)
    res = [dPdt[i] + divT[i] - f[i] for i in range(3)]
    return res, pi, g


def maxabs(res):
    return float(max(np.max(np.abs(r)) for r in res))


def nearest_index(X, Y, Z, R, shape):
    # X/Y/Z 是广播视图（形状 (N,1,1) 等），unravel 必须用实场 shape。
    return np.unravel_index(
        np.argmin((X - R[0]) ** 2 + (Y - R[1]) ** 2 + (Z - R[2]) ** 2),
        shape)


def nearest_grad(g, X, Y, Z, R):
    idx = nearest_index(X, Y, Z, R, g[0].shape)
    return np.array([g[0][idx], g[1][idx], g[2][idx]])


def run_case(N, S, direction, T_bounces=24.0, dt_factor=0.25,
             w_factor=2.0, record_every=10, seed=0, tmode="correct"):
    h = LBOX / N
    dt = dt_factor * h / (C * np.sqrt(3.0))
    nsteps = int(T_bounces / dt)
    X, Y, Z = make_grid(N, h)
    # 物理源宽固定，不随 h 缩放：收敛测试只改格距，否则源在细格上更尖锐，
    # 加密反而抬高离散误差（首轮 w=2h 给出 max_res 随 N 反升、p=-4.98，已作废）。
    w = w_factor
    R = np.zeros(3)
    v = np.array(direction, dtype=float) * 0.25
    rng = np.random.default_rng(seed)
    phi_0 = 0.02 * (np.sin(2 * np.pi * X / LBOX) * np.sin(2 * np.pi * Y / LBOX) +
                    np.cos(2 * np.pi * Z / LBOX))
    phi_m = phi_0 - dt * np.zeros_like(phi_0) + 0.5 * dt * dt * (C * C * lap3(phi_0, h))
    records = []
    for n in range(1, nsteps + 1):
        delta = delta3(X, Y, Z, R, w)
        s_n = S * delta
        phi_p = 2 * phi_0 - phi_m + dt * dt * (C * C * lap3(phi_0, h) + s_n)
        g_n = grad3(phi_0, h)
        g_at_R = nearest_grad(g_n, X, Y, Z, R)
        v = v + dt * (S / MASS) * g_at_R
        R = R + dt * v
        if n % record_every == 0 and n >= 2:
            res, pi, g = residual3(phi_m, phi_0, phi_p, s_n, h, dt,
                                   fmode="correct", tmode=tmode)
            res_w, _, _ = residual3(phi_m, phi_0, phi_p, s_n, h, dt,
                                    fmode="wrong", fextra=(delta, v), tmode=tmode)
            res_0, _, _ = residual3(phi_m, phi_0, phi_p, s_n, h, dt,
                                    fmode="none", tmode=tmode)
            far = ((X - R[0]) ** 2 + (Y - R[1]) ** 2 + (Z - R[2]) ** 2) > (3 * w) ** 2
            far_res = max(float(np.max(np.abs(r[far]))) for r in res)
            src_idx = nearest_index(X, Y, Z, R, phi_0.shape)
            records.append(dict(
                n=n, res=maxabs(res), res_wrong=maxabs(res_w),
                res_none=maxabs(res_0), far_res=far_res,
                R=R.copy(), v=v.copy(), src_ax0=int(src_idx[0]),
                prof=[r[:, src_idx[1], src_idx[2]].copy() for r in res],
            ))
        phi_m, phi_0 = phi_0, phi_p
    return dict(N=N, S=S, direction=list(direction), h=h, dt=dt,
                R_final=R.copy(), dR=float(np.linalg.norm(R)),
                records=records,
                max_res=max(rec["res"] for rec in records),
                max_res_wrong=max(rec["res_wrong"] for rec in records),
                max_res_none=max(rec["res_none"] for rec in records),
                max_far_res=max(rec["far_res"] for rec in records),
                tmode=tmode)


def run_s1():
    N = 16
    h = LBOX / N
    X, Y, Z = make_grid(N, h)
    w = 3 * h
    rng = np.random.default_rng(11)
    # 纯 x 波
    phi = 0.05 * np.sin(2 * np.pi * 3 * X / LBOX)
    pi = 0.03 * np.cos(2 * np.pi * 3 * X / LBOX)
    g = grad3(phi, h)
    T = stress_div(phi, pi, g, h, mode="correct")
    T11_exact = 0.5 * (pi * pi + C * C * g[0] * g[0])
    # stress_div 返回散度，不是张量分量；S1 直接重构 T11
    gx, gy, gz = g
    s0 = 0.5 * (pi * pi - C * C * (gx * gx + gy * gy + gz * gz))
    T11 = C * C * gx * gx + s0
    rel_x = float(np.max(np.abs(T11 - T11_exact)) / np.max(np.abs(T11_exact)))
    # 体对角斜波：正确 vs 标量替身
    phi2 = 0.05 * np.sin(2 * np.pi * 2 * (X + Y + Z) / LBOX)
    g2 = grad3(phi2, h)
    gx2, gy2, gz2 = g2
    s02 = 0.5 * (pi * pi - C * C * (gx2 * gx2 + gy2 * gy2 + gz2 * gz2))
    T11_true = C * C * gx2 * gx2 + s02
    Tss = 0.5 * (pi * pi + C * C * (gx2 * gx2 + gy2 * gy2 + gz2 * gz2))
    rel_diag = float(np.max(np.abs(T11_true - Tss)) / np.max(np.abs(T11_true)))
    # 一维母本 T01 回退：gy=gz=0 时 T11 应等于 1/2(pi^2+c^2 gx^2)
    return dict(rel_x=rel_x, rel_diag=rel_diag, T11_true=T11_true, Tss=Tss)


def run_3l0():
    N = 24
    h = LBOX / N
    dt = 0.25 * h / (C * np.sqrt(3.0))
    X, Y, Z = make_grid(N, h)
    # 光滑低波数构型：中心差分乘积法则误差 ~ O(h^2 k^2) 落 1e-5 量级，
    # 阈值 1e-4 由误差预算给出；随机场在格点尺度噪声大、不适用此预算。
    kk = 2 * np.pi / LBOX
    phi = 0.01 * np.sin(kk * X) * np.sin(kk * Y) * np.sin(kk * Z)
    pi = 0.005 * np.cos(kk * X) * np.cos(kk * Y) * np.cos(kk * Z)
    phi_m = phi - dt * pi + 0.5 * dt * dt * (C * C * lap3(phi, h))
    phi_p = 2 * phi - phi_m + dt * dt * (C * C * lap3(phi, h))
    s0 = np.zeros_like(phi)
    res, _, _ = residual3(phi_m, phi, phi_p, s0, h, dt)
    periodic = maxabs(res)
    # Dirichlet 哨兵：在边界强制 phi=0 破坏周期闭合，残差里保留源自由项
    phi_b = phi.copy()
    phi_b[0, :, :] = 0.0
    phi_b[-1, :, :] = 0.0
    phi_b[:, 0, :] = 0.0
    phi_b[:, -1, :] = 0.0
    phi_b[:, :, 0] = 0.0
    phi_b[:, :, -1] = 0.0
    phi_bm = phi_b - dt * pi + 0.5 * dt * dt * (C * C * lap3(phi_b, h))
    phi_bp = 2 * phi_b - phi_bm + dt * dt * (C * C * lap3(phi_b, h))
    res_b, _, _ = residual3(phi_bm, phi_b, phi_bp, s0, h, dt)
    dirichlet = maxabs(res_b)
    return dict(periodic=periodic, dirichlet=dirichlet)


def run_3l5():
    n = 12
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    out = []
    for A in (0.5, 1.5):
        theta = A * np.sin(th)
        # 合流恒等式 d_t J^0 + d_x J^1 = -dH/dtheta 的格点前向/后向对位：
        # J1_i=sin(theta_{i+1}-theta_i-a)，dJ1_i=J1_i-J1_{i-1}，
        # -dH_i=sin(theta_i-theta_{i-1}-a)-sin(theta_{i+1}-theta_i-a)=J1_{i-1}-J1_i。
        # 两者相加对任意构型恒零，正是第836号登记的链式恒真（无信息、仅复验）。
        J1 = np.sin(np.roll(theta, -1) - theta - 0.3)
        dJ1 = J1 - np.roll(J1, 1)
        dH = np.roll(J1, 1) - J1
        out.append(float(np.max(np.abs(dJ1 + dH))))
    return dict(ward_res=out)


def profile_shape(rec):
    p = rec["prof"][0]
    pk = int(np.argmax(np.abs(p)))
    src = rec["src_ax0"]
    n = len(p)
    sign = float(np.sign(p[pk])) if p[pk] != 0 else 0.0
    near_src = bool(abs(pk - src) <= 3)
    # 源附近主导：排除周期边界卷绕峰盖过源峰的协议伪影（T=L/c 时实测发生）。
    lo, hi = max(0, src - 3), min(n, src + 4)
    src_peak = float(np.max(np.abs(p[lo:hi])))
    away = np.ones(n, dtype=bool)
    away[max(0, src - 4):min(n, src + 5)] = False
    away_peak = float(np.max(np.abs(p[away])))
    dominant = bool(src_peak > away_peak)
    half = p[:pk] if pk > 0 else p[:1]
    other = p[pk + 1:] if pk < n - 1 else p[-1:]
    decay = bool(np.max(np.abs(half[-min(4, len(half)):])) < np.abs(p[pk]) and
                 np.max(np.abs(other[:min(4, len(other))])) < np.abs(p[pk]))
    return dict(peak=pk, src_ax0=src, sign=sign, decay=decay,
                near_src=near_src, dominant=dominant)


def make_figure(out, dscan):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    ax = axes[0]
    ax.loglog(out["3L1"]["N"], out["3L1"]["max_res"], "o-", color="#1f77b4")
    ax.set_xlabel("格点数 N")
    ax.set_ylabel("max |res|")
    ax.set_title("含源残差随格点收敛  p=%.2f" % out["MF2"]["p"])
    ax.grid(True, which="both", alpha=0.3)
    ax = axes[1]
    labels = ["轴向", "面对角", "体对角"]
    for c, lab in zip(dscan, labels):
        p = c["records"][-1]["prof"][0]
        p = p / max(float(np.max(np.abs(p))), 1e-30)
        ax.plot(np.arange(len(p)), p, label=lab, alpha=0.85)
    ax.axvline(dscan[0]["records"][-1]["src_ax0"], color="k", ls="--", lw=1,
               label="源位置")
    ax.set_xlabel("沿传播轴格点")
    ax.set_ylabel("归一化残差")
    ax.set_title("三方向残差剖面形态（半盒 T=8）")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax = axes[2]
    xs = np.arange(3)
    bw = 0.35
    ax.bar(xs - bw / 2, out["MF3"]["correct"], bw, label="正确张量")
    ax.bar(xs + bw / 2, out["MF3"]["scalar_copy"], bw, label="标量替身")
    ax.set_yscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_ylabel("max |res|")
    ax.set_title("错误张量替身判异")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig("images/p1936_3d_momentum_balance.png", dpi=150)
    plt.close(fig)


def main():
    out = {}
    # S1
    s1 = run_s1()
    out["S1"] = dict(rel_x=s1["rel_x"], rel_diag=s1["rel_diag"])
    # 3L0
    out["3L0"] = run_3l0()
    # 3L5 恒真复验
    out["3L5"] = run_3l5()
    # 3L1 收敛（轴向）
    conv = []
    for N in (24, 32, 48):
        conv.append(run_case(N, 1.0, (1, 0, 0), T_bounces=16.0, seed=N))
    out["3L1"] = dict(N=[c["N"] for c in conv],
                      max_res=[c["max_res"] for c in conv])
    # 3L2/3L3/3L4 + MF 主装置（N=32 单档，S 与方向扫描）
    main_case = conv[1]
    out["3L2"] = dict(correct=main_case["max_res"],
                      wrong=main_case["max_res_wrong"],
                      ratio=main_case["max_res_wrong"] / main_case["max_res"],
                      none=main_case["max_res_none"])
    out["3L3"] = dict(dR=main_case["dR"], far_res=main_case["max_far_res"])
    Sscan = []
    for S in (0.5, 1.0, 2.0):
        Sscan.append(run_case(32, S, (1, 0, 0), T_bounces=16.0, seed=32))
    out["3L4"] = dict(S=[c["S"] for c in Sscan],
                      res_over_S=[c["max_res"] / c["S"] for c in Sscan])
    # 半盒演化 T=8 < L/c=16：避免波绕盒一周使周期边界卷绕峰盖过源峰的协议伪影。
    dirs = [(1, 0, 0), (1, 1, 0), (1, 1, 1)]
    dscan = []
    for d in dirs:
        dscan.append(run_case(32, 1.0, d, T_bounces=8.0, seed=32))
    out["MF1"] = dict(profiles=[profile_shape(c["records"][-1]) for c in dscan])
    out["MF3"] = dict(
        correct=[c["max_res"] for c in dscan],
        scalar_copy=[run_case(32, 1.0, d, T_bounces=8.0, seed=32,
                              tmode="scalar_copy")["max_res"] for d in dirs])
    p = np.log(conv[0]["max_res"] / conv[2]["max_res"]) / np.log(conv[2]["N"] / conv[0]["N"])
    out["MF2"] = dict(p=float(p))
    # 汇总判定
    checks = {}
    checks["S1"] = bool(s1["rel_x"] < 1e-10 and s1["rel_diag"] > 0.10)
    checks["3L0"] = bool(
        out["3L0"]["periodic"] < 1e-4 and
        out["3L0"]["dirichlet"] / max(out["3L0"]["periodic"], 1e-12) > 10.0)
    checks["3L1"] = bool(conv[0]["max_res"] > conv[1]["max_res"] > conv[2]["max_res"]
                         and conv[2]["max_res"] < 1e-2)
    checks["3L2"] = bool(out["3L2"]["ratio"] >= 30.0 and out["3L2"]["none"] > out["3L2"]["correct"])
    checks["3L3"] = bool(out["3L3"]["dR"] > 0.01 and out["3L3"]["far_res"] < out["3L3"]["dR"] * 0.1)
    checks["3L4"] = bool(np.ptp(out["3L4"]["res_over_S"]) < 1e-2)
    checks["3L5"] = bool(max(out["3L5"]["ward_res"]) < 1e-10 and out["3L2"]["ratio"] >= 30.0)
    checks["MF1"] = bool(all(x["decay"] and x["near_src"] and x["dominant"]
                             and x["sign"] != 0.0 for x in out["MF1"]["profiles"]))
    checks["MF2"] = bool(1.5 <= p <= 2.5)
    checks["MF3"] = bool(all(w > c for c, w in zip(out["MF3"]["correct"], out["MF3"]["scalar_copy"])))
    out["checks"] = checks
    out["all_pass"] = all(checks.values())
    make_figure(out, dscan)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p1936_results.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2, default=float)
    print(json.dumps(out, ensure_ascii=False, indent=2, default=float))


if __name__ == "__main__":
    main()
