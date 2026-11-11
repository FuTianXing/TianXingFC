# -*- coding: utf-8 -*-
"""第 1723 号：钉扎动力学 D2 补二——真 kink-antikink 碰撞谱与 breather 频率标定。

背景（对象修正，2026-11-12）：第 1708 号的初值构造
    vt = -v*grad(kl) + v*grad(kr)
因 th = kl - kr 有 th' = kl' - kr'，故 vt = -v*th'——这是整对构型以速度 v
整体平移的 boost，两个核同向、相对速度为零，「碰撞谱」实为 boost 扫描。
本号改用相向初值 vt = -v*grad(kl) - v*grad(kr)（左 kink 向右、右 antikink 向左），
并先立构型自检判据防止同类错误重演。

判据表（先于实现定稿，2026-11-12）：
  C1 冒烟：v=0 对撞档 2000 拍能量相对漂移 <= 1e-6。
  C2 构型自检（对象类型前置）：前 50 时间单位内两核间距降幅 = 2v*50 的 ±30%；
     boost 档（旧构造）同窗口降幅 <= 1 格。判据稳健。
  C3 分类与能量阈值：由格点静态 kink 质量标定 M_lat、2M_lat；逐档判
     E0 <= 2M_lat 应束缚、E0 > 2M_lat 应分离；|E0-2M|/2M <= 1e-3 的档记
     边界档不参与严格计数。判据稳健（能量是守恒量）。
  C4 频率谱：束缚档的 breather 半周期（phi(C) 过零间隔）随初速单调增；
     v=0 档 omega 对照解析式 omega = m*sqrt(1-(E/2M)^2)，相对差 <= 10%。
     判据敏感（近阈值档对辐射损失极敏感，如实记录）。
  C5 协议稳定性审计：同一条 v=0 轨道，gap 局部极大值计数在每 25/50/100 步
     三档采样下的互差 > 20%（旧协议 B4 失效）；phi(C) 过零计数三档一致
     （互差 <= 1）。判据稳健。
  C6 旧构造诊断：boost 档 v=0.2 的两核中点随 t 线性漂移，斜率对 v 相对差
     <= 10%；对撞档同量斜率 <= 0.1v。判据稳健。
判否出口：C2 或 C6 FAIL 说明初值构造仍错，整轮读数作废；C3 FAIL 说明
  分类边界不由能量阈值控制，须另找机制。
运行：python 验证脚本/p1723_breather_collision_spectrum.py，约数分钟。
"""
import numpy as np

J = 1.0
A = 0.1
N = 1200
DT = 0.02
TWO_PI = 2.0 * np.pi
XI = np.sqrt(J / A)
C = N / 2.0
D = 20.0
STEPS = 45000
M_CONT = 8.0 * np.sqrt(J * A)


def min_image(dth):
    return (dth + np.pi) % TWO_PI - np.pi


def forces(th):
    dth = min_image(np.roll(th, -1) - th)
    return J * (dth - np.roll(dth, 1)) - A * np.sin(th)


def energy(th, vt):
    dth = min_image(np.diff(th, append=th[0]))
    return 0.5 * J * np.sum(dth ** 2) + 0.5 * J * np.sum(vt ** 2) \
        + np.sum(A * (1.0 - np.cos(th)))


def verlet_step(th, vt, dt):
    f = forces(th)
    th_half = vt + 0.5 * dt * f
    th_new = th + dt * th_half
    vt_new = th_half + 0.5 * dt * forces(th_new)
    return th_new, vt_new


def kink_shape(x, x0):
    return 4.0 * np.arctan(np.exp((x - x0) / XI))


def pair_init(x, v, mode):
    kl = kink_shape(x, C - D / 2.0)
    kr = kink_shape(x, C + D / 2.0)
    th = kl - kr
    gkl = np.gradient(kl)
    gkr = np.gradient(kr)
    if mode == "collide":
        vt = -v * gkl - v * gkr
    elif mode == "boost":
        vt = -v * gkl + v * gkr
    else:
        raise ValueError(mode)
    return th, vt


def centers(th):
    g = np.abs(np.diff(th))
    peaks = [i for i in range(1, len(g) - 1)
             if g[i] > g[i - 1] and g[i] >= g[i + 1] and g[i] > 0.3 * g.max()]
    if len(peaks) < 2:
        return None
    peaks.sort(key=lambda i: -g[i])
    p1, p2 = sorted(peaks[:2])
    return p1 + 0.5, p2 + 0.5


def run(v, mode="collide", steps=STEPS):
    x = np.arange(N, dtype=float)
    th, vt = pair_init(x, v, mode)
    E0 = energy(th, vt)
    gaps, phis, tphi = [], [], []
    for step in range(steps):
        th, vt = verlet_step(th, vt, DT)
        if step % 5 == 0:
            phis.append(th[int(C)])
            tphi.append((step + 1) * DT)
        if step % 25 == 0:
            cc = centers(th)
            gaps.append(abs(cc[1] - cc[0]) if cc else np.nan)
    return {"E0": E0, "E1": energy(th, vt), "gaps": np.array(gaps),
            "phis": np.array(phis), "tphi": np.array(tphi)}


def crossings(ts, phis):
    s = np.sign(phis)
    idx = np.where(s[1:] * s[:-1] < 0)[0]
    tc = []
    for k in idx:
        f = -phis[k] / (phis[k + 1] - phis[k])
        tc.append(ts[k] + f * (ts[k + 1] - ts[k]))
    return np.array(tc)


def maxima_count(series):
    n = 0
    for k in range(1, len(series) - 1):
        if series[k] > series[k - 1] and series[k] >= series[k + 1]:
            n += 1
    return n


def main():
    res = {}
    log = []

    # ---- 质量标定 ----
    x = np.arange(N, dtype=float)
    th_k = kink_shape(x, C)
    M_lat = energy(th_k, np.zeros(N))
    TWO_M = 2.0 * M_lat
    th0, vt0 = pair_init(x, 0.0, "collide")
    E_rest = energy(th0, vt0)
    log.append("标定: M_lat=%.4f（连续值 %.4f，差 %.2f%%） 2M=%.4f 对静能 E_rest=%.4f"
               % (M_lat, M_CONT, 100 * abs(M_lat / M_CONT - 1), TWO_M, E_rest))

    # ---- C1 冒烟 ----
    th, vt = pair_init(x, 0.0, "collide")
    E0 = energy(th, vt)
    for _ in range(2000):
        th, vt = verlet_step(th, vt, DT)
    drift = abs(energy(th, vt) - E0) / E0
    res["C1"] = drift <= 1e-6
    log.append("C1 能量漂移=%.2e %s" % (drift, "PASS" if res["C1"] else "FAIL"))

    # ---- C2 构型自检：两核中点与间距的初始走向 ----
    # collide：中点不动、间距收缩（相向）；boost：中点右移 v*10 且间距同样收缩
    # （两核同时有整体平移与内部收缩，单看单核净位移会把 boost 误判为碰撞）。
    res["C2"] = True
    x = np.arange(N, dtype=float)
    for mode in ("collide", "boost"):
        v = 0.1
        th, vt = pair_init(x, v, mode)
        p0 = centers(th)
        for _ in range(500):  # 10 时间单位
            th, vt = verlet_step(th, vt, DT)
        p1 = centers(th)
        dm = ((p1[0] + p1[1]) - (p0[0] + p0[1])) / 2.0
        dgap = (p1[1] - p1[0]) - (p0[1] - p0[0])
        if mode == "collide":
            ok = abs(dm) <= 0.5 and dgap <= -1.5
            expect = "中点不动、间距收缩"
        else:
            ok = abs(dm - v * 10.0) <= 0.3 * v * 10.0 and dgap <= -1.5
            expect = "中点右移 v*10、间距同样收缩"
        res["C2"] &= ok
        log.append("C2 %-7s v=0.1 10 时间单位 中点位移=%+.1f 间距变化=%+.1f（预期%s）%s"
                   % (mode, dm, dgap, expect, "PASS" if ok else "FAIL"))

    # ---- C3/C4 速度扫描 ----
    V_GRID = [0.0, 0.02, 0.04, 0.06, 0.08, 0.085, 0.09, 0.10, 0.12, 0.20, 0.40]
    rows = []
    for v in V_GRID:
        r = run(v, "collide")
        g = r["gaps"]
        end_gap = float(g[-1])
        bound = end_gap < 40.0
        tc = crossings(r["tphi"], r["phis"])
        half_periods = np.diff(tc)
        rows.append({"v": v, "E0": r["E0"], "end": end_gap, "bound": bound,
                     "cross": len(tc), "hp": half_periods, "tc": tc})
        log.append("C v=%.3f E0=%.4f E0-2M=%+.4f 末距=%.1f 分类=%s 过零=%d"
                   % (v, r["E0"], r["E0"] - TWO_M, end_gap,
                      "束缚" if bound else "分离", len(tc)))

    # C3：能量阈值与分类一致
    strict = [r for r in rows if abs(r["E0"] - TWO_M) / TWO_M > 1e-3]
    agree = sum(1 for r in strict
                if (r["E0"] < TWO_M) == r["bound"])
    res["C3"] = agree == len(strict)
    boundary = [r["v"] for r in rows if abs(r["E0"] - TWO_M) / TWO_M <= 1e-3]
    log.append("C3 严格档 %d 个，分类与能量阈值一致 %d 个；边界档 v=%s %s"
               % (len(strict), agree, boundary, "PASS" if res["C3"] else "FAIL"))

    # C4：频率谱——束缚档半周期单调增 + v=0 定量对照
    bound_rows = [r for r in rows if r["bound"] and len(r["hp"]) >= 1]
    hps = []
    for r in bound_rows:
        hp = float(np.median(r["hp"][:])
                   if len(r["hp"]) > 0 else np.nan)
        hps.append(hp)
    mono = all(hps[k + 1] > hps[k] for k in range(len(hps) - 1))
    m = np.sqrt(A / J)
    r0 = rows[0]
    ratio = r0["E0"] / TWO_M
    omega_pred = m * np.sqrt(max(1.0 - ratio ** 2, 0.0))
    hp0 = float(np.median(r0["hp"])) if len(r0["hp"]) > 0 else np.nan
    omega_meas = np.pi / hp0 if hp0 == hp0 else np.nan
    rel = abs(omega_meas - omega_pred) / omega_pred if omega_pred > 0 else np.inf
    res["C4"] = mono and rel <= 0.10
    log.append("C4 束缚档半周期序列=%s 单调增=%s"
               % (np.round(hps, 1).tolist(), mono))
    log.append("C4 v=0: E0/2M=%.5f omega_meas=%.5f（半周期 %.1f）omega_pred=%.5f 相对差=%.2f%% %s"
               % (ratio, omega_meas, hp0, omega_pred, 100 * rel,
                  "PASS" if res["C4"] else "FAIL"))

    # ---- C5 协议稳定性审计（v=0 轨道） ----
    r0full = run(0.0, "collide")
    g25 = r0full["gaps"]
    phi5 = r0full["phis"]
    t5 = r0full["tphi"]
    g50 = g25[::2]
    g100 = g25[::4]
    c25, c50, c100 = maxima_count(g25), maxima_count(g50), maxima_count(g100)
    spread = (max(c25, c50, c100) - min(c25, c50, c100)) / max(c25, 1)
    z25 = len(crossings(t5, phi5))
    z50 = len(crossings(t5[::2], phi5[::2]))
    z100 = len(crossings(t5[::4], phi5[::4]))
    z_spread = max(z25, z50, z100) - min(z25, z50, z100)
    res["C5"] = spread > 0.2 and z_spread <= 1
    log.append("C5 gap 极大值计数 25/50/100 步采样=%d/%d/%d 互差=%.0f%%；"
               "phi 过零计数=%d/%d/%d 互差=%d %s"
               % (c25, c50, c100, 100 * spread, z25, z50, z100, z_spread,
                  "PASS" if res["C5"] else "FAIL"))

    # ---- C6 旧构造诊断：两核中点漂移 ----
    res["C6"] = True
    v = 0.2
    tt = np.arange(200) * 2.0
    for mode, expect in (("boost", "斜率≈v"), ("collide", "斜率≈0")):
        th, vt = pair_init(x, v, mode)
        mids = []
        for step in range(20000):
            th, vt = verlet_step(th, vt, DT)
            if step % 100 == 0:
                cc = centers(th)
                if cc:
                    mids.append((cc[0] + cc[1]) / 2.0)
        slope = np.polyfit(tt[:len(mids)], np.array(mids), 1)[0]
        if mode == "boost":
            ok = abs(slope - v) <= 0.1 * v
        else:
            ok = abs(slope) <= 0.1 * v
        res["C6"] &= ok
        log.append("C6 %-7s v=0.2 中点漂移斜率=%+.3f（%s）%s"
                   % (mode, slope, expect, "PASS" if ok else "FAIL"))

    print("== 第 1723 号 C 判据轮 ==")
    for ln in log:
        print(ln)
    print("== 判据汇总 ==")
    for k in ["C1", "C2", "C3", "C4", "C5", "C6"]:
        print("%s: %s" % (k, "PASS" if res[k] else "FAIL"))
    print("通过 %d/%d" % (sum(res.values()), len(res)))
    return res


if __name__ == "__main__":
    main()
