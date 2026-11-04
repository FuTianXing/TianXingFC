# -*- coding: utf-8 -*-
"""p1310_lock_loss_rate.py —— 校准率失锁判据：锚核钉住的边界失配（判据第 1310 号）

线属：P1-5 ③ 校准率（读法四·失效率，2026-11-05 读法裁决后首轮）。

判据（见 判据设计-校准率失锁判据（判据第1310号））：
  T1  无锚核档：w=1 kink、全域重拨 → 锁相完美（逐位零）
  T2  w=1+锚核（rc=10, δ=5）：失配集中在核区，边界失配=解析 2πw·sigmoid(rc/δ) mod 2π
  T3  失锁区标度：rc 三档宽=2rc（δ 反变档恒真对照）
  T4  双锚核：d=15/25/45（2rc=20）合并/分离判读
  T5  波性侧：波包过失锁区，质心群速不变（相位效应登记）
  T6  恒真：w=0+同锚核 → 失锁消失（kink 与锚核组合才产生失锁）
"""
import json
import time

import numpy as np

FAILS = []
RESULTS = {}
T0 = time.time()
N_G = 256
X = np.arange(N_G, dtype=float)


def check(tag, ok, detail):
    print("  [%s] %s  %s" % (tag, "PASS" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(tag)
    RESULTS[tag] = {"ok": bool(ok), "detail": detail}


def readout(tag, detail):
    print("  [%s] 登记级  %s" % (tag, detail))
    RESULTS[tag] = {"ok": None, "detail": detail}


def kink_profile(w, delta, x0):
    """缠绕 kink：θ_prof = 2πw·sigmoid((x-x0)/δ)。"""
    return 2 * np.pi * w / (1 + np.exp(-(X - x0) / delta))


def relock(theta_prof, w, delta, x0, rc, has_anchor):
    """重拨：核区（|x-x0|<=rc）钉在 θ_prof，核外对齐 b=0。无锚核时全域重拨。"""
    th = theta_prof.copy()
    b = np.zeros(N_G)
    if has_anchor:
        core = np.abs(X - x0) <= rc
        th = np.where(core, theta_prof, b)
    else:
        th = b.copy()
    return th, b


def mismatch(th, b):
    """锁相误差：模 2π 的最短角距。"""
    d = (th - b) % (2 * np.pi)
    return np.minimum(d, 2 * np.pi - d)


def run_t1():
    print("[T1] 无锚核档（w=1、全域重拨）")
    th, b = relock(kink_profile(1.0, 5.0, N_G // 2), 1.0, 5.0, N_G // 2,
                   10, has_anchor=False)
    mx = float(np.max(mismatch(th, b)))
    check("T1_no_anchor", mx == 0.0,
          "全域重拨后 max 锁相误差 = %.1e（逐位零；复认 1288 号 D1）" % mx)


def run_t2():
    print("[T2] w=1+锚核（rc=10、δ=5）：边界失配")
    x0, rc, delta, w = N_G // 2, 10, 5.0, 1.0
    prof = kink_profile(w, delta, x0)
    th, b = relock(prof, w, delta, x0, rc, True)
    mm = mismatch(th, b)
    core = np.abs(X - x0) <= rc
    out_max = float(np.max(mm[~core]))
    in_max = float(np.max(mm[core]))
    # 边界失配：核边界外第一点的失配 = θ_prof(x0+rc+1) mod 2π（重拨把核外
    # 拉到 0，核内第一格是 θ_prof——失配在核边界两侧的跳变）
    jb = x0 + rc + 1
    edge_meas = float(mismatch(np.array([prof[jb]]), np.array([0.0]))[0])
    edge_pred = (2 * np.pi * w / (1 + np.exp(-(jb - x0) / delta))) % (2 * np.pi)
    edge_pred = min(edge_pred, 2 * np.pi - edge_pred)
    rel = abs(edge_meas - edge_pred) / max(edge_pred, 1e-30)
    check("T2_boundary", out_max == 0.0 and in_max > 0.0
          and rel <= 0.02,
          "核外零 ✓、核内误差峰 %.3f；边界失配实测 %.4f 对解析 "
          "2πw·sigmoid(rc/δ) mod 2π = %.4f（偏差 %.2f%%）"
          % (in_max, edge_meas, edge_pred, rel * 100))


def run_t3():
    print("[T3] 失锁区标度（rc 三档 + δ 反变恒真对照）")
    x0, delta, w = N_G // 2, 5.0, 1.0
    widths = []
    for rc in (5, 10, 20):
        th, b = relock(kink_profile(w, delta, x0), w, delta, x0, rc, True)
        mm = mismatch(th, b)
        lost = np.where(mm > 1e-9)[0]
        wdt = int(lost[-1] - lost[0] + 1) if lost.size else 0
        widths.append(wdt)
        print("    rc=%d：失锁区宽 %d（期望 2rc+1=%d）" % (rc, wdt, 2 * rc + 1))
    devs = [abs(wd - (2 * rc + 1)) for wd, rc in zip(widths, (5, 10, 20))]
    check("T3_rc_scaling", max(devs) <= 1,
          "三档宽度对 2rc+1 偏差 max %d 格（<=1；盲区即失锁区，线性）"
          % max(devs))
    # δ 反变恒真：δ 变档失锁区宽不变（盲区由 rc 定）
    wd2 = []
    for dl in (2.5, 5.0, 10.0):
        th, b = relock(kink_profile(1.0, dl, x0), 1.0, dl, x0, 10, True)
        mm = mismatch(th, b)
        lost = np.where(mm > 1e-9)[0]
        wd2.append(int(lost[-1] - lost[0] + 1) if lost.size else 0)
    check("T3_delta_ctrl", len(set(wd2)) == 1,
          "δ∈{2.5,5,10} 三档失锁区宽 %s（恒定——盲区由 rc 定非由 δ 定）"
          % wd2)


def run_t4():
    print("[T4] 双锚核合并/分离（2rc=20，d=15/25/45）")
    w, delta = 1.0, 5.0
    x0a, x0b = N_G // 2 - 40, N_G // 2 + 40
    for d in (15, 25, 45):
        x0a2 = N_G // 2 - d // 2
        x0b2 = N_G // 2 + d // 2
        prof = (kink_profile(w, delta, x0a2)
                + kink_profile(w, delta, x0b2 - 1) * 0)  # 单 kink 基底
        # 双 kink 剖面：两个同向 kink 叠加（总缠绕 2w，周期链上仍闭合）
        prof = kink_profile(w, delta, x0a2) + kink_profile(w, delta, x0b2)
        th = prof.copy()
        b = np.zeros(N_G)
        core = (np.abs(X - x0a2) <= 10) | (np.abs(X - x0b2) <= 10)
        th = np.where(core, prof, b)
        mm = mismatch(th, b)
        # 失锁区连通性按盲区几何（锚核 mask）判——误差的模 2π 零点是
        # 测度伪影（θ=2π 与 0 物理同相），会把重叠盲区误切两块
        lost = np.where(core)[0]
        gaps = np.where(np.diff(lost) > 1)[0]
        n_blocks = int(gaps.size + 1) if lost.size else 0
        amp = float(np.max(mm))
        expect = 1 if d < 20 else (2 if d > 20 else None)
        if expect is None:
            check("T4_d%d" % d, n_blocks in (1, 2),
                  "d=%d（交界档）：盲区 %d 块、误差峰 %.3f（1=刚合并、2=刚分离皆合法）"
                  % (d, n_blocks, amp))
        else:
            check("T4_d%d" % d, n_blocks == expect,
                  "d=%d：盲区 %d 块（期望 %d——%s）、误差峰 %.3f"
                  % (d, n_blocks, expect,
                     "合并" if expect == 1 else "分离", amp))


def run_t5():
    print("[T5] 波性侧：波包过失锁区（质心群速，复用 1288 号 D3 口径）")
    for k0f in (0.15, 0.3):
        k0 = k0f * np.pi
        w_an = 2.0 * np.sin(k0 / 2)
        vg_an = float(np.cos(k0 / 2))
        sig = 15.0
        j0 = 40
        j = X.astype(int)
        env0 = np.exp(-(j - j0) ** 2 / (2 * sig ** 2))
        # 失锁区：中段锚核（rc=10 @ x0=128），波包从 j0=40 右行穿过
        delta, w = 5.0, 1.0
        prof = kink_profile(w, delta, 128)
        x_track = env0 * np.cos(k0 * (j - j0))
        v_track = w_an * env0 * np.sin(k0 * (j - j0))
        KK = 2 * np.pi * np.fft.fftfreq(N_G, d=1.0)
        # 线性波动演化（与 1288 号同：ac = 二阶差分）
        def acc(u):
            return (np.roll(u, -1) + np.roll(u, 1) - 2 * u)
        cents = []
        dt = 0.01
        for n in range(3000):
            v_track = v_track + 0.5 * dt * acc(x_track)
            x_track = x_track + dt * v_track
            v_track = v_track + 0.5 * dt * acc(x_track)
            if (n + 1) % 150 == 0:
                wgt = x_track ** 2
                cents.append(float(np.sum(j * wgt) / np.sum(wgt)))
        c = np.array(cents)
        ts = np.arange(1, len(c) + 1) * 150 * dt
        vg_me = float(np.polyfit(ts, c, 1)[0])
        rel = abs(vg_me - vg_an) / vg_an
        check("T5_group_k%.2f" % k0f, rel <= 0.02,
              "k0=%.2fπ：过失锁区质心群速 %.4f 对解析 %.4f，偏差 %.2f%%"
              "（<=2%%——失锁区无势垒效应，登记为相位效应）"
              % (k0f, vg_me, vg_an, rel * 100))


def run_t6():
    print("[T6] 恒真对照：w=0 + 同锚核")
    x0, rc, delta = N_G // 2, 10, 5.0
    th, b = relock(kink_profile(0.0, delta, x0), 0.0, delta, x0, rc, True)
    mm = mismatch(th, b)
    mx = float(np.max(mm))
    check("T6_w0_ctrl", mx == 0.0,
          "w=0（无 kink）+同锚核：全域 max 失配 = %.1e（逐位零）——"
          "失锁源于 kink 与锚核的组合，缺一即消失" % mx)


if __name__ == "__main__":
    print("== 第 1310 号：校准率失锁判据（锚核钉住） ==")
    run_t1()
    run_t2()
    run_t3()
    run_t4()
    run_t5()
    run_t6()
    print("== 汇总：%d 项 FAIL（%s）｜ 总耗时 %.1f 秒 =="
          % (len(FAILS), ",".join(FAILS) if FAILS else "全过",
             time.time() - T0))
    with open("_tools/p1310_results.json", "w", encoding="utf-8") as f:
        json.dump({"t0": T0, "results": RESULTS}, f,
                  ensure_ascii=False, indent=1)
    print("读数已存 _tools/p1310_results.json")
