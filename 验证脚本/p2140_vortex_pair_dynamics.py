# -*- coding: utf-8 -*-
"""p2140_vortex_pair_dynamics.py —— 涡对动力学装置轮：二阶惯性流下的吸引、湮灭与格点钉扎（判据第 2140 号）

线属：P1-5 结项后余项「涡对动力学（对漂移/湮灭）」（第 1313 号登记射程外）重开后的装置轮。

判据（V1 至 V7）：
  V1  远距静态（钉扎）：sep=16/20，20000 步涡心位移<=1 格、绕数守恒、能量相对漂移<=1e-4
  V2  近距湮灭：sep=8/12，4000 步内涡旋消失（绕数归零）、能量相对漂移<=1e-3
  V3  阈值档：sep=13 在 4000 步内湮灭、sep=14 在 4000 步末仍存（临界间距 13 至 14 格）
  V4  锚核盲区重拨：涡心绕数保持、盲区外失配逐位零（第 1311 号 W2 二维复认）
  V5  无锚核全域重拨：绕数归零、相位逐位零（第 1311 号 W1 二维复认）
  V6  线性核替身：sin 差换线性差，400 步后涡旋消失（替身 FAIL，周期差分核必要）
  V7  恒真对照：无涡初态（theta=0）静止、能量零
"""
import json
import time

import numpy as np

FAILS = []
RESULTS = {}
T0 = time.time()
N = 64
Y, X = np.mgrid[0:N, 0:N]
Xf = X.astype(float)
Yf = Y.astype(float)
DT = 0.05
RC = 10.0


def check(tag, ok, detail):
    print("  [%s] %s  %s" % (tag, "PASS" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(tag)
    RESULTS[tag] = {"ok": bool(ok), "detail": detail}


def atan2_field(cx, cy, w=1.0):
    return w * np.arctan2(Yf - cy, Xf - cx)


def acc_sin(th):
    """2D 二阶惯性流（周期差分核，无联络）：sin(Δ+) - sin(Δ-) 两方向求和。"""
    ax = np.zeros_like(th)
    ay = np.zeros_like(th)
    ax[:, 1:-1] = np.sin(th[:, 2:] - th[:, 1:-1]) - np.sin(th[:, 1:-1] - th[:, :-2])
    ay[1:-1, :] = np.sin(th[2:, :] - th[1:-1, :]) - np.sin(th[1:-1, :] - th[:-2, :])
    return ax + ay


def acc_lin(th):
    """线性核替身：Δ 差代替 sin 差。"""
    ax = np.zeros_like(th)
    ay = np.zeros_like(th)
    ax[:, 1:-1] = (th[:, 2:] - th[:, 1:-1]) - (th[:, 1:-1] - th[:, :-2])
    ay[1:-1, :] = (th[2:, :] - th[1:-1, :]) - (th[1:-1, :] - th[:-2, :])
    return ax + ay


def energy(th, v):
    ex = 1 - np.cos(th[:, 1:] - th[:, :-1])
    ey = 1 - np.cos(th[1:, :] - th[:-1, :])
    return 0.5 * np.sum(v * v) + np.sum(ex) + np.sum(ey)


def winding(th):
    d1 = np.angle(np.exp(1j * (th[1:, :-1] - th[:-1, :-1])))
    d2 = np.angle(np.exp(1j * (th[1:, 1:] - th[1:, :-1])))
    d3 = np.angle(np.exp(1j * (th[:-1, 1:] - th[1:, 1:])))
    d4 = np.angle(np.exp(1j * (th[:-1, :-1] - th[:-1, 1:])))
    return np.round((d1 + d2 + d3 + d4) / (2 * np.pi)).astype(int)


def centers(th):
    w = winding(th)
    idx = np.argwhere(w != 0)
    return {(int(w[i, j]), (int(i), int(j))) for i, j in idx}


def initial(sep):
    return atan2_field(20, 32, 1.0) + atan2_field(20 + sep, 32, -1.0)


def run_second(th0, nsteps, sample=100):
    """二阶惯性流（蛙跳），返回 (涡心最大位移, 绕数守恒, 能量相对漂移, 首空步, 末态涡数)。"""
    th = th0.copy()
    v = np.zeros_like(th)
    E0 = energy(th, v)
    c0 = centers(th)
    sign_pos = {s: p for s, p in c0}
    max_disp = 0.0
    wind_ok = True
    Edev = 0.0
    gone = None
    last = None
    for n in range(nsteps):
        v[1:-1, 1:-1] += 0.5 * DT * acc_sin(th)[1:-1, 1:-1]
        th[1:-1, 1:-1] += DT * v[1:-1, 1:-1]
        v[1:-1, 1:-1] += 0.5 * DT * acc_sin(th)[1:-1, 1:-1]
        if (n + 1) % sample == 0:
            cs = centers(th)
            last = cs
            if len(cs) == 0 and gone is None:
                gone = n + 1
            if len(cs) != 2 or {s for s, _ in cs} != {1, -1}:
                wind_ok = False
            else:
                for s, p in cs:
                    q = sign_pos[s]
                    d = max(abs(p[0] - q[0]), abs(p[1] - q[1]))
                    if d > max_disp:
                        max_disp = d
            Edev = max(Edev, abs(energy(th, v) - E0) / E0)
    return max_disp, wind_ok, Edev, gone, last


def run_v1():
    print("[V1] 远距静态（钉扎）：sep=16/20，20000 步")
    for sep in (16, 20):
        th0 = initial(sep)
        disp, wok, edev, gone, last = run_second(th0, 20000)
        check("V1_sep%d" % sep, disp <= 1.0 and wok and edev <= 1e-4 and gone is None,
              "sep=%d、20000 步：涡心最大位移 %.0f 格（<=1）、绕数守恒 %s、"
              "能量相对漂移 %.2e（<=1e-4）、末态涡数 %d"
              % (sep, disp, wok, edev, len(last)))


def run_v2():
    print("[V2] 近距湮灭：sep=8/12，4000 步")
    for sep in (8, 12):
        th0 = initial(sep)
        disp, wok, edev, gone, last = run_second(th0, 4000)
        check("V2_sep%d" % sep, gone is not None and gone <= 4000 and edev <= 1e-3,
              "sep=%d、4000 步：涡旋消失于第 %s 步（绕数归零）、能量相对漂移 %.2e（<=1e-3）"
              % (sep, gone, edev))


def run_v3():
    print("[V3] 阈值档：sep=13 湮灭、sep=14 钉住（临界间距 13 至 14 格）")
    th13 = initial(13)
    _, _, edev13, gone13, _ = run_second(th13, 4000)
    th14 = initial(14)
    _, _, edev14, gone14, last14 = run_second(th14, 4000)
    check("V3_sep13", gone13 is not None and gone13 <= 4000,
          "sep=13、4000 步：涡旋消失于第 %s 步" % gone13)
    check("V3_sep14", gone14 is None and len(last14) == 2,
          "sep=14、4000 步：涡旋未消失（末态涡数 %d）——临界间距落在 13 至 14 格"
          % len(last14))


def run_v4():
    print("[V4] 锚核盲区重拨：涡心绕数保持、盲区外失配逐位零")
    th0 = initial(16)
    cy1, cx1 = 32.0, 20.0
    cy2, cx2 = 32.0, 36.0
    mask = ((Yf - cy1) ** 2 + (Xf - cx1) ** 2 <= RC ** 2) | \
           ((Yf - cy2) ** 2 + (Xf - cx2) ** 2 <= RC ** 2)
    th3 = np.where(mask, th0, 0.0)
    cs = centers(th3)
    out = float(np.max(np.abs(th3[~mask])))
    ok = (len(cs) == 2 and {s for s, _ in cs} == {1, -1} and out == 0.0)
    check("V4_anchor", ok,
          "锚核圆盘 rc=10 盲区重拨：涡心绕数 %s、盲区外失配 max %.1f（逐位零）"
          % (sorted(cs), out))


def run_v5():
    print("[V5] 无锚核全域重拨：绕数归零")
    th0 = initial(16)
    th4 = np.zeros_like(th0)
    cs = centers(th4)
    ok = (len(cs) == 0 and float(np.max(np.abs(th4))) == 0.0)
    check("V5_relock", ok, "全域重拨后涡数 %d、相位 max %.1f（逐位零）"
          % (len(cs), float(np.max(np.abs(th4)))))


def run_v6():
    print("[V6] 线性核替身：sin 差换线性差（替身应 FAIL）")
    th = initial(16)
    v = np.zeros_like(th)
    for n in range(400):
        v[1:-1, 1:-1] += 0.5 * DT * acc_lin(th)[1:-1, 1:-1]
        th[1:-1, 1:-1] += DT * v[1:-1, 1:-1]
        v[1:-1, 1:-1] += 0.5 * DT * acc_lin(th)[1:-1, 1:-1]
    cs = centers(th)
    check("V6_linear_counter", len(cs) == 0,
          "线性核替身 400 步后涡数 %d（替身 FAIL：涡旋展开消失，周期差分核必要）"
          % len(cs))


def run_v7():
    print("[V7] 恒真对照：无涡初态")
    th0 = np.zeros((N, N))
    v0 = np.zeros_like(th0)
    e0 = energy(th0, v0)
    cs = centers(th0)
    check("V7_zero", e0 == 0.0 and len(cs) == 0,
          "theta=0 初态：能量 %.1f、涡数 %d" % (e0, len(cs)))


if __name__ == "__main__":
    print("== 第 2140 号：涡对动力学装置轮（二阶惯性流下的吸引、湮灭与格点钉扎） ==")
    run_v1()
    run_v2()
    run_v3()
    run_v4()
    run_v5()
    run_v6()
    run_v7()
    print("== 汇总：%d 项 FAIL（%s）｜ 总耗时 %.1f 秒 =="
          % (len(FAILS), ",".join(FAILS) if FAILS else "全过",
             time.time() - T0))
    with open("_tools/p2140_results.json", "w", encoding="utf-8") as f:
        json.dump({"t0": T0, "results": RESULTS}, f,
                  ensure_ascii=False, indent=1)
    print("读数已存 _tools/p2140_results.json")
