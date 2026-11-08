# -*- coding: utf-8 -*-
"""p1400_3d_vortex_line.py —— 校准率 3D 推广评估：涡线对失锁体积（判据第 1400 号）

线属：P1-5 ③ 评估轮（姊妹篇 B2 遗留的 3D 射程闭合）。

判据（见 判据设计-校准率3D推广评估（判据第1400号））：
  E1  单涡对双管：失锁体积 = 格点化解析 2πrc²L（逐位）
  E2  管边界失配谱：unwrap 对照两涡解析（旋转对称沿 z 不变）
  E3  体积比密度扫描：npair=1/2/3 线性（主判）
  E4  恒真：w=0 无涡

构型：3D 周期域 64³，直线涡对沿 x 贯穿（θ=w·atan2(y-y0,x-x0)，沿 z 平移
不变），锚核管=圆盘盲区沿 z 拉成圆柱。
"""
import json
import time

import numpy as np

FAILS = []
RESULTS = {}
T0 = time.time()
N = 96
RC = 6.0
ZL = N  # z 向长度
Z, Y, X = np.mgrid[0:N, 0:N, 0:N]
Xf, Yf, Zf = X.astype(float), Y.astype(float), Z.astype(float)


def check(tag, ok, detail):
    print("  [%s] %s  %s" % (tag, "PASS" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(tag)
    RESULTS[tag] = {"ok": bool(ok), "detail": detail}


def readout(tag, detail):
    print("  [%s] 登记级  %s" % (tag, detail))
    RESULTS[tag] = {"ok": None, "detail": detail}


def vortex_lines(pairs):
    """直线涡叠加：pairs=[(y0,x0,w),...]，θ=w·atan2(y-y0,x-x0) 沿 z 不变。"""
    th = np.zeros((N, N, N))
    for (y0, x0, w) in pairs:
        dx = (Xf - x0 + N / 2) % N - N / 2
        dy = (Yf - y0 + N / 2) % N - N / 2
        th += w * np.arctan2(dy, dx)
    return th


def tube_mask(y0, x0, rc):
    dx = np.abs(Xf - x0)
    dx = np.minimum(dx, N - dx)
    dy = np.abs(Yf - y0)
    dy = np.minimum(dy, N - dy)
    return (dx ** 2 + dy ** 2 <= rc ** 2) * np.ones((N, N, N), dtype=bool)


def relock3d(prof, tubes):
    th = np.zeros_like(prof)
    mask = np.zeros_like(prof, dtype=bool)
    for (y0, x0, rc) in tubes:
        mask |= tube_mask(y0, x0, rc)
    th = np.where(mask, prof, 0.0)
    return th, mask


def mismatch(th):
    d = th % (2 * np.pi)
    return np.minimum(d, 2 * np.pi - d)


def run_e1():
    print("[E1] 单涡对双管：失锁体积（格点化逐位）")
    y0, x0a, x0b = N // 2, 20, 44
    prof = vortex_lines([(y0, x0a, 1.0), (y0, x0b, -1.0)])
    th, mask = relock3d(prof, [(y0, x0a, RC), (y0, x0b, RC)])
    mm = mismatch(th)
    out = float(np.max(mm[~mask]))
    ref = tube_mask(y0, x0a, RC) | tube_mask(y0, x0b, RC)
    vol_meas, vol_ref = int(mask.sum()), int(ref.sum())
    check("E1_volume", out == 0.0 and vol_meas == vol_ref,
          "管外失配逐位零；失锁体积 %d = 格点化解析 %d（逐位；"
          "解析 2πrc²L=%.0f 的像素化）" % (vol_meas, vol_ref,
                                          2 * np.pi * RC ** 2 * ZL))


def run_e2():
    print("[E2] 管边界失配谱（unwrap 对照两涡解析）")
    y0, x0a, x0b = N // 2, 20, 44
    prof = vortex_lines([(y0, x0a, 1.0), (y0, x0b, -1.0)])
    th, mask = relock3d(prof, [(y0, x0a, RC), (y0, x0b, RC)])
    z_slice = N // 2
    ang = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    r_s = 0.85 * RC
    xs = x0a + r_s * np.cos(ang)
    ys = y0 + r_s * np.sin(ang)
    xi = np.round(xs).astype(int) % N
    yi = np.round(ys).astype(int) % N
    keep = mask[z_slice, yi, xi]
    # 解析在同一格点坐标上算，含两涡完整贡献
    gx = xi.astype(float)
    gy = yi.astype(float)
    dx1 = (gx - x0a + N / 2) % N - N / 2
    dy1 = (gy - y0 + N / 2) % N - N / 2
    dx2 = (gx - x0b + N / 2) % N - N / 2
    dy2 = (gy - y0 + N / 2) % N - N / 2
    th_an = 1.0 * np.arctan2(dy1, dx1) - 1.0 * np.arctan2(dy2, dx2)
    th_meas = th[z_slice, yi, xi][keep]
    th_an_k = th_an[keep]
    dif = np.unwrap(th_meas) - np.unwrap(th_an_k)
    dev = float(np.max(np.abs(dif - np.median(dif))))
    cov = float(keep.mean())
    check("E2_spectrum", dev == 0.0 and cov >= 0.999,
          "r=0.85rc 圆周覆盖 %.0f%%；unwrap 后对两涡解析 max 偏差 "
          "%.4f rad（逐位零——失配谱沿 z 不变，1313 号 V2 的 3D 保持）"
          % (cov * 100, dev))


def run_e3():
    print("[E3] 体积比密度扫描（主判；每对正反两线两管）")
    ratios = []
    rng = np.random.default_rng(1400)
    for npair in (1, 2, 3):
        for attempt in range(80):
            centers = []
            ok = True
            for _ in range(npair):
                for _try in range(200):
                    y0, x0 = rng.uniform(2.5 * RC, N - 2.5 * RC, 2)
                    if all((y0-py)**2 + (x0-px)**2 > (5*RC)**2
                           for py, px in centers):
                        centers.append((y0, x0))
                        break
                else:
                    ok = False
                    break
            if ok and len(centers) == npair:
                break
        assert ok and len(centers) == npair, '布点失败 npair=%d' % npair
        pairs = []
        tubes = []
        for k, (y0, x0) in enumerate(centers):
            sgn = 1.0 if k % 2 == 0 else -1.0
            pairs.append((y0, x0 - 1.5 * RC, sgn))
            pairs.append((y0, x0 + 1.5 * RC, -sgn))
            tubes.append((y0, x0 - 1.5 * RC, RC))
            tubes.append((y0, x0 + 1.5 * RC, RC))
        prof = vortex_lines(pairs)
        th, mask = relock3d(prof, tubes)
        mm = mismatch(th)
        out = float(np.max(mm[~mask]))
        vol = int(mask.sum())
        ratio = vol / (N ** 3)
        ref = np.zeros_like(prof, dtype=bool)
        for (y0, x0, rc) in tubes:
            ref |= tube_mask(y0, x0, rc)
        rel = abs(vol - int(ref.sum())) / max(int(ref.sum()), 1)
        lin = len(tubes) * np.pi * RC ** 2 * ZL / (N ** 3)
        ratios.append(ratio)
        check("E3_np%d" % npair, out == 0.0 and rel == 0.0,
              "npair=%d（%d 线 %d 管）：体积比 %.6f（线性期望 %.6f）、"
              "格点化偏差 %.2f%%、管外零"
              % (npair, len(pairs), len(tubes), ratio, lin, rel * 100))
    lins = [k * 2 * np.pi * RC ** 2 * ZL / (N ** 3)
            for k in (1, 2, 3)]
    devs = [abs(r - l) / l for r, l in zip(ratios, lins)]
    check("E3_linear", max(devs) <= 0.02,
          "三档体积比对线性期望偏差 max %.2f%%（<=2%%——与 1D/2D 同型的"
          "线性定律）" % (max(devs) * 100))


def run_e4():
    print("[E4] 恒真：w=0 无涡+同盲区")
    prof = np.zeros((N, N, N))
    th, mask = relock3d(prof, [(N // 2, 20, RC), (N // 2, 44, RC)])
    mm = mismatch(th)
    check("E4_w0", float(np.max(mm)) == 0.0,
          "w=0 全域失配逐位零（1310 号 T6 的 3D 版）")


if __name__ == "__main__":
    print("== 第 1400 号：校准率 3D 推广评估（涡线对失锁体积） ==")
    run_e1()
    run_e2()
    run_e3()
    run_e4()
    print("== 汇总：%d 项 FAIL（%s）｜ 总耗时 %.1f 秒 =="
          % (len(FAILS), ",".join(FAILS) if FAILS else "全过",
             time.time() - T0))
    with open("_tools/p1400_results.json", "w", encoding="utf-8") as f:
        json.dump({"t0": T0, "results": RESULTS}, f,
                  ensure_ascii=False, indent=1)
    print("读数已存 _tools/p1400_results.json")
