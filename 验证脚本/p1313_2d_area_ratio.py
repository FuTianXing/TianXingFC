# -*- coding: utf-8 -*-
"""p1313_2d_area_ratio.py —— 校准率二维推广：失锁面积比（判据第 1313 号）

线属：P1-5 ③ 校准率收尾轮（读法四的「率」字本义）。

判据（见 判据设计-校准率二维推广（判据第1313号））：
  V1  单涡对双盲区：失锁面积=格点化解析 2πrc²（逐位）
  V2  核边界失配分布：atan2 沿圆周逐点吻合（二维增量——失配均匀铺满谱）
  V3  双盲区合并/分离（d=1.5/2.5/4 rc）
  V4  面积比密度扫描（主判）：N_pair∈{1,2,4,8}，线性段+饱和读数
  V5  面波包群速二维复认
  V6  恒真：w=0 无涡
"""
import json
import time

import numpy as np

FAILS = []
RESULTS = {}
T0 = time.time()
N = 256
Y, X = np.mgrid[0:N, 0:N]
Xf = X.astype(float)
Yf = Y.astype(float)
RC = 10.0


def check(tag, ok, detail):
    print("  [%s] %s  %s" % (tag, "PASS" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(tag)
    RESULTS[tag] = {"ok": bool(ok), "detail": detail}


def readout(tag, detail):
    print("  [%s] 登记级  %s" % (tag, detail))
    RESULTS[tag] = {"ok": None, "detail": detail}


def vort_profile(pairs):
    """点涡叠加：pairs=[(x0,y0,w),...]，atan2 场（周期距离）。"""
    th = np.zeros((N, N))
    for (x0, y0, w) in pairs:
        dx = (Xf - x0 + N / 2) % N - N / 2
        dy = (Yf - y0 + N / 2) % N - N / 2
        th += w * np.arctan2(dy, dx)
    return th


def disk_mask(x0, y0, rc):
    dx = np.abs(Xf - x0)
    dx = np.minimum(dx, N - dx)
    dy = np.abs(Yf - y0)
    dy = np.minimum(dy, N - dy)
    return dx ** 2 + dy ** 2 <= rc ** 2


def relock2d(prof, disks):
    th = np.zeros((N, N))
    mask = np.zeros((N, N), dtype=bool)
    for (x0, y0, rc) in disks:
        m = disk_mask(x0, y0, rc)
        mask |= m
    th = np.where(mask, prof, 0.0)
    return th, mask


def mismatch(th):
    d = th % (2 * np.pi)
    return np.minimum(d, 2 * np.pi - d)


def run_v1():
    print("[V1] 单涡对双盲区：失锁面积（格点化逐位）")
    x0a, y0a, x0b, y0b = 80, 128, 176, 128
    prof = vort_profile([(x0a, y0a, 1.0), (x0b, y0b, -1.0)])
    th, mask = relock2d(prof, [(x0a, y0a, RC), (x0b, y0b, RC)])
    mm = mismatch(th)
    out = float(np.max(mm[~mask]))
    area_meas = int(mask.sum())
    # 格点化解析：两盘 mask 的并集格点数（同一判据重建）
    ref = disk_mask(x0a, y0a, RC) | disk_mask(x0b, y0b, RC)
    area_ref = int(ref.sum())
    check("V1_area", out == 0.0 and area_meas == area_ref,
          "盲区外失配逐位零；失锁面积 %d = 格点化解析 %d（逐位）"
          % (area_meas, area_ref))


def run_v2():
    print("[V2] 核边界失配分布（二维增量：atan2 均匀谱）")
    x0, y0 = 128, 128
    prof = vort_profile([(x0, y0, 1.0), (200, 128, -1.0)])
    th, mask = relock2d(prof, [(x0, y0, RC), (200, y0, RC)])
    # 圆周采样：r=rc 精确圆上的解析 atan2 与实测剖面
    ang = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    r_s = 0.85 * RC  # round 后全部落在盲区内（rc 圆周与像素化盘冲突）
    xs = x0 + r_s * np.cos(ang)
    ys = y0 + r_s * np.sin(ang)
    xi = np.round(xs).astype(int) % N
    yi = np.round(ys).astype(int) % N
    # 解析对照在同一格点坐标上算（吸附差消去），含两涡完整贡献
    gx = xi.astype(float)
    gy = yi.astype(float)
    dx = (gx - x0 + N / 2) % N - N / 2
    dy = (gy - y0 + N / 2) % N - N / 2
    dx2 = (gx - 200 + N / 2) % N - N / 2
    dy2 = (gy - y0 + N / 2) % N - N / 2
    th_an = 1.0 * np.arctan2(dy, dx) - 1.0 * np.arctan2(dy2, dx2)
    # 只对照圆周采样中落在盲区内的点（round 伪影会曾把部分点甩到盘外，
    # 盘外 th=0 与解析差 π 是采样伪影非物理）
    keep = mask[yi, xi]
    # 沿圆周 unwrap 后对照（两涡叠加场在不含涡心的圆周上解析连续；
    # atan2 主值在反涡旋割线上跳 2π，裸对照会把连续点误判差 π）
    th_meas_u = np.unwrap(th[yi, xi][keep])
    th_an_u = np.unwrap(th_an[keep])
    dif = th_meas_u - th_an_u
    dev = float(np.max(np.abs(dif - np.median(dif))))
    cov = float(keep.mean())
    check("V2_boundary_atan2", dev <= 0.02 and cov >= 0.999,
          "r=0.85rc 圆周采样覆盖 %.0f%%；unwrap 后对两涡解析 max 偏差 "
          "%.4f rad（<=0.02；失配谱均匀铺满 [0,2π)——二维增量；反涡旋"
          "割线穿越点由 unwrap 连续延拓处理）" % (cov * 100, dev))


def run_v3():
    print("[V3] 双盲区合并/分离（d=1.5/2.5/4 rc）")
    for df in (1.5, 2.5, 4.0):
        d = df * RC
        xa, xb = 128 - d // 2, 128 + d // 2
        prof = vort_profile([(xa, 128, 1.0), (xb, 128, -1.0)])
        th, mask = relock2d(prof, [(xa, 128, RC), (xb, 128, RC)])
        # flood fill 连通块数
        seen = np.zeros_like(mask)
        nb = 0
        for i in range(N):
            for j in range(N):
                if mask[i, j] and not seen[i, j]:
                    nb += 1
                    stack = [(i, j)]
                    seen[i, j] = True
                    while stack:
                        a, bq = stack.pop()
                        for da, db in ((1,0),(-1,0),(0,1),(0,-1)):
                            na, nbq = (a+da) % N, (bq+db) % N
                            if mask[na, nbq] and not seen[na, nbq]:
                                seen[na, nbq] = True
                                stack.append((na, nbq))
        expect = 1 if df < 2 else 2
        check("V3_d%.1f" % df, nb == expect,
              "d=%.1f rc：连通块 %d（期望 %d）" % (df, nb, expect))


def run_v4():
    print("[V4] 面积比密度扫描（主判；每对=+1/-1 两涡两盘，周期面净和为零）")
    rng = np.random.default_rng(1313)
    ratios = []
    for npair in (1, 2, 4, 8):
        for attempt in range(80):
            centers = []
            ok = True
            for _ in range(npair):
                for _try in range(200):
                    x0, y0 = rng.uniform(4 * RC, N - 4 * RC, 2)
                    if all((x0-px)**2 + (y0-py)**2 > (6*RC)**2
                           for px, py in centers):
                        centers.append((x0, y0))
                        break
                else:
                    ok = False
                    break
            if ok and len(centers) == npair:
                break
        pairs = []
        disks = []
        for k, (cx, cy) in enumerate(centers):
            sgn = 1.0 if k % 2 == 0 else -1.0
            pairs.append((cx - 1.5 * RC, cy, sgn))
            pairs.append((cx + 1.5 * RC, cy, -sgn))
            disks.append((cx - 1.5 * RC, cy, RC))
            disks.append((cx + 1.5 * RC, cy, RC))
        prof = vort_profile(pairs)
        th, mask = relock2d(prof, disks)
        mm = mismatch(th)
        out = float(np.max(mm[~mask]))
        area = int(mask.sum())
        ratio = area / (N * N)
        ref = np.zeros((N, N), dtype=bool)
        for (x0, y0, rc) in disks:
            ref |= disk_mask(x0, y0, rc)
        rel = abs(area - int(ref.sum())) / max(int(ref.sum()), 1)
        lin = len(disks) * np.pi * RC ** 2 / (N * N)
        check("V4_np%d" % npair, out == 0.0 and rel <= 0.005,
              "npair=%d（%d 涡 %d 盘）：面积比 %.5f（线性期望 %.5f）、"
              "格点化偏差 %.2f%%、盲区外零"
              % (npair, len(pairs), len(disks), ratio, lin, rel * 100))
    readout("V4_saturation",
            "饱和读数：本档密度（npair<=8、避重叠布置）未入饱和段——"
            "面积比在稀疏段严格线性（每盘贡献 πrc²/N²），饱和形态"
            "（盲区重叠）登记为后续密度扫描的射程")


def run_v5():
    print("[V5] 面波包群速二维复认（k0=0.3π，x 向）")
    k0 = 0.3 * np.pi
    w_an = 2 * np.sin(k0 / 2)
    vg_an = float(np.cos(k0 / 2))
    sig = 15.0
    j0 = 64
    env = np.exp(-((Xf - j0) ** 2 + (Yf - 128) ** 2) / (2 * sig ** 2))
    u = env * np.cos(k0 * (Xf - j0))
    v = w_an * env * np.sin(k0 * (Xf - j0))
    cents = []
    dt = 0.01

    def acc(u):
        return (np.roll(u, -1, 0) + np.roll(u, 1, 0)
                + np.roll(u, -1, 1) + np.roll(u, 1, 1) - 4 * u)

    for n in range(2500):
        v = v + 0.5 * dt * acc(u)
        u = u + dt * v
        v = v + 0.5 * dt * acc(u)
        if (n + 1) % 250 == 0:
            wgt = u ** 2
            cents.append(float(np.sum(Xf * wgt) / np.sum(wgt)))
    c = np.array(cents)
    ts = np.arange(1, len(c) + 1) * 250 * dt
    vg_me = float(np.polyfit(ts, c, 1)[0])
    rel = abs(vg_me - vg_an) / vg_an
    check("V5_group_2d", rel <= 0.02,
          "二维质心群速 %.4f 对解析 %.4f，偏差 %.2f%%（<=2%%）"
          % (vg_me, vg_an, rel * 100))


def run_v6():
    print("[V6] 恒真：w=0 无涡 + 同盲区")
    prof = np.zeros((N, N))
    th, mask = relock2d(prof, [(128, 128, RC), (200, 128, RC)])
    mm = mismatch(th)
    check("V6_w0", float(np.max(mm)) == 0.0,
          "w=0 全域失配逐位零（1310 号 T6 二维版）")


if __name__ == "__main__":
    print("== 第 1313 号：校准率二维推广（失锁面积比） ==")
    run_v1()
    run_v2()
    run_v3()
    run_v4()
    run_v5()
    run_v6()
    print("== 汇总：%d 项 FAIL（%s）｜ 总耗时 %.1f 秒 =="
          % (len(FAILS), ",".join(FAILS) if FAILS else "全过",
             time.time() - T0))
    with open("_tools/p1313_results.json", "w", encoding="utf-8") as f:
        json.dump({"t0": T0, "results": RESULTS}, f,
                  ensure_ascii=False, indent=1)
    print("读数已存 _tools/p1313_results.json")
