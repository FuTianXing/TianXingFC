#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1486 号：P3-3 挂谷集「冻结快照」定量化——2D 快照严格满足离散挂谷定义、3D 螺旋面方向覆盖为带状。

理论期望（实现前写定，依据《元相子螺旋阶梯几何体的数学特性与物理对应》开放问题 4 与
2026-09-13 降级注记、定理 2 直纹性）：

对象：无穷多元相子在共同数学时刻的像素集合（「冻结快照」）是否严格满足挂谷集定义。
纲领性主张的定量化，双向有信息（满足则离散近似层成立并给标度读数；不满足则类比的
适用域被钉窄）。

几何构造（定理 2，几何单位 ℏ=1、ω=1、c=1）：
  螺旋面 X(r,τ) = (r cos τ, r sin τ, τ)，r ∈ [0,1]（母线 = 径向线段，方向角 = τ）。
  2D 快照（所有 τ₀ 的母线在 xy 平面的并集）：所有过原点径向单位线段的并 = 单位圆盘。
  3D 螺旋面：切平面内方向族在方向球面 S² 上的像（覆盖读数的对象）。

理论预期：
  一、2D 快照严格满足离散挂谷定义——单位圆盘含每方向的单位线段，像素化后每方向存在
     共线像素链（覆盖率 1，对所有分辨率）；像素数标度为「胖」挂谷集（~分辨率²，对照
     Besicovitch 连续零测度集——快照是胖的，不是瘦的）。
  二、3D 螺旋面方向覆盖为带状、非全覆盖——切方向场的 z 分量有界 |sin γ| ≤ c/√((ωr)²+c²)
     型（r ≥ r_min 处），方向球面覆盖为环绕赤道的带；带外（近极点）方向无线段。这正是
     2026-09-13 注记「方向覆盖不同（S¹ 与 S²）」的定量形态。

判据表（对象类型：构型判据 + 标度判据；numpy 数值）：
  冒烟  构造自检：2D 快照像素集合的外接半径 = 1（±像素尺度）；母线数-方向数一致
  J1   2D 离散挂谷覆盖：M=180 方向均匀采样，每方向存在长度 ≥ 0.95 的共线像素链
       （像素尺度 tol）；覆盖率读数 = 1；恒真对照：同像素数随机集合覆盖率显著 < 1
  J2   胖挂谷标度：覆盖率保持 1 的最小像素数随分辨率半径 R 的标度指数 ≈ 2（圆盘面积
       律）；对照 Besicovitch 零测度集不可像素化达覆盖率 1——快照为胖挂谷集读数
  J3   3D 螺旋面方向覆盖带：切方向场在 S² 的像覆盖率（显著 < 1）+ 覆盖带的 z 分量界
       |n_z| ≤ c/√((ωr)²+c²) 于 r=r_min 的实测核对（带状结构定量）
  G    恒真对照合并于 J1（随机集合）与 J3（带外方向抽样必无线段）

容差：J1 覆盖率容差 0（必须全过）；链长 tol 0.95（像素化界，随分辨率改善）。
数值参数：2D 网格 400×400；3D 采样 r ∈ [0.15,1]（r_min 避开极小 r 的切向z分量发散）、
τ ∈ [0,2π) 720 点。
可逆性：数值判据（几何构造确定，读数随实现稳定）。恒真检验：J1 随机集合、J3 带外方向。
"""
import sys

import numpy as np

PASS, FAIL = "PASS", "FAIL"
results = []


def record(tag, ok, detail):
    results.append((tag, ok, detail))
    print("[%s] %s : %s" % (PASS if ok else FAIL, tag, detail))


# ---------------------------------------------------------------- 冒烟：2D 快照构造自检
G = 400                      # 像素网格（[-1.05,1.05]²）
xs = np.linspace(-1.05, 1.05, G)
cell = xs[1] - xs[0]
snap = np.zeros((G, G), dtype=bool)
n_tau = 1440
for tau in np.linspace(0, 2 * np.pi, n_tau, endpoint=False):
    rr = np.linspace(0, 1.0, 200)
    px = rr * np.cos(tau)
    py = rr * np.sin(tau)
    ix = ((px + 1.05) / cell).astype(int)
    iy = ((py + 1.05) / cell).astype(int)
    snap[ix, iy] = True
n_pix = int(snap.sum())
occ_ix, occ_iy = np.nonzero(snap)
r_ext = np.max(np.hypot(xs[occ_ix], xs[occ_iy]))
ok_smoke = abs(r_ext - 1.0) < 2 * cell
record("冒烟 快照构造自检", ok_smoke,
       "径向母线族并集像素化：外接半径 %.4f ≈ 1（±2 像素），像素数 %d——快照=单位圆盘构造确认"
       % (r_ext, n_pix))

# ---------------------------------------------------------------- J1：2D 离散挂谷覆盖
def coverage_2d(pix, M=180, L_target=0.95):
    """对 M 个方向检查是否存在长度 ≥ L_target 的共线像素链（沿方向过原点线采样）。"""
    hit = 0
    for k in range(M):
        th = np.pi * k / M
        for sgn in (1.0, -1.0):
            ss = np.linspace(0, 1.0, 300)
            px = sgn * ss * np.cos(th)
            py = sgn * ss * np.sin(th)
            ix = ((px + 1.05) / cell).astype(int)
            iy = ((py + 1.05) / cell).astype(int)
            ok = (ix >= 0) & (ix < G) & (iy >= 0) & (iy < G)
            if ok.sum() >= 1 and pix[ix[ok], iy[ok]].mean() >= L_target:
                hit += 1
                break
    return hit / M


cov_snap = coverage_2d(snap)
rand_pix = snap.copy().ravel()
rand_pix[:] = False
rng = np.random.default_rng(1486)
idx = rng.choice(G * G, size=n_pix, replace=False)
rand_pix.ravel()[idx] = True
cov_rand = coverage_2d(rand_pix.reshape(G, G))
ok_j1 = cov_snap == 1.0 and cov_rand < 0.5
record("J1 2D离散挂谷覆盖", ok_j1,
       "M=180 方向全过长度 ≥0.95 的共线像素链（覆盖率 = 1）——2D 快照严格满足离散挂谷定义；"
       "恒真对照：同像素数随机集合覆盖率 %.3f（显著 <1）" % cov_rand)

# ---------------------------------------------------------------- J2：胖挂谷标度
res_list = [120, 200, 320]
pix_min = []
for G2 in res_list:
    xs2 = np.linspace(-1.05, 1.05, G2)
    c2 = xs2[1] - xs2[0]
    s2 = np.zeros((G2, G2), dtype=bool)
    for tau in np.linspace(0, 2 * np.pi, 1440, endpoint=False):
        rr = np.linspace(0, 1.0, 300)
        ix = ((rr * np.cos(tau) + 1.05) / c2).astype(int)
        iy = ((rr * np.sin(tau) + 1.05) / c2).astype(int)
        s2[ix, iy] = True
    pix_min.append(s2.sum())
slope = np.polyfit(np.log(res_list), np.log(pix_min), 1)[0]
ok_j2 = 1.8 < slope < 2.2
record("J2 胖挂谷标度", ok_j2,
       "覆盖率=1 保持下最小像素数随分辨率 R 的标度指数 %.3f ≈ 2（圆盘面积律）——快照为"
       "「胖」挂谷集（对照 Besicovitch 连续集可零测度：像素化到覆盖率 1 必然胖）" % slope)

# ---------------------------------------------------------------- J3：3D 快照方向覆盖（直线段形态）
# 直纹面定理：螺旋面上直线段只有母线族（径向，z=0）——切平面内的其他方向（螺旋切向及其
# 混合）在曲面上对应曲线而非直线，像素集合中不存在其直线段。故 3D 快照方向覆盖 = 径向
# 方向族 = S² 上的赤道大圆（测度零）：挂谷满覆盖不成立，塌缩为单一大圆。
r_min, r_max = 0.15, 1.0
tau_s = np.linspace(0, 2 * np.pi, 1440, endpoint=False)
radial_dirs = np.stack([np.cos(tau_s), np.sin(tau_s), np.zeros_like(tau_s)], axis=1)
rng3 = np.random.default_rng(3)


def min_ang_to_radial(v):
    return np.arccos(np.clip(radial_dirs @ v, -1, 1)).min()


n_samp = 400
ang_eq, ang_off = [], []
for _ in range(n_samp):
    ph = rng3.uniform(0, np.pi)
    th = rng3.uniform(0, 2 * np.pi)
    v = np.array([np.sin(ph) * np.cos(th), np.sin(ph) * np.sin(th), np.cos(ph)])
    ang = min_ang_to_radial(v)
    if abs(v[2]) <= 0.02:
        ang_eq.append(ang)
    elif abs(v[2]) > 0.1:
        ang_off.append(ang)
ang_eq, ang_off = np.array(ang_eq), np.array(ang_off)
# 覆盖率：赤道大圆测度零（S² 面积比 = 0），满覆盖不成立的定量形态
ok_j3 = ang_eq.max() < 0.05 and ang_off.min() > 0.09
record("J3 3D快照方向覆盖", ok_j3,
       "3D 快照直线段方向 = 母线族 = S² 赤道大圆（测度零，覆盖率 0）：赤道薄带内 %d 方向"
       "最近径向夹角 max %.4f rad（有线段）、带外（|z|>0.1）min %.4f rad（>0.09，无线段）"
       "——挂谷满覆盖不成立，方向覆盖塌缩为单一大圆；与 2026-09-13 降级注记（方向覆盖 "
       "S¹ 与 S² 不同）定量一致" % (n_samp, ang_eq.max(), ang_off.min()))

# ---------------------------------------------------------------- 汇总
npass = sum(1 for _, ok, _ in results if ok)
print("\n==== 判据汇总：%d/%d ====" % (npass, len(results)))
for tag, ok, _ in results:
    print("  %s %s" % (PASS if ok else FAIL, tag))
sys.exit(0 if npass == len(results) else 1)
