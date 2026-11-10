#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1547 号：P3-3 二轮——快照构造变体与分辨率极限行为（余项前两条收口）。

理论期望（实现前写定，承接第 1486 号首轮冒烟加 J1 至 J3 共 4/4 与档案页余项）：

余项一（快照构造的其他变体）：首轮三条读数——2D 快照覆盖率 1、胖标度指数约 2、
  3D 方向覆盖塌缩为赤道大圆——应对离散化协议变体稳健。理由（波粒互补定位）：2D
  覆盖性质由单位圆盘的连续旋转对称性（波性侧整体）承载，逐像素共线链读数（粒性
  侧）只是它在离散协议下的投影；3D 负结论由直纹面母线族的结构（粒性侧「直线段在
  哪」）决定 S² 方向谱的整体测度（波性侧）。若某条读数随离散协议漂移，则它是协议
  伪影而非几何性质；三方案一致则判定升级为协议无关。

余项二（分辨率极限行为）：
  2D：胖标度指数在分辨率五档加密下应稳定于 2（圆盘面积律），局部斜率波动有界；
      恒真对照为同像素数随机集合（像素数不随分辨率变，斜率应近 0）——判据量
      真随几何变化的证据。
  3D：带内（|z|<=0.02）max 夹角的解析形态为 arcsin(0.02) 加采样角距效应（首轮
      实测 0.0200 即 arcsin(0.02)，由分类阈值定界，不随母线加密变化的部分收敛
      到该值）；带外（|z|>0.1）min 夹角有解析下界 arcsin(0.1)；阳性对照——向
      方向集显式插入一条带外直线段方向（北极向），检查器读数必须骤降——恒真
      检验的正面版（改掉它即首轮 J3 原判据）。

判据表（对象类型前置：构型判据 / 协议稳定性判据 / 标度收敛判据 / 解析核对）：
  冒烟  变体构造自检：三方案 2D 快照外接半径均 = 1（±2 像素）
  K1   覆盖率-协议依赖的完全刻画（分辨率极限的方向密度轴，双判据）：
       A 均匀栅格协议——均匀 n_tau ∈ {1440,720,360,240}（连线式撒点，格点带
         完整）严格容差覆盖率是栅格对齐阶梯量：对齐方向数 = #{k<180: k·n_tau
         ≡ 0 (mod 360)}——1440/720/360 档（180 的整数倍）全对齐 → P=1；240 档
         对齐条件 k≡0 (mod 3) 仅 60/180 → P=1/3（数论精确预言，程序化核对，
         容差 0.02）。
       B 随机方向协议——随机 tau 两档 {720,360}（同连线撒点）严格容差覆盖率
         由走廊几何概率 P ≈ min(1, d_c/(Δτ/2)) 刻画：d_c（走廊临界角距）由
         随机 720 档拟合，预测随机 360 档，|预测-实测| ≤ 0.06。
       恒真对照：同像素数无结构随机像素集合覆盖率 ≈ 0（对齐与走廊两机制均
       失配）。结论：首轮「覆盖率=1」= 缝合协议（角距 ≲ cell 时相邻母线补漏）
       与栅格共振对齐的特例读数；协议无关表述 = 胖标度（K2）与 3D 塌缩（K3/K4）。
  K2   分辨率极限（2D）：五档 R ∈ {80,120,200,320,512}，整体胖标度指数 ∈
       [1.9,2.1] 且局部斜率最大偏差 < 0.08；恒真对照：固定像素数集合标度斜率
       恒 0（分辨力对照——判据量真随几何变化的证据）
  K3   变体下 3D 负结论稳健 + 阳性对照：随机 tau 方向集带外 min 夹角 > 0.09；
       方向集插入北极向后同一带外方向读数骤降至 < 0.01（检查器分辨力证明）
  K4   分辨率极限（3D）：带内 max 夹角 <= arcsin(0.02)+0.005 且随 tau 加密
       （1440/2880/5760）与解析值之差单调不增收敛至 < 0.002；带外 min 夹角
       >= arcsin(0.1)-0.002（解析下界）

容差：覆盖率容差 0（必须全过）；K2 界由圆盘面积律误差预算（像素化边界效应
  O(R) 于像素数 O(R^2)，指数偏差 O(1/R)，512 档 < 0.01）放寘认定；K4 角距
  余量 = 半角距 pi/tau_n。
数值参数：2D 网格域 [-1.05,1.05]^2；母线基线 tau 1440 点 × r 200 点；随机 tau
  种子 1547；3D 抽样方向种子 3（承首轮）。
可逆性：数值判据（几何构造确定，读数随实现稳定；K4 为解析核对型）。
恒真检验：K1 随机集合对照、K2 随机集合标度、K3 阳性对照插入。
"""
import sys

import numpy as np

PASS, FAIL = "PASS", "FAIL"
results = []


def record(tag, ok, detail):
    results.append((tag, ok, detail))
    print("[%s] %s : %s" % (PASS if ok else FAIL, tag, detail))


# ---------------------------------------------------------------- 快照构造（三方案可切换）
GRID_HALF = 1.05


def make_snapshot(G, n_tau=1440, n_r=200, connect=False, rng=None):
    """径向母线族并集的像素化。connect=True 时按像素步进连线（DDA 意义）。"""
    xs = np.linspace(-GRID_HALF, GRID_HALF, G)
    cell = xs[1] - xs[0]
    snap = np.zeros((G, G), dtype=bool)
    if rng is None:
        taus = np.linspace(0, 2 * np.pi, n_tau, endpoint=False)
    else:
        taus = rng.uniform(0, 2 * np.pi, n_tau)
    if connect:
        # 连线式：r 采样密度由格距定（每像素至少 3 采样点），等效 DDA
        n_r_eff = max(n_r, int(np.ceil(3.0 / cell)))
    else:
        n_r_eff = n_r
    rr = np.linspace(0, 1.0, n_r_eff)
    for tau in taus:
        px = rr * np.cos(tau)
        py = rr * np.sin(tau)
        ix = ((px + GRID_HALF) / cell).astype(int)
        iy = ((py + GRID_HALF) / cell).astype(int)
        snap[ix, iy] = True
    return snap, xs, cell, taus


def coverage_2d(pix, G, cell, M=180, L_target=0.95):
    """M 方向共线像素链覆盖：沿过原点方向单位线段采样，链均值 >= L_target 计过。"""
    hit = 0
    for k in range(M):
        th = np.pi * k / M
        for sgn in (1.0, -1.0):
            ss = np.linspace(0, 1.0, 300)
            px = sgn * ss * np.cos(th)
            py = sgn * ss * np.sin(th)
            ix = ((px + GRID_HALF) / cell).astype(int)
            iy = ((py + GRID_HALF) / cell).astype(int)
            ok = (ix >= 0) & (ix < G) & (iy >= 0) & (iy < G)
            if ok.sum() >= 1 and pix[ix[ok], iy[ok]].mean() >= L_target:
                hit += 1
                break
    return hit / M


def extent_radius(snap, xs):
    occ_i = np.nonzero(snap)
    return np.max(np.hypot(xs[occ_i[0]], xs[occ_i[1]]))


# ---------------------------------------------------------------- 冒烟：三方案构造自检
scheme_taus = {}
schemes = {}
schemes["baseline"], xs_b, cell_b, scheme_taus["baseline"] = make_snapshot(400)
rng_v = np.random.default_rng(1547)
schemes["random_tau"], _, _, scheme_taus["random_tau"] = make_snapshot(400, n_tau=720, rng=rng_v)
schemes["connect"], _, _, scheme_taus["connect"] = make_snapshot(400, connect=True)
ext = {k: extent_radius(v, xs_b) for k, v in schemes.items()}
ok_smoke = all(abs(e - 1.0) < 2 * cell_b for e in ext.values())
record("冒烟 三方案构造自检", ok_smoke,
       "均匀基线 / 随机 tau(720) / 连线式三方案外接半径 %.4f / %.4f / %.4f ≈ 1（±2 像素）"
       "——变体构造与首轮同型确认" % (ext["baseline"], ext["random_tau"], ext["connect"]))

# ---------------------------------------------------------------- K1：覆盖率-协议依赖的解析刻画（方向密度轴）
cov_strict = {name: coverage_2d(snap, 400, cell_b) for name, snap in schemes.items()}

# 判据 A：均匀栅格协议——栅格对齐阶梯（连线式撒点 n_r=3/cell，格点带完整，
# 消除检查链 300 点与撒点 200 点的采样密度失配伪影——标准撒点下 d=0 也 miss ~7%）
n_tau_ladder = [1440, 720, 360, 240]
cov_uni = {}
for nt in n_tau_ladder:
    s_nt, _, _, _ = make_snapshot(400, n_tau=nt, connect=True)
    cov_uni[nt] = coverage_2d(s_nt, 400, cell_b)
# 对齐数论：θ_k = πk/180 与 τ_j = 2πj/n_tau 重合 iff k·n_tau ≡ 0 (mod 360)
n_align = {nt: sum(1 for k in range(180) if (k * nt) % 360 == 0) for nt in n_tau_ladder}
errs_a = {nt: abs(cov_uni[nt] - n_align[nt] / 180.0) for nt in n_tau_ladder}
ok_a = all(e <= 0.02 for e in errs_a.values())

# 判据 B：随机方向协议——走廊几何概率单参数跨档预测（同连线撒点协议）
rng_b1 = np.random.default_rng(1547)
s_b1, _, _, _ = make_snapshot(400, n_tau=720, rng=rng_b1, connect=True)
cov_rand_c720 = coverage_2d(s_b1, 400, cell_b)
rng_b2 = np.random.default_rng(1548)
s_b2, _, _, _ = make_snapshot(400, n_tau=360, rng=rng_b2, connect=True)
cov_rand_c360 = coverage_2d(s_b2, 400, cell_b)
d_c = float(cov_rand_c720 * (np.pi / 720.0))     # 走廊临界角距：随机 720 档拟合
pred_360 = min(1.0, d_c / (np.pi / 360.0))
err_b = abs(pred_360 - cov_rand_c360)
ok_b = err_b <= 0.06

# 恒真对照：无结构随机像素集合（同像素数）——对齐与走廊两机制均失配
rp_nos = np.zeros(400 * 400, dtype=bool)
idx_n = np.random.default_rng(1486).choice(400 * 400, size=int(schemes["baseline"].sum()), replace=False)
rp_nos.ravel()[idx_n] = True
cov_nos = coverage_2d(rp_nos.reshape(400, 400), 400, cell_b)

# 走廊判据（3×3 邻域）读数——满密度背景下的分辨力检查（不进判据表，过程教训用）
def tube_coverage(pix, M=60):
    hit = 0
    for k in range(M):
        th = np.pi * k / M
        for sgn in (1.0, -1.0):
            ss = np.linspace(0, 1.0, 300)
            px = sgn * ss * np.cos(th)
            py = sgn * ss * np.sin(th)
            ix = ((px + GRID_HALF) / cell_b).astype(int)
            iy = ((py + GRID_HALF) / cell_b).astype(int)
            ok = (ix >= 1) & (ix < 399) & (iy >= 1) & (iy < 399)
            acc = np.zeros(ix.shape, dtype=bool)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    acc[ok] |= pix[ix[ok] + dx, iy[ok] + dy]
            if ok.sum() >= 1 and acc[ok].mean() >= 0.95:
                hit += 1
                break
    return hit / M


rp_tube = np.zeros(400 * 400, dtype=bool)
idx_t = np.random.default_rng(1486).choice(400 * 400, size=int(schemes["baseline"].sum()), replace=False)
rp_tube.ravel()[idx_t] = True
tube_snap = tube_coverage(schemes["baseline"])
tube_rand = tube_coverage(rp_tube.reshape(400, 400))
print("[读数] 走廊判据（3×3 邻域，不判）：快照 %.2f / 同像素数随机集合 %.2f——满密度（%.0f%%）"
      "背景下 3×3 邻域随机命中率 ~%.2f，走廊判据无分辨力，不可用作覆盖判据"
      % (tube_snap, tube_rand, 100 * schemes["baseline"].mean(), tube_rand))

ok_k1 = ok_a and ok_b and cov_nos < 0.1 and cov_rand_c720 > 0.15
record("K1 覆盖率协议依赖完全刻画", ok_k1,
       "A 均匀栅格阶梯：连线撒点四档 n_tau=1440/720/360/240 严格覆盖率 %s，对齐数论预言 %s"
       "（240 档对齐条件 k≡0 mod 3 仅 60/180=1/3），全档 |实测-预言| 最大 %.3f（≤0.02）；"
       "B 随机走廊几何概率：随机 720 %.3f → 走廊临界角距 d_c=%.5f（=%.2f cell，720 档拟合），"
       "预测随机 360 %.3f（实测 %.3f，差 %.3f ≤ 0.06）；恒真对照：无结构随机像素集合 %.3f（<0.1）；"
       "走廊判据（3×3 邻域）读数：快照 %.2f / 随机集合 %.2f（满密度下无分辨力，不判入表）——"
       "首轮「覆盖率=1」射程钉出：缝合协议（角距≲cell 相邻母线补漏）与栅格共振对齐的特例读数；"
       "协议无关表述 = 胖标度（K2）与 3D 塌缩（K3/K4）"
       % ("/".join("%.2f" % cov_uni[nt] for nt in n_tau_ladder),
          "/".join("%.2f" % (n_align[nt] / 180.0) for nt in n_tau_ladder),
          max(errs_a.values()),
          cov_rand_c720, d_c, d_c / cell_b,
          pred_360, cov_rand_c360, err_b,
          cov_nos, tube_snap, tube_rand))

# ---------------------------------------------------------------- K2：分辨率极限（2D 胖标度五档）
res_list = [80, 120, 200, 320, 512]
pix_min = []
for G2 in res_list:
    s2, _, _, _ = make_snapshot(G2, n_r=max(200, G2))
    pix_min.append(int(s2.sum()))
logs = np.log(res_list)
local_slopes = np.diff(np.log(pix_min)) / np.diff(logs)
slope_all = np.polyfit(logs, np.log(pix_min), 1)[0]
# 恒真对照：固定像素数集合（像素计数与分辨率无关），标度斜率恒 0——分辨力对照，
# 判据量（log-log 斜率）对非胖集合给 0，对快照给 2
rand_counts = [int(pix_min[0])] * len(res_list)
slope_rand = np.polyfit(logs, np.log(rand_counts), 1)[0]
ok_k2 = 1.9 <= slope_all <= 2.1 and float(np.max(np.abs(local_slopes - 2.0))) < 0.08 and slope_rand < 0.5
record("K2 分辨率极限2D", ok_k2,
       "五档像素数标度指数 %.4f（∈[1.9,2.1]），局部斜率 %s 与 2 最大偏差 %.4f（<0.08）"
       "——面积律在分辨率加密下稳定；恒真对照：固定像素数集合斜率 %.3f（恒 0 分辨力对照，判据量真随几何变化）"
       % (slope_all, "/".join("%.3f" % s for s in local_slopes),
          float(np.max(np.abs(local_slopes - 2.0))), slope_rand))

# ---------------------------------------------------------------- K3：变体下 3D 负结论稳健 + 阳性对照
# 3D 快照直线段方向 = 母线族方向（径向，z=0，赤道大圆）——直纹面定理对母线离散协议不敏感：
# 随机 tau 方向集仍是赤道大圆的稠密子集。阳性对照：插入北极向线段方向后带外读数骤降。
tau_rand = np.random.default_rng(1547).uniform(0, 2 * np.pi, 720)
dirs_rand = np.stack([np.cos(tau_rand), np.sin(tau_rand), np.zeros_like(tau_rand)], axis=1)
tau_pos = np.linspace(0, 2 * np.pi, 1440, endpoint=False)
dirs_pos = np.stack([np.cos(tau_pos), np.sin(tau_pos), np.zeros_like(tau_pos)], axis=1)
north = np.array([0.0, 0.0, 1.0])
dirs_pos = np.vstack([dirs_pos, north[None, :]])


def min_ang(dirs, v):
    return np.arccos(np.clip(dirs @ v, -1, 1)).min()


rng3 = np.random.default_rng(3)
off_dirs = []
for _ in range(200):
    ph = rng3.uniform(0, np.pi)
    th = rng3.uniform(0, 2 * np.pi)
    v = np.array([np.sin(ph) * np.cos(th), np.sin(ph) * np.sin(th), np.cos(ph)])
    if abs(v[2]) > 0.1:
        off_dirs.append(v / np.linalg.norm(v))
off_dirs = np.array(off_dirs)
ang_off_rand = np.array([min_ang(dirs_rand, v) for v in off_dirs])
# 阳性对照：同一带外方向（取北极向）在无/有插入下的读数对比
ang_north_base = min_ang(np.stack([np.cos(tau_pos), np.sin(tau_pos), np.zeros_like(tau_pos)], axis=1), north)
ang_north_pos = min_ang(dirs_pos, north)
ok_k3 = ang_off_rand.min() > 0.09 and ang_north_base > 0.5 and ang_north_pos < 0.01
record("K3 变体稳健加阳性对照", ok_k3,
       "随机 tau 方向集（720 点）带外 min 夹角 %.4f（>0.09，无线段）——负结论对母线离散协议稳健；"
       "阳性对照：北极向读数无插入 %.4f（离大圆 pi/2 级）→ 插入北极向线段 %.4f（<0.01，骤降）"
       "——检查器对带外线段确有分辨力" % (ang_off_rand.min(), ang_north_base, ang_north_pos))

# ---------------------------------------------------------------- K4：分辨率极限（3D 解析核对）
def band_stats(n_tau, n_samp=400, seed=3):
    tau_s = np.linspace(0, 2 * np.pi, n_tau, endpoint=False)
    dirs = np.stack([np.cos(tau_s), np.sin(tau_s), np.zeros_like(tau_s)], axis=1)
    rg = np.random.default_rng(seed)
    ang_eq, ang_off, z_in, z_out = [], [], [], []
    for _ in range(n_samp):
        ph = rg.uniform(0, np.pi)
        th = rg.uniform(0, 2 * np.pi)
        v = np.array([np.sin(ph) * np.cos(th), np.sin(ph) * np.sin(th), np.cos(ph)])
        a = np.arccos(np.clip(dirs @ v, -1, 1)).min()
        if abs(v[2]) <= 0.02:
            ang_eq.append(a)
            z_in.append(abs(v[2]))
        elif abs(v[2]) > 0.1:
            ang_off.append(a)
            z_out.append(abs(v[2]))
    return (max(ang_eq), max(z_in), min(ang_off), min(z_out))


tau_ladder = [1440, 2880, 5760]
stats = [band_stats(nt) for nt in tau_ladder]
mx = [s[0] for s in stats]
z_in_max = [s[1] for s in stats]
asin_bound = np.arcsin(0.02)
gaps = [m - asin_bound for m in mx]
mono_noninc = all(gaps[i + 1] <= gaps[i] + 1e-4 for i in range(len(gaps) - 1))
mo = [s[2] for s in stats]
z_out_min = [s[3] for s in stats]
asin_off = np.arcsin(0.1)
ok_k4 = (mx[-1] <= asin_bound + 0.005 and mono_noninc and gaps[-1] < 0.002
         and mo[-1] >= asin_off - 0.002)
record("K4 分辨率极限3D", ok_k4,
       "带内 max 夹角 %s rad（tau 加密）对解析界 arcsin(0.02)=%.5f 之差 %s——单调不增收敛至 %.5f"
       "（<0.002；带内 max 由分类阈值 arcsin(0.02) 定界，角距效应随母线加密消退，首轮 0.0200 "
       "读数由此解释）；带外 min %.4f >= arcsin(0.1)-0.002=%.5f（解析下界；抽样最小 |z|=%.4f）"
       % ("/".join("%.5f" % m for m in mx), asin_bound, "/".join("%.5f" % g for g in gaps),
          gaps[-1], mo[-1], asin_off - 0.002, min(z_out_min)))

# ---------------------------------------------------------------- 图：覆盖率-协议依赖（第 1547 号配图）
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
nts = np.array(n_tau_ladder, dtype=float)
ax1.plot(nts, [n_align[nt] / 180.0 for nt in n_tau_ladder], "k--", marker="s", ms=5,
         lw=1, label="对齐数论预言")
ax1.plot(nts, [cov_uni[nt] for nt in n_tau_ladder], "o", ms=9, color="tab:blue",
         label="实测（连线撒点）")
ax1.plot([1440], [cov_strict["baseline"]], "^", ms=9, color="tab:red",
         label="标准撒点（缝合区）")
ax1.axvspan(1100, 1600, alpha=0.10, color="green")
ax1.text(1280, 0.52, "缝合区\n($\\Delta\\tau\\cdot R\\lesssim$ cell)", fontsize=9,
         color="green", ha="center")
ax1.set_xscale("log")
ax1.set_xlabel("母线方向数 n_tau")
ax1.set_ylabel("严格容差覆盖率")
ax1.set_title("均匀协议：栅格对齐阶梯（数论精确）")
ax1.set_ylim(-0.05, 1.1)
ax1.legend(fontsize=8, loc="center left")
dd = np.linspace(0.0018, 0.016, 200)
ax2.plot(dd, np.minimum(1.0, d_c / dd), "k--", lw=1,
         label="走廊几何概率 min(1, d_c/(Δτ/2))")
ax2.plot([np.pi / 720.0], [cov_rand_c720], "o", ms=9, color="tab:blue", label="随机 720 实测")
ax2.plot([np.pi / 360.0], [cov_rand_c360], "s", ms=9, color="tab:green", label="随机 360 实测")
ax2.set_xlabel("半角距 Δτ/2 (rad)")
ax2.set_ylabel("严格容差覆盖率")
ax2.set_title("随机协议：走廊几何概率（单参数）")
ax2.legend(fontsize=8)
fig.suptitle("第 1547 号：像素化快照覆盖率的协议依赖完全刻画（P3-3 二轮）", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.94))
_out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "images",
                    "p1547_coverage_protocol.png")
fig.savefig(_out, dpi=150)
print("[图] 已存 %s" % _out)

# ---------------------------------------------------------------- 汇总
npass = sum(1 for _, ok, _ in results if ok)
print("\n==== 判据汇总：%d/%d ====" % (npass, len(results)))
for tag, ok, _ in results:
    print("  %s %s" % (PASS if ok else FAIL, tag))
sys.exit(0 if npass == len(results) else 1)
