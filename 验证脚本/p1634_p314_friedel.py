# -*- coding: utf-8 -*-
r"""
p1634_p314_friedel.py

P3-14 残余轮（第 1634 号）：散射相位与态密度差的对应——Friedel 求和规则的格点形式、
非微扰绕数结构，与第 199 号「相位几乎不绕」的判据设计勘误。
上承第 199 条：其「其四」登记「本轮直接用相位绕数未能复现求和规则（自能结构下相位
几乎不绕），故改用等价的态密度-共振口径」，相位口径另立一轮。本轮即那一轮。

模型（沿第 199 条口径）：盒 = 开链 Z 站点、hop -1；导线 = 半无限链，表面格林函数
g_s(w) = (w - sqrt(w^2-4))/2；盒第 0 站点经 t 耦合到导线，自能 Sigma(t,w) = t^2 g_s(w)；
散射相位 delta(w) = -arg[1 - Sigma G00(w)]，G00 为孤立盒格林函数元（谱表示与矩阵
求逆两实现互校，冒烟断言 <= 1e-12）。

==========================================================================
解析与数值定案（本轮交付；预期经三量对照实验定案，见过程记录）

一、Friedel 求和规则的格点形式：非单调绕数

  带内总转角（解缠）：|delta_unwrap(2^-) - delta_unwrap(-2^+)| = N_eff * pi
  N_eff 不是常数 Z，而是**绕数**：1-Sigma G00 绕原点的圈数 = 带内「共振强度
  超阈值」的共振数。全档扫描（Z=16，t 从 0.05 到 3.0）：
    0.00 -> 4.00 -> 10.00 -> 12.00 -> 14.00 -> 16.00(t=0.8) -> 15.97 -> 15.99
         -> 13.99 -> 12.00(t=3.0)
  Z=32 同型（峰值 31.88 于 t=1.0）。两端衰减方向不同：
    弱侧：共振强度 A_n ~ t^2|g_s||phi_n(0)|^2 低于绕圈阈值，相位只蠕动；
    强侧：共振宽度 ~2t^2|Im g_s| 溢出带边缘，带内共振数减少。
  峰值 = Z（全部共振同时绕圈的唯一窗口）——这是非微扰 Friedel 形态。

二、第 199 号「相位几乎不绕」的三重机制（判据设计勘误，第四类失效形态）

  (a) 主值折叠：总转角经 np.angle 折叠后端点差只剩 mod 2*pi 的余量；
      实测「主值端点差 = 解缠总转角折回主值区间」在 0.05 内逐档成立——
      主值读数完全由折叠解释，不含额外物理。
  (b) 采样不足：61 点稀疏档（199 号实测口径，间距 ~0.063）跨过宽度 ~0.02-0.03
      的共振，解缠后只得 0.02 pi（全网格同档为 Z*pi）——「几乎不绕」直接复现。
  (c) 弱耦合下部分共振本不绕圈（见一）——不绕是结构，不是缺陷。

三、态密度差口径不是稳健判据量（第二处勘误，登记项）

  ∫rho_diff dw / pi 实测对扫描范围剧烈敏感（Z=16 t=1.0：±1.999 给 −5.11、
  ±2.2 给 −279.5），同档相位绕数稳定为 16。故第 199 号「改用等价的态密度-
  共振口径」不构成 Friedel 的替代验证——稳健判据量是相位解缠绕数。

==========================================================================
判据表（先于实现写定；容差从误差预算推导）

  预算：解缠误差 = 网格分辨（最窄共振宽 ~2t^2|Im g_s|，弱档 t=0.05 -> 5e-3，
  全网格间距 2e-4 给 >= 25 点/宽度）+ eta=1e-3 展宽 + 带边缘极限（±1.999）的
  残余转角 O(1e-3 pi)。取相对容差 1e-2（G1 峰值）/ 整数判据（G2 绕数）。

  G1  绕数峰值 = Z：Z∈{16,32}，t 扫 {0.05,0.1,0.2,0.3,0.5,0.8,1.0,1.5,2.0,3.0}
      十档，max N_eff 与 Z 相对偏差 <= 1e-2（峰值档同时登记）
  G2  两侧衰减：弱侧 t=0.05 档 N_eff <= 1；强侧 t=3.0 档 N_eff <= Z-2
      且严格小于峰值（两端都少，峰值在中间）——非单调曲线的两端判据
  G3  主值折叠恒等式：主值端点差 = 解缠总转角折回主值区间，逐档偏差 <= 5e-2
      （主值读数完全由折叠解释，不含额外物理；199 号读数的定量定位）
  G4  采样不足复现：61 点稀疏档（199 号口径）解缠总转角 <= 1 pi，
      全网格同档 >= 8 倍（「几乎不绕」的直接复现）
  G5  恒真对照：t=0 时 delta ≡ 0（max <= 1e-12）
  G6  （登记项）态密度差口径的非稳健性：t=1.0 的 ∫rho_diff 对扫描范围敏感，
      两范围相差 >= 2 倍，同档绕数稳定 —— 不设判据，登记为口径勘误

层级：G1/G2/G5 解析层-数值层（非微扰 Friedel 非单调绕数）；G3/G6 判据设计勘误；
G4 采样协议伪影的定量复现。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

IMG = r"D:\software\TianXingFC\images\p1634_p314_friedel.png"
ETA = 1e-3
rows = []


def report(tag, ok, expect, actual):
    rows.append((tag, ok, expect, actual))
    print("[%s] %s" % ("通过" if ok else "未过", tag))
    print("      期望 " + expect)
    print("      实测 " + actual)


def box_H(Z):
    H = np.zeros((Z, Z))
    for i in range(Z - 1):
        H[i, i + 1] = -1.0
        H[i + 1, i] = -1.0
    return H


_CACHE = {}


def box_spectrum(Z):
    if Z not in _CACHE:
        eps, vecs = np.linalg.eigh(box_H(Z))
        _CACHE[Z] = (eps, np.abs(vecs[0, :]) ** 2)
    return _CACHE[Z]


def g_surface(w, eta=ETA):
    z = w + 1j * eta
    return (z - np.sqrt(z ** 2 - 4.0)) / 2.0


def G00_site(w, Z):
    eps, wgt = box_spectrum(Z)
    return np.sum(wgt / (w + 1j * ETA - eps))


def G00_matrix(w, Z):
    H = box_H(Z)
    return np.linalg.inv((w + 1j * ETA) * np.eye(Z) - H)[0, 0]


def denom(w, Z, t):
    return 1.0 - (t ** 2) * g_surface(w) * G00_site(w, Z)


def delta(w, Z, t):
    return -np.angle(denom(w, Z, t))


def rho_diff(w, Z, t):
    H = box_H(Z)
    A = (w + 1j * ETA) * np.eye(Z) - H
    G0 = np.linalg.inv(A)
    Gc = np.linalg.inv(A - (t ** 2) * g_surface(w) * np.outer(np.eye(Z)[0], np.eye(Z)[0]))
    return -np.imag(np.trace(Gc) - np.trace(G0)) / np.pi


WMIN, WMAX, NW = -1.999, 1.999, 20001
ws = np.linspace(WMIN, WMAX, NW)
TGRID = (0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 3.0)


def total_turn(Z, t, grid=None):
    g = ws if grid is None else grid
    d = np.array([delta(w, Z, t) for w in g])
    du = np.unwrap(d)
    return du[-1] - du[0], d


def smoke():
    Z, t = 16, 1.0
    for w in (-1.0, 0.0, 1.2):
        a, b = G00_site(w, Z), G00_matrix(w, Z)
        assert abs(a - b) / max(abs(b), 1e-30) < 1e-12, "冒烟失败：G00 两实现不一致"
    tt, _ = total_turn(Z, t)
    assert abs(abs(tt) / (np.pi * Z) - 1) < 1e-2, "冒烟失败：强耦合总转角 %.3f pi" % (tt / np.pi)
    print("[冒烟] 通过：G00 两实现一致；t=1.0 总转角 %.3f pi（Z=16）" % (tt / np.pi))


smoke()

# ---------- 全档扫描（G1/G2/G3 共用） ----------
data = {}
for Z in (16, 32):
    for t in TGRID:
        tt, d = total_turn(Z, t)
        data[(Z, t)] = (tt, d)

# G1 绕数峰值 = Z
g1 = []
for Z in (16, 32):
    curve = [(t, abs(data[(Z, t)][0]) / np.pi) for t in TGRID]
    tp, vp = max(curve, key=lambda x: x[1])
    g1.append((Z, tp, vp, abs(vp - Z) / Z))
ok1 = all(e <= 1e-2 for *_, e in g1)
report("G1 绕数峰值 = Z（非微扰 Friedel 的饱和窗口）", ok1,
       "Z∈{16,32} 十档扫描，max N_eff 与 Z 相对偏差 <= 1e-2",
       "；".join("Z=%d 峰值 %.3f @ t=%.2f（偏差 %.2e）" % (Z, vp, tp, e) for Z, tp, vp, e in g1)
       + "；完整曲线 " + "；".join(
           "Z=%d: " % Z + " ".join("%.2f" % (abs(data[(Z, t)][0]) / np.pi) for t in TGRID)
           for Z in (16, 32)))

# G2 两侧衰减
g2 = []
for Z in (16, 32):
    n_weak = abs(data[(Z, 0.05)][0]) / np.pi
    n_strong = abs(data[(Z, 3.0)][0]) / np.pi
    peak = max(abs(data[(Z, t)][0]) / np.pi for t in TGRID)
    g2.append((Z, n_weak, n_strong, peak))
ok2 = all(nw <= 1.0 and ns <= Z - 2 and ns < pk for Z, nw, ns, pk in g2)
report("G2 两端衰减（非单调曲线的两端判据）", ok2,
       "弱侧 t=0.05 档 N_eff <= 1；强侧 t=3.0 档 N_eff <= Z-2 且 < 峰值",
       "；".join("Z=%d 弱侧 %.2f / 强侧 %.2f / 峰值 %.2f" % (Z, nw, ns, pk) for Z, nw, ns, pk in g2))

# G3 主值折叠恒等式：主值端点差 = 解缠总转角折回主值区间
def principal(x):
    return x - 2.0 * np.pi * np.round(x / (2.0 * np.pi))

g3 = []
for Z in (16, 32):
    for t in TGRID:
        tt, d = data[(Z, t)]
        wrap_diff = d[-1] - d[0]
        pred = principal(tt)
        g3.append((Z, t, wrap_diff, pred, abs(wrap_diff - pred)))
ok3 = all(e <= 5e-2 for *_, e in g3)
report("G3 主值折叠恒等式（199 号读数的完全解释）", ok3,
       "主值端点差 = 解缠总转角 mod 2pi 的主值，逐档偏差 <= 5e-2（20 档）",
       "max 偏差 %.2e @ Z=%d t=%.2f（该档主值 %.4f、解缠 %.3f pi）"
       % (max(g3, key=lambda x: x[4])[4], max(g3, key=lambda x: x[4])[0],
          max(g3, key=lambda x: x[4])[1], max(g3, key=lambda x: x[4])[2],
          data[(max(g3, key=lambda x: x[4])[0], max(g3, key=lambda x: x[4])[1])][0] / np.pi))

# ---------- G4 采样不足复现（199 号 61 点口径） ----------
g4 = []
g61 = np.linspace(-1.9, 1.9, 61)
for Z in (16, 32):
    tt61, _ = total_turn(Z, 1.0, grid=g61)
    tt_full = data[(Z, 1.0)][0]
    g4.append((Z, abs(tt61) / np.pi, abs(tt_full) / np.pi))
ok4 = all(a <= 1.0 and b / max(a, 1e-12) >= 8 for _, a, b in g4)
report("G4 采样不足复现（61 点档 vs 全网格）", ok4,
       "61 点档解缠总转角 <= 1 pi；全网格同档 = Z*pi（比 >= 8）",
       "；".join("Z=%d 稀疏 %.2f pi / 全网格 %.2f pi" % (Z, a, b) for Z, a, b in g4))

# ---------- G5 恒真对照 ----------
d0 = np.array([delta(w, 16, 0.0) for w in ws[::50]])
ok5 = np.max(np.abs(d0)) < 1e-12
report("G5 恒真对照（t=0 相位恒零）", ok5,
       "t=0 时 delta ≡ 0（max <= 1e-12）——判据量对耦合敏感",
       "max |delta| = %.2e" % np.max(np.abs(d0)))

# ---------- G6 登记：rho_diff 口径的非稳健性 ----------
def rho_integral(Z, t, lo, hi, n=4001):
    g = np.linspace(lo, hi, n)
    rd = np.array([rho_diff(w, Z, t) for w in g])
    return np.sum(0.5 * (rd[1:] + rd[:-1]) * np.diff(g)) / np.pi

r6a = rho_integral(16, 1.0, -1.999, 1.999)
r6b = rho_integral(16, 1.0, -2.2, 2.2)
print("[登记] 态密度差积分（口径非稳健）：Z=16 t=1.0，带宽 ±1.999 -> %.2f；±2.2 -> %.2f；"
      "同档相位绕数 N_eff=16（稳定）" % (r6a, r6b))

# ---------- 出图 ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axes[0]
for Z, c in ((16, "C0"), (32, "C1")):
    curve = [abs(data[(Z, t)][0]) / np.pi for t in TGRID]
    ax.semilogx(TGRID, curve, "o-", color=c, label="Z=%d" % Z)
ax.axhline(16, ls=":", color="C0", lw=0.8)
ax.axhline(32, ls=":", color="C1", lw=0.8)
ax.set_xlabel("耦合 t")
ax.set_ylabel("N_eff（绕数）")
ax.set_title("G1/G2 非单调绕数：峰值=Z，两端衰减")
ax.legend(fontsize=8)
ax = axes[1]
for Z, c in ((16, "C0"), (32, "C1")):
    tt, d = data[(Z, 1.0)]
    ax.plot(ws[::20], d[::20], ".", ms=1, color=c, label="主值 Z=%d" % Z)
ax.set_xlabel("omega")
ax.set_ylabel("delta 主值")
ax.set_title("G3 主值折叠（折叠恒等式逐档成立）")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(IMG, dpi=150)
print("[图] 已存 " + IMG)

npass = sum(1 for _, ok, _, _ in rows if ok)
print("[判据] %d/%d 通过" % (npass, len(rows)))
for tag, ok, _, _ in rows:
    print("      %s %s" % ("PASS" if ok else "FAIL", tag))
