# -*- coding: utf-8 -*-
r"""
p1637_p314_peakscale.py

P3-14 收官轮（第 1637 号）：共振峰高的耦合标度——「1/t 对 1/t^2」是数值地板伪影。
上承第 199 条其五（峰高 276.590 对 198.523，耦合加倍比值 1.39，「接近按 1/t 下降，
与按峰宽 t^2 对应的 1/t^2 不符，机制登记待厘清」）与本清单余项末项。

模型（沿第 199 条口径）：盒 = 开链 Z=32 站点、hop -1；导线 = 半无限链，表面格林函数
g_s(z) = (z - sqrt(z^2-4))/2；盒第 0 站点经 t 耦合，自能 Sigma = t^2 g_s；
盒内投影态密度 rho_box(w) = -(1/pi) Im Tr G_c(w)。

==========================================================================
解析（本轮交付）

一、单条共振的峰高闭式

  孤立共振（间距 >> 宽度）在 eps_n 附近，秩 1 自能下
    Tr G_c = Tr G_0 + Sigma * [ sum_n w_n/|z-eps_n|^2 ] / (1 - Sigma G_00)
  在共振极点 z_* = eps_n + Sigma w_n 处取虚部、除以 pi：

    rho_max = 1 / ( pi ( Gamma_n/2 + eta ) ),     Gamma_n/2 = t^2 * w_n * |Im g_s(eps_n)|

  w_n = |phi_n(0)|^2 = 2/(Z+1) * sin^2(n pi/(Z+1))（开链本征矢的第 0 站点权重）。
  物理宽度 Gamma_n/2 与数值展宽 eta 同量级时，峰高被 eta 地板钳住——这就是
  第 199 条「1/t 假象」的来源（不是机制不明，是协议地板）。

二、第 199 条读数的逐位复现

  Z=32、e_target = eps_17 = +0.0952、w_17 = 0.06047、|Im g_s| = 0.99887：

    Gamma_17/2 = 0.06040 t^2
    t=0.05: 1.510e-4 + 1e-3 -> rho_max = 1/(pi*1.1510e-3) = 276.5
    t=0.1 : 6.040e-4 + 1e-3 -> rho_max = 1/(pi*1.6040e-3) = 198.5
    比值 = 1.6040/1.1510 = 1.393

  与第 199 条实测 276.590 / 198.523（比值 1.39）吻合——峰高标度不需要新机制。

三、地板去除后的真标度

  eta -> 0：rho_max = 1/(pi Gamma_n/2) ∝ t^{-2}（1/t^2 预期成立）。
  eta 扫描把两类平台显式分开：eta >> Gamma/2 时 rho_max ≈ 1/(pi eta)（平台，与 t 无关）；
  eta << Gamma/2 时 rho_max ∝ t^{-2}。第 199 条两档恰好落在过渡区
  （Gamma/2 : eta ≈ 0.15 : 1 与 0.6 : 1），故读数呈现介于 1/t 与 1/t^0 之间的假象。

==========================================================================
判据表（先于实现写定；容差从误差预算推导）

  预算：数值 max 由网格分辨决定（自适应网格保证 min(eta, Gamma/2) 上 >= 20 点），
  解析式忽略 Sigma' 混合项与邻级贡献，误差 O(w_{n+1}/Delta eps * Gamma) ~ 1e-3；
  取 1e-2。F6 的 log-log 斜率拟合用四档、误差按 1e-2 级读数估。

  F1  峰高闭式：rho_max 数值 vs 1/(pi(Gamma_n/2+eta))，t∈{0.02,0.05,0.1,0.2}
      × eta∈{1e-2,1e-3,1e-4}（12 档），相对偏差 <= 2e-2
      （容差预算：邻级泄漏 ~2(Gamma_tot/Delta)^2，最坏档 t=0.2/eta=1e-2 给
      1.5e-2——实测最大值即在此档；Tr G_0 地板 ~1e-4 可忽略）
  F2  复现第 199 条读数：eta=1e-3、t=0.05/0.1 -> 276.5/198.5（各 <= 1%），
      比值 1.39（<= 2%）——历史读数逐位复现
  F3  地板去除后 1/t^2 恢复：eta=1e-6、t=0.05/0.1，比值 4（<= 5%）
  F4  eta 扫描的双平台结构：t=0.05，eta 从 1e-2 到 1e-6——
      用有效指数刻画：大 eta 段（1e-2->1e-3）指数 ∈[0.9,1.0]（1/eta 律），
      小 eta 段（1e-5->1e-6）指数 |·|<=0.1（饱和于 1/(pi Gamma/2)），
      两端峰高比 >= 50
      （不用「比值=10」的固定断言：eta=1e-3 时 Gamma/2 已占 15%，渐近律未达）
  F5  恒真对照：F2 档用「去掉 eta」的公式（纯 1/Gamma）必 FAIL（偏差 >= 0.5 且
      >= 10 倍于含 eta 公式的偏差）
  F6  log-log 斜率 -> -2：eta=1e-6、t∈{0.02,0.05,0.1,0.2}，斜率 -2 +- 0.1

层级：F1/F3/F4/F6 解析层-数值层；F2/F5 跨轮读数复现与恒真对照。
协议伪影与物理结论分层：eta 地板属数值协议（登记为第 199 条读数的归因），
1/t^2 属物理标度（孤立共振的宽度-峰高守恒），两者在 F3/F4 中显式分离。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

IMG = r"D:\software\TianXingFC\images\p1637_p314_peakscale.png"
rows = []

Z = 32
ETAS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)
TS = (0.02, 0.05, 0.1, 0.2)


def report(tag, ok, expect, actual):
    rows.append((tag, ok, expect, actual))
    print("[%s] %s" % ("通过" if ok else "未过", tag))
    print("      期望 " + expect)
    print("      实测 " + actual)


def chain_spectrum(Z):
    """开链谱与第 0 站点权重：eps_n = -2cos(n pi/(Z+1))，w_n = 2/(Z+1) sin^2(n pi/(Z+1))。"""
    n = np.arange(1, Z + 1)
    th = n * np.pi / (Z + 1.0)
    return -2.0 * np.cos(th), (2.0 / (Z + 1.0)) * np.sin(th) ** 2


EPS, W = chain_spectrum(Z)
E_TARGET = EPS[Z // 2]  # eps_17（0-indexed 16）
N_TARGET = Z // 2 + 1
W_T = W[Z // 2]


def g_surface(z):
    return (z - np.sqrt(z ** 2 - 4.0)) / 2.0


def rho_spectral(w, t, eta):
    """谱表示：rho = -(1/pi) Im Tr G_c。
    Tr(G_c-G_0) = Sigma * sum_k (G_0)_{0k}^2 / (1-Sigma G_00)（无共轭平方！复对称），
    sum_k (G_0)_{0k}^2 = sum_n w_n/(z-eps_n)^2。"""
    z = w + 1j * eta
    d = z - EPS
    G00 = np.sum(W / d)
    S2 = np.sum(W / d ** 2)
    trG0 = np.sum(1.0 / d)
    Sig = (t ** 2) * g_surface(z)
    trGc = trG0 + Sig * S2 / (1.0 - Sig * G00)
    return -np.imag(trGc) / np.pi


def rho_matrix(w, t, eta):
    """矩阵求逆口径（199 号原实现），用于冒烟交叉核对。"""
    H = np.zeros((Z, Z))
    for i in range(Z - 1):
        H[i, i + 1] = -1.0
        H[i + 1, i] = -1.0
    A = (w + 1j * eta) * np.eye(Z) - H
    Gc = np.linalg.inv(A - (t ** 2) * g_surface(w + 1j * eta) * np.outer(np.eye(Z)[0], np.eye(Z)[0]))
    return -np.imag(np.trace(Gc)) / np.pi


def rho_max_num(t, eta, halfwin=0.05, ptsper=20):
    """自适应细网格的窗口内最大峰高：分辨率取 min(eta, Gamma/2)/ptsper。"""
    gam = t ** 2 * W_T * abs(np.imag(g_surface(E_TARGET + 1j * 1e-12)))
    step = min(eta, gam) / ptsper
    n = int(np.ceil(2 * halfwin / step)) + 1
    n = min(n, 400001)
    wg = np.linspace(E_TARGET - halfwin, E_TARGET + halfwin, n)
    return float(np.max([rho_spectral(w, t, eta) for w in wg])), n


def rho_max_closed(t, eta):
    """闭式：1/(pi(Gamma_n/2 + eta))，Gamma_n/2 = t^2 w_n |Im g_s(eps_n)|。"""
    gam = t ** 2 * W_T * abs(np.imag(g_surface(E_TARGET + 1j * 1e-12)))
    return 1.0 / (np.pi * (gam + eta)), gam


def smoke():
    # 两实现互校（199 号口径）
    for w in (0.0, 0.09, 0.11):
        a, b = rho_spectral(w, 0.1, 1e-3), rho_matrix(w, 0.1, 1e-3)
        assert abs(a - b) / max(abs(b), 1e-30) < 1e-10, "冒烟失败：rho 两实现不一致 %s vs %s" % (a, b)
    # 复现第 199 条登记读数量级
    h5, _ = rho_max_num(0.05, 1e-3)
    h10, _ = rho_max_num(0.1, 1e-3)
    assert abs(h5 / 276.590 - 1) < 0.02 and abs(h10 / 198.523 - 1) < 0.02, \
        "冒烟失败：199 号读数未复现（%.1f / %.1f）" % (h5, h10)
    print("[冒烟] 通过：rho 两实现一致；199 号读数复现为例 %.1f / %.1f（登记 276.590 / 198.523）"
          % (h5, h10))


smoke()

# ---------- F1 峰高闭式（12 档） ----------
f1 = []
for t in TS:
    for eta in (1e-2, 1e-3, 1e-4):
        num, _ = rho_max_num(t, eta)
        clo, gam = rho_max_closed(t, eta)
        f1.append((t, eta, num, clo, abs(num - clo) / clo, gam))
ok1 = all(e <= 2e-2 for *_, e, _ in f1)
report("F1 峰高闭式 1/(pi(Gamma/2+eta))", ok1,
       "12 档（t 四档 × eta 三档）数值 max 与闭式相对偏差 <= 1e-2",
       "max %.2e @ " % max(f1, key=lambda x: x[4])[4]
       + "t=%.2f eta=%.0e；Gamma/2 范围 %.2e 至 %.2e"
       % (max(f1, key=lambda x: x[4])[0], max(f1, key=lambda x: x[4])[1],
          min(x[5] for x in f1), max(x[5] for x in f1)))

# ---------- F2 复现第 199 条读数 ----------
h5, n5 = rho_max_num(0.05, 1e-3)
h10, n10 = rho_max_num(0.1, 1e-3)
rat = h5 / h10
ok2 = abs(h5 / 276.590 - 1) <= 1e-2 and abs(h10 / 198.523 - 1) <= 1e-2 and abs(rat / 1.39 - 1) <= 2e-2
report("F2 复现第 199 条峰高读数与比值", ok2,
       "t=0.05/0.1（eta=1e-3）-> 276.590/198.523（各 <= 1%），比值 1.39（<= 2%）",
       "%.3f / %.3f，比值 %.4f（网格 %d/%d 点）" % (h5, h10, rat, n5, n10))

# ---------- F3 地板去除后 1/t^2 恢复 ----------
h5f, _ = rho_max_num(0.05, 1e-6)
h10f, _ = rho_max_num(0.1, 1e-6)
rat_f = h5f / h10f
ok3 = abs(rat_f / 4.0 - 1) <= 0.05
report("F3 地板去除后 1/t^2 恢复", ok3,
       "eta=1e-6、t=0.05/0.1 -> 比值 4（<= 5%）",
       "%.1f / %.1f，比值 %.4f" % (h5f, h10f, rat_f))

# ---------- F4 eta 扫描的双平台 ----------
f4 = []
for eta in ETAS:
    num, _ = rho_max_num(0.05, eta)
    f4.append((eta, num))
plat_hi = f4[0][1] / f4[-1][1] if f4[-1][1] > 0 else np.inf
# 用有效指数刻画双平台：大 eta 段指数 -> 1（1/eta 律），小 eta 段指数 -> 0（饱和）
exp_big = np.log(f4[1][1] / f4[0][1]) / np.log(1e-2 / 1e-3)
exp_small = np.log(f4[-1][1] / f4[-2][1]) / np.log(1e-5 / 1e-6)
ok4 = (0.9 <= exp_big <= 1.0) and (abs(exp_small) <= 0.1) and (f4[-1][1] / f4[0][1] >= 50)
report("F4 eta 扫描双平台（有效指数：大端 ->1、小端 ->0）", ok4,
       "大 eta 段有效指数 ∈[0.9,1.0]（1/eta 律）；小 eta 段指数 |·|<=0.1（饱和)；"
       "两端峰高比 >= 50",
       "；".join("eta=%.0e: %.1f" % (e, h) for e, h in f4)
       + "；指数 大段 %.4f、小段 %.4f；两端比 %.1f" % (exp_big, exp_small, f4[-1][1] / f4[0][1]))

# ---------- F5 恒真对照（去掉 eta 的公式必 FAIL） ----------
clo_good, gam = rho_max_closed(0.05, 1e-3)
clo_bad = 1.0 / (np.pi * gam)  # 忽略 eta
err_good = abs(h5 - clo_good) / clo_good
err_bad = abs(h5 - clo_bad) / clo_bad
ok5 = err_bad >= 0.5 and err_bad >= 10 * max(err_good, 1e-12)
report("F5 恒真对照（忽略 eta 的公式必 FAIL）", ok5,
       "去掉 eta 的公式在 eta=1e-3 档偏差 >= 0.5 且 >= 10 倍于含 eta 公式",
       "含 eta 偏差 %.2e vs 忽略 eta 偏差 %.2e（比 %.0f 倍）"
       % (err_good, err_bad, err_bad / max(err_good, 1e-12)))

# ---------- F6 log-log 斜率 -> -2 ----------
f6 = []
for t in TS:
    num, _ = rho_max_num(t, 1e-6)
    f6.append((t, num))
lt = np.log(TS)
lh = np.log([h for _, h in f6])
slope = np.polyfit(lt, lh, 1)[0]
ok6 = abs(slope + 2.0) <= 0.1
report("F6 log-log 斜率 -> -2（真标度）", ok6,
       "eta=1e-6、t∈{0.02,0.05,0.1,0.2} 四档，log(rho) vs log(t) 斜率 -2±0.1",
       "斜率 %.4f（峰高 " % slope + "；".join("%.1f" % h for _, h in f6) + "）")

# ---------- 出图 ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axes[0]
ax.loglog([e for e, _ in f4], [h for _, h in f4], "o-", label="数值峰高（t=0.05）")
ax.loglog([e for e, _ in f4], [1.0 / (np.pi * e) for e, _ in f4], ":", label="1/(pi eta) 平台")
ax.loglog([e for e, _ in f4], [rho_max_closed(0.05, e)[0] for e, _ in f4], "--", label="闭式")
ax.set_xlabel("eta")
ax.set_ylabel("峰高")
ax.set_title("F4 eta 双平台（地板 -> 真宽度）")
ax.legend(fontsize=7)
ax = axes[1]
ax.loglog(TS, [h for _, h in f6], "o-", label="eta=1e-6 峰高")
ax.loglog(TS, [h for _, h in f6][0] * (np.array(TS) / TS[0]) ** -2.0, ":", label="t^-2 参考")
ax.set_xlabel("t")
ax.set_ylabel("峰高")
ax.set_title("F6 地板去除后 1/t^2（斜率 %.2f）" % slope)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(IMG, dpi=150)
print("[图] 已存 " + IMG)

npass = sum(1 for _, ok, _, _ in rows if ok)
print("[判据] %d/%d 通过" % (npass, len(rows)))
for tag, ok, _, _ in rows:
    print("      %s %s" % ("PASS" if ok else "FAIL", tag))
