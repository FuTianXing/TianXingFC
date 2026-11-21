#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第1892号：识别式κ系数区分力判据——映射检验能否独立钉住κ_id。

判据与理论期望（先于实现写下）：
T0 冒烟：复现第603号 G1 的逐拍规则与真 null 测地线末方向偏差（登记值
   1.407e-12），期望落在机位精度底噪内，用来证明移植口径未漂移。
T1 规则固定、测地线变：逐拍角参系数保持 k_rule=1，只把背景度规的识别式
   系数 κ_id 放开成自由参数。期望只有 κ_id=1 一档的偏差 ε 小于容差；
   若全档机器级则判据构造恒真、零信息，归约审查的缺口判断维持。
T2 规则随动：规则角参也乘 κ_id，与度规同源变化的对照。期望全档机器级，
   作为恒真对照确认「因子由识别式供给」确实使两式同步、无独立区分力。
T3 协议稳定：对 κ_id=1 档换积分步长 dlam=0.25/0.125，两档 ε 散布须小于容差。

对象类型：参数判据（κ_id 是待定参数，不是算符、构型或状态描述）。
容差：1.0e-10，从第603号 G1 的机位精度 1.407e-12 取 100 倍余量推导。
信号阈值：1.0e-6，远大于容差且远小于偏转角量级 1.6e-4，用于区分
   「显著偏离」与「机器级一致」的中间地带。
射程：二维静态弱场、测试粒子、null 档；不改任何既有判据读数。
"""
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

C_SPEED = 1.0
R0 = 1.0
B = 50.0
L = 6000.0
TH_REF = 0.002
TOL = 1.0e-10
SIGNAL = 1.0e-6
KID_SCAN = (0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2)
IMG_PATH = r"D:\software\TianXingFC\images\p1892_kappa_discrimination.png"

VERDICT = {}


def grad_theta(x, y, theta_0):
    r = math.hypot(x, y)
    if r < 1e-6:
        return 0.0, 0.0
    g = -theta_0 * R0 / r ** 3
    return g * x, g * y


def run_rule(theta_0, k_rule=1.0):
    """逐拍平行输运规则；k_rule 是角参系数（第603号口径固定为 1）。"""
    x, y = -L, B
    v = np.array([1.0, 0.0])
    T = int(2.0 * L / C_SPEED)
    dt = 1.0
    for _ in range(T):
        gx, gy = grad_theta(x, y, theta_0)
        g = np.array([gx, gy])
        dv = k_rule * 2.0 * C_SPEED ** 2 * (g - v * (v @ g) / C_SPEED ** 2) * dt
        v = v + dv
        v = v / np.linalg.norm(v) * C_SPEED
        x += v[0] * dt
        y += v[1] * dt
    return np.arctan2(v[1], v[0])


def geo_ode_kid(theta_0, kid, dlam=0.25):
    """真 null 测地线，识别式系数 κ_id 参数化。

    kid=1 时逐位退化为第603号 geo_ode(spatial=True)。
    度规 f=1-2 kid theta、h=1+2 kid theta；Christoffel 各分量随 kid
    线性缩放（1/2 与 f、h 里的 2 相消后留下的系数）。
    """
    def dth(x, y):
        r2 = x * x + y * y
        if r2 < 1e-12:
            return 0.0, 0.0
        return -theta_0 * R0 * x / (r2 * math.sqrt(r2)), -theta_0 * R0 * y / (r2 * math.sqrt(r2))

    def met(x, y):
        th = theta_0 * R0 / math.hypot(x, y)
        return 1.0 - 2.0 * kid * th, 1.0 + 2.0 * kid * th

    def deriv(s):
        _, x, y, ut, ux, uy = s
        gx, gy = dth(x, y)
        f, h = met(x, y)
        G_i00 = (-kid * gx / h, -kid * gy / h)
        G0_0i = (-kid * gx / f, -kid * gy / f)
        d = (gx, gy)

        def G_ijk(i, j, k):
            out = 0.0
            if i == j:
                out += d[k]
            if i == k:
                out += d[j]
            if j == k:
                out -= d[i]
            return kid * out / h

        sxx = G_ijk(0, 0, 0) * ux * ux + 2.0 * G_ijk(0, 0, 1) * ux * uy + G_ijk(0, 1, 1) * uy * uy
        syy = G_ijk(1, 0, 0) * ux * ux + 2.0 * G_ijk(1, 0, 1) * ux * uy + G_ijk(1, 1, 1) * uy * uy
        a0 = -2.0 * (G0_0i[0] * ut * ux + G0_0i[1] * ut * uy)
        ax = -(G_i00[0] * ut * ut + sxx)
        ay = -(G_i00[1] * ut * ut + syy)
        return (1.0, ux, uy, a0, ax, ay)

    x0, y0 = -L, B
    f0, h0 = met(x0, y0)
    s = np.array([0.0, x0, y0, math.sqrt(h0 / f0), 1.0, 0.0])
    nsteps = int(math.ceil(2.05 * L / dlam))
    for _ in range(nsteps):
        k1 = np.array(deriv(s))
        k2 = np.array(deriv(s + 0.5 * dlam * k1))
        k3 = np.array(deriv(s + 0.5 * dlam * k2))
        k4 = np.array(deriv(s + dlam * k3))
        s = s + (dlam / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        if s[1] >= L:
            break
    return np.arctan2(s[5] / s[3], s[4] / s[3])


print("=" * 74)
print("第1892号 识别式κ系数区分力判据（对象：参数判据）")
print("=" * 74)
print(f"容差 {TOL:.1e}（第603号机位精度 1.407e-12 × 100 余量），信号阈值 {SIGNAL:.1e}")

# T0 冒烟：kid=1 必须逐位复现第603号 G1 的机位读数
rule_fixed = run_rule(TH_REF, k_rule=1.0)
geo_one = geo_ode_kid(TH_REF, kid=1.0)
eps_one = abs(rule_fixed - geo_one)
print(f"\n[T0 冒烟] 规则末方向 {rule_fixed:.12e}，kid=1 测地线 {geo_one:.12e}")
print(f"  偏差 {eps_one:.3e}（第603号登记 1.407e-12，容差 {TOL:.1e}）")
VERDICT["T0"] = eps_one < TOL
print(f"  [T0] 判定：{'PASS' if VERDICT['T0'] else 'FAIL'}")

# T1 规则固定、测地线变
print("\n[T1 规则固定、测地线变] k_rule=1，扫描 κ_id")
eps_t1 = []
for kid in KID_SCAN:
    d = abs(rule_fixed - geo_ode_kid(TH_REF, kid=kid))
    eps_t1.append(d)
    tag = "机器级" if d < TOL else ("显著偏离" if d > SIGNAL else "中间带")
    print(f"  κ_id={kid:.2f}: ε={d:.6e}  {tag}")
in_tol_t1 = [kid for kid, d in zip(KID_SCAN, eps_t1) if d < TOL]
all_machine = len(in_tol_t1) == len(KID_SCAN)
unique_one = in_tol_t1 == [1.0]
VERDICT["T1"] = unique_one
print(f"  容差内档：{in_tol_t1}")
if all_machine:
    print("  判定：全档机器级 → 构造恒真、零信息，映射检验对系数无区分力")
elif unique_one:
    print("  判定：仅 κ_id=1 机器级 → 映射检验独立钉住识别式系数")
else:
    print("  判定：无唯一匹配 → 映射检验未能钉住系数（需查协议或中间带）")
print(f"  [T1] 判定：{'PASS' if VERDICT['T1'] else 'FAIL'}")

# T2 规则随动：恒真对照
print("\n[T2 规则随动（恒真对照）] k_rule=κ_id，与度规同源变化")
eps_t2 = []
for kid in KID_SCAN:
    d = abs(run_rule(TH_REF, k_rule=kid) - geo_ode_kid(TH_REF, kid=kid))
    eps_t2.append(d)
    print(f"  κ_id={kid:.2f}: ε={d:.6e}")
all_machine_t2 = all(d < TOL for d in eps_t2)
VERDICT["T2"] = all_machine_t2
print(f"  [T2] 恒真对照{'成立' if all_machine_t2 else '不成立'}："
      f"{'全档机器级，确认同源无区分力' if all_machine_t2 else '出现非机器级档，需回查因子来源'}")
print(f"  [T2] 判定：{'PASS' if VERDICT['T2'] else 'FAIL'}")

# T3 协议稳定：κ_id=1 档换积分步长
print("\n[T3 协议稳定] κ_id=1 档换积分步长 dlam")
eps_coarse = eps_t1[KID_SCAN.index(1.0)]
eps_fine = abs(rule_fixed - geo_ode_kid(TH_REF, kid=1.0, dlam=0.125))
print(f"  dlam=0.25: ε={eps_coarse:.6e}；dlam=0.125: ε={eps_fine:.6e}")
print(f"  散布 {abs(eps_coarse - eps_fine):.3e}（容差 {TOL:.1e}）")
VERDICT["T3"] = abs(eps_coarse - eps_fine) < TOL
print(f"  [T3] 判定：{'PASS' if VERDICT['T3'] else 'FAIL'}")

# 出图
fig, ax = plt.subplots(figsize=(7.2, 4.6))
ax.semilogy(KID_SCAN, [max(d, 1e-16) for d in eps_t1], "o-", label="T1 规则固定")
ax.semilogy(KID_SCAN, [max(d, 1e-16) for d in eps_t2], "s--", label="T2 规则随动")
ax.axhline(TOL, color="gray", ls=":", label=f"容差 {TOL:.0e}")
ax.axhline(SIGNAL, color="lightgray", ls=":", label=f"信号阈值 {SIGNAL:.0e}")
ax.set_xlabel("识别式系数 κ_id")
ax.set_ylabel("末方向偏差 ε")
ax.set_title("第1892号：映射检验对识别式系数的区分力")
ax.legend(fontsize=9)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(IMG_PATH, dpi=150)
plt.close(fig)
print(f"\n图已存：{IMG_PATH}")

passed = sum(VERDICT.values())
print("\n" + "=" * 74)
print(f"判定汇总：{passed}/4（" + "，".join(f"{k}={'PASS' if v else 'FAIL'}" for k, v in VERDICT.items()) + "）")
print("=" * 74)
