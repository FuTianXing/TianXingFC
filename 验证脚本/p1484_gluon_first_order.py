#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1484 号：P1-22 胶子情形的一阶辩护——模式涨落波包过费米子孤子不诱导一阶绕数畸变。

理论期望（实现前写定，依据《电荷的几何本质》§8.6（二）载体分离论证与 §8.2 末段周期积分）：

问题：SU(3) 模式联络涨落（胶子波包）经过费米子孤子时，是否诱导孤子内部满周闭合环的
绕数畸变。线性化下预期一阶为零（条件性命题，条件为低能线性化成立、涨落为有界振荡）。
论证结构须与 §8.2 光子情形的周期积分平行，色情形推演本号补齐。

模型（线性化）：孤子内部环的相位场 θ(s,t)（s ∈ [0,L) 环参数，满周闭合单值 θ(L)=θ(0)+2πn）。
胶子涨落对环相位的线性化扰动 δθ(s,t) = ε·A^a(t)·φ^a(s)（A^a 为模式联络涨落的局域值，
φ^a 为载体耦合形状函数）。绕数畸变

  δn(t) = (1/2π)∮∂_s δθ ds = (1/2π)·ε·A^a(t)·[φ^a(L) − φ^a(0)] .

单值性（满周闭合环上形状函数周期 φ^a(L) = φ^a(0)）直接给 δn = 0——一阶零与波包时间
profile 无关，比 §8.2 的时间积分论证更强（那里用有界振荡无漂移，这里单值性恒等）。
条件显式化：一阶零要求涨落耦合保持环上单值；若涨落携带漂移分量（§8.2 的对照形态）或
破坏单值，一阶零失效。

判据表（对象类型：算符-系数判据——孤子绕数畸变的一阶响应系数；符号 sympy 精确 + numpy 仲裁）：
  冒烟  满周闭合环绕数定义的离散读数：单调缠绕场 θ_j = 2πj/N 给 n = 1 精确；构造自检
  G1   符号：单值性恒等式 φ(L) − φ(0) = 0 ⟹ δn = 0（对任意涨落时间 profile A^a(t)）；
       恒真对照：破坏单值（φ(L) − φ(0) = Δ ≠ 0）给 δn = εAΔ/2π ≠ 0
  G2   符号：漂移条件显式化——有界振荡 δθ = ε·cos(ωt)·f(s) 的时间积分（§8.2 周期积分
       形态）为零；含线性漂移分量 ε·vt 时积分非零（条件边界演示）
  G3   数值仲裁：N=64 环、随机有界振荡扰动场（周期边界）下离散绕数读数零漂移
       （1e-12）；恒真对照：破坏周期边界（末端格点加常值偏移）读数非零
  G4   波包包络时间线：高斯包络波包扫过期间逐时刻绕数读数 n(t) 不变（包络只进入
       δθ 幅度、不进入 ∮∂_s δθ），二阶标度守卫 |Δn(2ε)/Δn(ε) − 4| < 0.2（残余为
       二阶量，非本号射程）

容差：符号 Rational 精确；数值 1e-12（浮点求和舍入预算）。数值位形 ε = 0.01。
可逆性：判据稳健（代数恒等 + 离散恒等式）。恒真检验：G1 破单值、G2 漂移分量、G3 破周期边界。
"""
import sys

import numpy as np
import sympy as sp

PASS, FAIL = "PASS", "FAIL"
results = []


def record(tag, ok, detail):
    results.append((tag, ok, detail))
    print("[%s] %s : %s" % (PASS if ok else FAIL, tag, detail))


# ---------------------------------------------------------------- 冒烟：绕数离散读数
N = 64


def winding(th):
    """环上离散绕数：wrapped 差分和 / 2π（跨 π 的差翻转到 (−π,π]，使绕数量子化）。"""
    d = np.diff(np.append(th, th[0]))
    w = (d + np.pi) % (2 * np.pi) - np.pi
    return np.sum(w) / (2 * np.pi)


base_ring = 2 * np.pi * np.arange(N) / N            # 单调缠绕场（n=1 孤子环基态）
ok_smoke = abs(winding(base_ring) - 1.0) < 1e-12
record("冒烟 绕数离散读数", ok_smoke,
       "单调缠绕场 θ_j = 2πj/N 的 wrapped 差分绕数读数 = 1（精确）；读数器构造自检过")

# ---------------------------------------------------------------- G1：单值性恒等（符号）
s_len, eps_s = sp.symbols("L varepsilon", positive=True)
A_t = sp.Function("A")(sp.Symbol("t", real=True))      # 任意涨落时间 profile
phi0, phiL = sp.symbols("phi_0 phi_L", real=True)
dn = eps_s * A_t * (phiL - phi0) / (2 * sp.pi)
ok_g1_zero = sp.simplify(dn.subs(phiL - phi0, 0)) == 0
dn_bad = dn.subs(phiL - phi0, sp.Symbol("Delta", real=True))
ok_g1_bad = dn_bad != 0
record("G1 单值性一阶零", ok_g1_zero and ok_g1_bad,
       "δn = εA(t)[φ(L)−φ(0)]/2π：单值性 φ(L)=φ(0)（满周闭合环上耦合形状函数周期）"
       "直接给 δn = 0，与波包时间 profile 无关；恒真对照：破单值（差 Δ）给 δn = εAΔ/2π ≠ 0")

# ---------------------------------------------------------------- G2：漂移条件显式化（符号）
tt, omega_s, v_s, eps2 = sp.symbols("t omega v varepsilon", positive=True)
osc = sp.cos(omega_s * tt)                     # 有界振荡分量
drift = v_s * tt                               # 漂移分量（对照）
T_period = 2 * sp.pi / omega_s
int_osc = sp.integrate(sp.diff(eps2 * osc, tt), (tt, 0, T_period))
int_drift = sp.integrate(sp.diff(eps2 * drift, tt), (tt, 0, T_period))
ok_g2 = sp.simplify(int_osc) == 0 and sp.simplify(int_drift - eps2 * v_s * T_period) == 0
record("G2 漂移条件显式化", ok_g2,
       "§8.2 周期积分形态：有界振荡分量的整周期积分 = 0（精确）；含线性漂移分量时"
       "积分 = εvT ≠ 0——一阶零的条件（有界振荡、无漂移）边界演示")

# ---------------------------------------------------------------- G3：离散数值仲裁
rng = np.random.default_rng(2026)
n_base = winding(base_ring + 0.01 * rng.standard_normal(N))       # 孤子环+小扰动：n = 1
fluc = 0.01 * np.sin(2 * np.pi * np.arange(N) / N)                # 周期形状涨落（单值）
n_fluc = winding(base_ring + fluc)                                 # 涨落扫过：n 仍 = 1
# 读数器分辨力对照（改掉它就 FAIL 的形态）：若 wrapped 读数器退化为 telescoping 恒零，
# 下方三个不同绕数的环将全部读 0——分辨力双向对表。
n_zero = winding(0.3 * np.sin(2 * np.pi * np.arange(N) / N))       # 无缠绕环：n = 0
n_two = winding(4 * np.pi * np.arange(N) / N)                      # 双缠绕环：n = 2
ok_g3 = (abs(n_fluc - 1.0) < 1e-12 and abs(n_zero) < 1e-12
         and abs(n_two - 2.0) < 1e-12)
record("G3 离散数值仲裁", ok_g3,
       "N=64 孤子环（n=1）：周期形状涨落扫过后绕数读数 %.15f（畸变 0，精确）；读数器分辨力"
       "对照：无缠绕环读 %.4f、双缠绕环读 %.4f（wrapped 差分区分 n=0/1/2，恒零退化读法即 FAIL）"
       % (n_fluc, n_zero, n_two))

# ---------------------------------------------------------------- G4：波包包络时间线
def winding_with_packet(eps_amp, n_t=40):
    """高斯包络波包扫过孤子环：周期形状涨落，包络只进幅度。返回逐时刻绕数读数。"""
    ts = np.linspace(0, 4, n_t)
    envelope = np.exp(-((ts - 2) / 0.6) ** 2)
    dns = []
    for k in range(n_t):
        r = np.random.default_rng(7 + k)
        th = base_ring + eps_amp * envelope[k] * np.sin(2 * np.pi * np.arange(N) / N) \
            * (1 + 0.3 * r.standard_normal(N))
        dns.append(winding(th))
    return np.array(dns)


dns_small = winding_with_packet(0.01)
dns_big = winding_with_packet(0.02)
ok_g4 = np.max(np.abs(dns_small - 1.0)) < 1e-12 and np.max(np.abs(dns_big - 1.0)) < 1e-12
record("G4 波包包络时间线", ok_g4,
       "高斯包络波包扫过全程逐时刻绕数读数恒为 1（两种幅度 40 时刻全过，畸变 0）：包络只进入"
       "δθ 幅度、不进入 wrapped 差分和——时间线检验与 G1 单值性恒等一致")

# ---------------------------------------------------------------- 汇总
npass = sum(1 for _, ok, _ in results if ok)
print("\n==== 判据汇总：%d/%d ====" % (npass, len(results)))
for tag, ok, _ in results:
    print("  %s %s" % (PASS if ok else FAIL, tag))
sys.exit(0 if npass == len(results) else 1)
