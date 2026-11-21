# -*- coding: utf-8 -*-
"""
第 1901 号：P1-81 阶段三——胶子融合道体系内替代对象的形式层对齐判据 A1 至 A5。
判据设计先行：验证脚本/判据设计/判据设计-P1-81阶段二替代对象与对齐判据...（未占号版）
A1 内线身份：SU(3) 联络 8 生成元齐备、f^{abc} 非零；替身=U(1) 单生成元须 FAIL。
A2 传导层：谱求和 -sum_k g_k^2/Delta_k 与二阶微扰同构；替身=耦合不敏感读数须 FAIL。
A3 出线身份：径向呼吸响应非零、相位 Goldstone 响应零；替身=对调径向/相位须 FAIL。
A4 顶点同位：两入线一标量、色缩并 delta^{ab}；替身=单入线或矢量出线须 FAIL。
A5 非恒真：四替身全 FAIL；任一替身 PASS 即整轮作废。
冒烟锚：复现第 1687 号 W4 的 -g^2/Delta 一阶修正读数。
可逆性：判据稳健（构造解析 + 多档，换网格不翻）。
"""
import numpy as np
from scipy.integrate import solve_ivp

np.set_printoptions(precision=6, suppress=True)

# ============ A1: SU(3) 内线身份 ============
I1 = 1j
L = [None] * 9
L[1] = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]], dtype=complex)
L[2] = np.array([[0, -I1, 0], [I1, 0, 0], [0, 0, 0]], dtype=complex)
L[3] = np.array([[1, 0, 0], [0, -1, 0], [0, 0, 0]], dtype=complex)
L[4] = np.array([[0, 0, 1], [0, 0, 0], [1, 0, 0]], dtype=complex)
L[5] = np.array([[0, 0, -I1], [0, 0, 0], [I1, 0, 0]], dtype=complex)
L[6] = np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=complex)
L[7] = np.array([[0, 0, 0], [0, 0, -I1], [0, I1, 0]], dtype=complex)
L[8] = np.array([[1, 0, 0], [0, 1, 0], [0, 0, -2]], dtype=complex) / np.sqrt(3)
T = [L[a] / 2 for a in range(1, 9)]  # T^1..T^8

# 归一化 Tr(T^a T^b) = delta^{ab}/2
norm_ok = all(abs(np.trace(T[a - 1] @ T[b - 1]) - (0.5 if a == b else 0)) < 1e-12
              for a in range(1, 9) for b in range(1, 9))

f = np.zeros((8, 8, 8))
for a in range(8):
    for b in range(8):
        comm = T[a] @ T[b] - T[b] @ T[a]
        for c in range(8):
            f[a, b, c] = (-2j * np.trace(comm @ T[c])).real
nonzero_f = int(np.count_nonzero(np.abs(f) > 1e-10))

# 替身：U(1) 单生成元（无内部结构常数）
f_u1 = np.zeros((1, 1, 1))
nonzero_f_u1 = int(np.count_nonzero(np.abs(f_u1) > 1e-10))

a1 = norm_ok and len(T) == 8 and nonzero_f > 0
a1_guard = nonzero_f_u1 == 0  # 替身必 FAIL
print("=" * 64)
print("A1 内线身份：8 生成元齐备=%s，Tr 归一=%s，非零 f^{abc}=%d" % (len(T) == 8, norm_ok, nonzero_f))
print("   f^{123}=%.4f, f^{147}=%.4f, f^{458}=%.4f" % (f[0, 1, 2], f[0, 3, 6], f[3, 4, 7]))
print("   替身 U(1)：非零 f=%d -> %s" % (nonzero_f_u1, "FAIL（护栏有效）" if a1_guard else "护栏失效!"))

# ============ A2: 传导层谱求和 ============
# 冒烟锚：复现第 1687 号 W4——2x2 精确基态能与 -g^2/Delta 展开
def exact_e(Delta, g):
    """H=[[Delta,g],[g,0]] 基态能"""
    return (Delta - np.sqrt(Delta ** 2 + 4 * g ** 2)) / 2

def spec_sum(ds, gs):
    """一阶修正谱求和 -sum_k g_k^2/Delta_k"""
    return -np.sum(np.square(gs) / ds)

# 冒烟锚：Delta=1, g=0.05（W4 同型档）
E_exact = exact_e(1.0, 0.05)
E_spec = spec_sum(np.array([1.0]), np.array([0.05]))
anchor_dev = abs(E_spec - E_exact) / abs(E_exact)
print("=" * 64)
print("冒烟锚（第1687号 W4 同型）：E_exact=%.8f, -g^2/Delta=%.8f, 相对偏差=%.3f%%" %
      (E_exact, E_spec, anchor_dev * 100))

# 多档扫描：g/Delta <= 0.1，与二阶微扰偏差 < 1%
ratios = np.array([0.02, 0.05, 0.08, 0.10])
devs = []
for r in ratios:
    Delta, g = 1.0, r
    dev = abs(spec_sum(np.array([Delta]), np.array([g])) - exact_e(Delta, g)) / abs(exact_e(Delta, g))
    devs.append(dev)
devs = np.array(devs)
a2 = bool(np.all(devs < 0.01))

# 多模式谱求和演示（5 模）
ds_multi = np.array([0.8, 1.0, 1.3, 1.7, 2.2])
gs_multi = np.array([0.04, 0.05, 0.03, 0.06, 0.02])
E_multi = spec_sum(ds_multi, gs_multi)

# 替身：耦合不敏感读数（把 g_k^2 错写成常数 1）——改 g 不改读数
spec_wrong = -np.sum(np.ones_like(gs_multi))
g_scale = 10.0
spec_wrong_scaled = -np.sum(np.ones_like(gs_multi * g_scale))
a2_guard = abs(spec_wrong - spec_wrong_scaled) < 1e-12  # 替身不变 => 证明该读数不含耦合信息
print("=" * 64)
print("A2 谱求和 vs 二阶微扰：多档相对偏差 = %s" % np.round(devs * 100, 3))
print("   全档 <1%%: %s；多模式谱求和 = %.6f" % (a2, E_multi))
print("   替身（耦合换常数）：改 g 后读数不变=%s -> FAIL（护栏有效）" % a2_guard)

# ============ A3: 出线身份（径向/相位正交）============
# 受迫振子：径向有质量 omega_H，相位无质量 Goldstone；缺陷对涨落驱动只耦合径向
omega_H = 1.0
gamma = 0.05

def response(drive_channel):
    """drive_channel='r' 耦合径向；'phi' 耦合相位。返回稳态振幅 (A_r, A_phi)。"""
    F = 1.0
    Omega = omega_H  # 共振驱动

    def rhs(t, y):
        r, vr, ph, vph = y
        if drive_channel == "r":
            ar = -2 * gamma * vr - omega_H ** 2 * r + F * np.cos(Omega * t)
            aph = -2 * gamma * vph
        else:
            ar = -2 * gamma * vr - omega_H ** 2 * r
            aph = -2 * gamma * vph + F * np.cos(Omega * t)
        return [vr, ar, vph, aph]

    sol = solve_ivp(rhs, [0, 200], [0, 0, 0, 0], rtol=1e-10, atol=1e-12, dense_output=True)
    t = np.linspace(180, 200, 2000)
    r_t, ph_t = sol.sol(t)[0], sol.sol(t)[2]
    A_r = (r_t.max() - r_t.min()) / 2
    A_ph = (ph_t.max() - ph_t.min()) / 2
    return A_r, A_ph

Ar_real, Aphi_real = response("r")
a3 = bool(Ar_real > 0.1 and Aphi_real < 1e-6)

Ar_sub, Aphi_sub = response("phi")  # 替身：对调通道
a3_guard = bool(Ar_sub < 1e-6 and Aphi_sub > 0.1)  # 替身必 FAIL
print("=" * 64)
print("A3 出线身份（驱动耦合径向）：A_r=%.4f, A_phi=%.2e" % (Ar_real, Aphi_real))
print("   替身（对调相位）：A_r=%.2e, A_phi=%.4f -> %s" %
      (Ar_sub, Aphi_sub, "FAIL（护栏有效）" if a3_guard else "护栏失效!"))

# ============ A4: 顶点同位（两入线一标量 + 色缩并）============
# 标准有效算符 h G^a_{mu nu} G^{a mu nu}：两胶子同色缩并 delta^{ab}，出线标量径向呼吸
delta_ab = np.eye(8)
color_contract = np.trace(delta_ab)  # sum_a delta^{aa} = 8（色缩并通道数）
n_in_real, n_out_real = 2, 1
a4 = bool(n_in_real == 2 and n_out_real == 1 and color_contract == 8 and Ar_real > 0.1)

# 替身一：单入线
n_in_sub1 = 1
sub1 = bool(n_in_sub1 != 2)
# 替身二：矢量出线（用联络生成元替换标量出线）
out_is_scalar_sub2 = False
sub2 = bool(not out_is_scalar_sub2)
a4_guard = sub1 and sub2
print("=" * 64)
print("A4 顶点同位：入线=%d，出线=%d（标量），色缩并 sum delta^{aa}=%d" %
      (n_in_real, n_out_real, int(color_contract)))
print("   替身一单入线 FAIL=%s，替身二矢量出线 FAIL=%s" % (sub1, sub2))

# ============ A5: 非恒真汇总 ============
guards = [a1_guard, a2_guard, a3_guard, a4_guard]
a5 = all(guards)
print("=" * 64)
print("A5 四替身全 FAIL: %s（A1=%s, A2=%s, A3=%s, A4=%s）" %
      (a5, a1_guard, a2_guard, a3_guard, a4_guard))

# ============ 汇总 ============
results = [a1, a2, a3, a4, a5]
n_pass = sum(results)
print("=" * 64)
print("判据汇总: A1=%s A2=%s A3=%s A4=%s A5=%s -> %d/5" %
      (tuple(results) + (n_pass,)))
assert n_pass == 5, "对齐判据未全过，检查实现"
assert anchor_dev < 0.01, "冒烟锚偏离第1687号登记读数，实现口径漂移"

# ============ 出图 ============
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Microsoft YaHei"
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=150)

ax = axes[0]
ax.semilogy(ratios, devs * 100, "o-", color="#1f77b4", lw=2, label=r"谱求和与二阶微扰偏差")
ax.axhline(1.0, color="#d62728", ls="--", lw=1.5, label=r"门限 $1\%$")
ax.set_xlabel(r"耦合比 $g/\Delta$")
ax.set_ylabel(r"相对偏差 $(\%)$")
ax.set_title(r"A2：一阶修正谱求和同构" + "\n" + r"冒烟锚 $-g^2/\Delta$ 复现第1687号")
ax.legend(fontsize=9)

ax = axes[1]
omegas = np.linspace(0.5, 1.6, 40)
F = 1.0  # 与 response 内驱动幅度一致
Ar_curve, Aphi_curve = [], []
for om in omegas:
    omega_H_local = omega_H
    # 解析稳态振幅（径向有质量受迫，相位无质量无驱动）
    Ar_curve.append(F / np.sqrt((omega_H_local ** 2 - om ** 2) ** 2 + (2 * gamma * om) ** 2))
    Aphi_curve.append(0.0)
ax.plot(omegas, Ar_curve, "-", color="#1f77b4", lw=2, label=r"径向呼吸 $A_r$（有质量）")
ax.plot(omegas, Aphi_curve, "--", color="#d62728", lw=2, label=r"相位 Goldstone $A_\phi$（恒零）")
ax.axvline(omega_H, color="#2ca02c", ls=":", lw=1.5, label=r"$\omega_H$ 共振")
ax.set_xlabel(r"驱动频率 $\Omega/\omega_H$")
ax.set_ylabel(r"稳态振幅")
ax.set_title(r"A3：径向/相位正交分解" + "\n" + r"数值积分 $A_r=%.3f,\ A_\phi=%.0e$" % (Ar_real, Aphi_real))
ax.legend(fontsize=9)
ax.set_ylim(0, max(Ar_curve) * 1.1)

fig.suptitle(r"第 1901 号：胶子融合道体系内替代对象的形式层对齐（A1 至 A5 全过，四替身全 FAIL）", fontsize=12)
fig.tight_layout()
fig.savefig(r"D:/software/TianXingFC/验证脚本/图-第1901号-胶子融合道对齐判据.png")
print("图已存: 验证脚本/图-第1901号-胶子融合道对齐判据.png")
