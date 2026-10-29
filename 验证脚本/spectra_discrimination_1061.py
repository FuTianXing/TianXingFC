# -*- coding: utf-8 -*-
"""第 1061 号：呼吸子两套谱的判别表，与「体系不量子化」前置张力的可判性。

背景（第 1059、1060 号）：
    1059 号的 DHN 谱  M_n^sin = (16 m / beta^2) sin(n beta^2 / 16)
    来自场量子化的玻尔-索末菲条件；而体系 2026-09-22 裁决「不做场算符量子化」。
    1060 号查遍四类体系离散结构，n 无直接落点；但层数通道 n in Z 与低档加性
    M_n / n -> m 相容（n<=3 偏差 <1%）。

本号判的是：若不采用 DHN 而走层数通道（离散性由 n in Z 自带，不需量子化），
谱退化为严格线性  M_n^lin = n m。
两套谱的差别有多大、在哪一档开始分开、这个分开能否被观测用来判决。

对象类型前置：被测量是「同一呼吸子家族的第 n 档静止能量」，两套谱是同一对象
的两种算法，不是两个粒子。
"""
import numpy as np

ME_MEV = 0.510998950
MMU_OVER_ME = 105.6583755 / ME_MEV
MTAU_OVER_ME = 1776.86 / ME_MEV
BETA2 = 1.0
N_MAX = int(np.floor(8.0 * np.pi / BETA2 - 1e-12))    # = 25


def m_sin(n, m=1.0):
    return (16.0 * m / BETA2) * np.sin(n * BETA2 / 16.0)


def m_lin(n, m=1.0):
    return n * m


rows = []
n_all = np.arange(1, N_MAX + 1)
lin = np.array([m_lin(n) for n in n_all])
sin = np.array([m_sin(n) for n in n_all])
reldiff = np.abs(lin - sin) / sin

# ---- P1 低档不可分：n<=3 相对差 < 1% ----
d_low = reldiff[:3]
ok_P1 = bool(np.max(d_low) < 1e-2)

# ---- P2 分道点：相对差首次超过 5% 的 n ----
idx5 = np.where(reldiff > 0.05)[0]
n_split = int(n_all[idx5[0]]) if len(idx5) else -1
ok_P2 = (n_split > 0)

# ---- P3 高档分道：n = N_MAX 的相对差 > 50% ----
d_tail = float(reldiff[-1])
ok_P3 = bool(d_tail > 0.5)

# ---- P4 端点比值：线性末档 / 正弦末档，与 n_max/16 的相对差 < 1e-3 ----
# 注：正弦末档不是精确 16（sin(25/16)=0.99997），故比值对 n_max/16 有 5e-5 的固有差
ratio_end = float(lin[-1] / sin[-1])
ok_P4 = abs(ratio_end - N_MAX / 16.0) / (N_MAX / 16.0) < 1e-3

# ---- P5 两谱对三代都不符（反向判据：差两个量级才通过）----
pred_lin3 = np.array([m_lin(n) for n in [1, 2, 3]]) / m_lin(1)
pred_sin3 = np.array([m_sin(n) for n in [1, 2, 3]]) / m_sin(1)
obs3 = np.array([1.0, MMU_OVER_ME, MTAU_OVER_ME])
dev_lin = np.max(np.abs(pred_lin3[1:] - obs3[1:]) / obs3[1:])
dev_sin = np.max(np.abs(pred_sin3[1:] - obs3[1:]) / obs3[1:])
ok_P5 = bool(dev_lin > 0.5 and dev_sin > 0.5)

# ---- P6 体系可判性：体系落点至多 3 档（1060 号），而分道点在 n>=8 ----
ok_P6 = bool(n_split > 3)

print("=" * 96)
print("第 1061 号：两套呼吸子谱的判别表与量子化前置张力的可判性")
print("=" * 96)
print(f"beta^2={BETA2}，n_max={N_MAX}；m_e={ME_MEV} MeV")
print(f"线性谱 M_n = n m；正弦谱 M_n = 16 sin(n/16) m")
print("-" * 96)

print("[P1] 低档不可分（n<=3）")
for i in range(3):
    print(f"     n={i+1}  线性 {lin[i]:.6f}  正弦 {sin[i]:.6f}  相对差 {reldiff[i]:.2e}")
print(f"     最大相对差 {np.max(d_low):.2e}（阈 1e-2）-> {'通过' if ok_P1 else '判否'}")
rows.append(("P1", "低档两谱不可分 n<=3", f"最大相对差 {np.max(d_low):.2e}", ok_P1))

print("[P2] 5% 分道点")
print(f"     首次超过 5% 的是 n={n_split}（该档相对差 {reldiff[n_split-1]:.2%}）")
print(f"     -> {'通过' if ok_P2 else '判否'}")
rows.append(("P2", "5% 分道点", f"n={n_split}", ok_P2))

print("[P3] 高档分道")
print(f"     n={N_MAX}：线性 {lin[-1]:.4f}、正弦 {sin[-1]:.4f}，相对差 {d_tail:.2%}")
print(f"     -> {'通过' if ok_P3 else '判否'}（阈 >50%）")
rows.append(("P3", "末档分道 >50%", f"{d_tail:.2%}", ok_P3))

print("[P4] 端点比值 = n_max/16")
print(f"     {lin[-1]:.4f} / {sin[-1]:.4f} = {ratio_end:.6f}（期望 {N_MAX/16.0:.6f}）")
print(f"     -> {'通过' if ok_P4 else '判否'}")
rows.append(("P4", "端点比值 = n_max/16", f"{ratio_end:.6f}", ok_P4))

print("[P5] 两谱对三代都不符（反向判据）")
print(f"     线性谱预测 1 : {pred_lin3[1]:.3f} : {pred_lin3[2]:.3f}，最大相对差 {dev_lin:.2%}")
print(f"     正弦谱预测 1 : {pred_sin3[1]:.3f} : {pred_sin3[2]:.3f}，最大相对差 {dev_sin:.2%}")
print(f"     观测 1 : {MMU_OVER_ME:.1f} : {MTAU_OVER_ME:.0f}")
print(f"     -> {'通过（两谱均判否）' if ok_P5 else '判否'}")
rows.append(("P5", "两谱对三代均不符", f"线性差 {dev_lin:.0%}、正弦差 {dev_sin:.0%}", ok_P5))

print("[P6] 体系可判性：分道点与体系落点的错位")
print(f"     分道点 n={n_split}，体系落点至多 3 档（1060 号）")
print(f"     -> {'通过（张力在可观测层是空的）' if ok_P6 else '判否'}")
rows.append(("P6", "分道点超出体系落点", f"分道 n={n_split} 对体系至多 3 档", ok_P6))

print("-" * 96)
print(f"判据 {sum(1 for *_, ok in rows if ok)}/{len(rows)}")
print()
print("判别表（单位 m_e 与 MeV）：")
print(f"     {'n':>3} {'线性':>9} {'正弦':>9} {'相对差':>8} {'线性MeV':>10} {'正弦MeV':>10}")
for n in [1, 2, 3, 5, 8, 9, 13, 19, 25]:
    i = n - 1
    print(f"     {n:3d} {lin[i]:9.4f} {sin[i]:9.4f} {reldiff[i]:8.2%} {lin[i]*ME_MEV:10.4f} {sin[i]*ME_MEV:10.4f}")
