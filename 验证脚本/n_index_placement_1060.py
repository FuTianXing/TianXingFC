# -*- coding: utf-8 -*-
"""第 1060 号：呼吸子量子数 n 的体系落点检索。

对象类型前置（本号的整个要害）：
    DHN 的 n   —— 呼吸子的**能级指标**（第几个束缚态），定义域 1..[8 pi/beta^2]
    体系的层数 n —— 沿法线轴的**满周闭合累计计数**（公理体系 §2 第 34 行），n in Z 无上界
两个都写作 n，都在整数上取值，但不是同一对象。本号判的是二者能否对应，
不是「名字一样所以是同一个」。

体系里可查的离散结构（候选落点）共四类：
    (a) 层数 n（满周计数，无上界）
    (b) Z_3 三分量（theta^x, theta^y, theta^z）
    (c) 模态基 delta_1, delta_2（第 835 号；Phi 为 Goldstone 零模不算独立档）
    (d) 绕数 / 准拓扑荷（breather 的净绕数为 0）

判定口径：一个候选要被接受，必须同时给出 (i) 档数与 DHN 谱一致，(ii) 质量-
指标关系与 M_n 一致。只满足一条不算。
"""
import numpy as np

ME_MEV = 0.510998950
M_ME = 1.0                 # 场量子质量（自然单位 m=1）
MMU_OVER_ME = 105.6583755 / ME_MEV
MTAU_OVER_ME = 1776.86 / ME_MEV


def dhn(beta2, m=1.0):
    n_max = int(np.floor(8.0 * np.pi / beta2 - 1e-12))
    n = np.arange(1, n_max + 1)
    return n, (16.0 * m / beta2) * np.sin(n * beta2 / 16.0), n_max


rows = []

# ---- N1 低档加性：M_n/n 对 m 的偏差（n<=3）----
n1, M1, nmax1 = dhn(1.0)
ratio = M1 / n1                      # 逐档的「每档平均质量」
dev1 = np.abs(ratio[:3] - M_ME) / M_ME
ok_N1 = bool(np.max(dev1) < 1e-2)

# ---- N2 全长漂移：加性在全谱失效 ----
dev_all = np.abs(ratio - M_ME) / M_ME
d_tail = dev_all[-1]
ok_N2 = bool(d_tail > 0.3)           # 判据是「必须失效」，不是「必须成立」

# ---- N3 n_max 随 beta 变化，不是体系定数 ----
b2_list = [0.5, 1.0, 2.0, 4.0, 8.0]
n3 = [(b2, int(np.floor(8.0 * np.pi / b2 - 1e-12))) for b2 in b2_list]
ok_N3 = len({v for _, v in n3}) == len(n3)      # 五档互不相同

# ---- N4 Z_3 候选：三档与三代之比 ----
# 理论期望（先于读数写下）：若 n 被 Z_3 截到 3 档，三代质量比应等于 M_1:M_2:M_3。
# 判据写成「严重不符才算通过」，因为本候选的可否证点就在比值上。
pred_3 = M1[:3] / M1[0]
obs_3 = np.array([1.0, MMU_OVER_ME, MTAU_OVER_ME])
d_mu = abs(pred_3[1] - obs_3[1]) / obs_3[1]
d_tau = abs(pred_3[2] - obs_3[2]) / obs_3[2]
ok_N4 = bool(d_mu > 0.5 and d_tau > 0.5)       # 期望：严重不符
# ---- N5 模态基候选：delta_1, delta_2 两模式 ----
n_modes = 2
ok_N5 = bool(n_modes != nmax1)                 # 期望：档数不符

# ---- N6 四类候选的联合判定表（读数）----
cand = [
    ("层数 n（无上界）", "无截断，与 1..25 不符", "低档加性 n<=3 成立（偏差 <1%），全谱失效（n=25 偏差 36%）", "部分"),
    ("Z_3 三分量", "3 档", f"三代比预测 1:{pred_3[1]:.3f}:{pred_3[2]:.3f} 对观测 1:{MMU_OVER_ME:.1f}:{MTAU_OVER_ME:.0f}", "判否"),
    ("模态基 2 模式", "2 档", f"对 25 档，差 {nmax1 - n_modes} 档", "判否"),
    ("绕数 / 准拓扑荷", "breather 净绕数 0", "无整数指标可用", "判否"),
]

print("=" * 96)
print("第 1060 号：呼吸子量子数 n 的体系落点检索")
print("=" * 96)
print(f"DHN 谱 beta=1：n_max={nmax1}，M_1={M1[0]:.6f} m，M_n_max={M1[-1]:.6f} m")
print(f"观测质量比：m_mu/m_e={MMU_OVER_ME:.4f}，m_tau/m_e={MTAU_OVER_ME:.2f}")
print("-" * 96)

print("[N1] 低档加性 M_n/n 与 m")
for i in range(3):
    print(f"     n={i+1}  M_n/n={ratio[i]:.6f} m  偏差 {dev1[i]:.2e}")
print(f"     最大偏差 {np.max(dev1):.2e}（阈 1e-2）-> {'通过' if ok_N1 else '判否'}")
rows.append(("N1", "低档加性 n<=3", f"最大偏差 {np.max(dev1):.2e}", ok_N1))

print("[N2] 全谱加性失效（判据要求必须失效）")
print(f"     n=1 给 {ratio[0]:.6f} m，n=8 给 {ratio[7]:.6f} m，n={nmax1} 给 {ratio[-1]:.6f} m")
print(f"     全长漂移 {d_tail:.2%}（阈 >30%）-> {'通过' if ok_N2 else '判否'}")
rows.append(("N2", "全谱加性失效（判据反向）", f"n={nmax1} 档漂移 {d_tail:.2%}", ok_N2))

print("[N3] n_max 随 beta 变化")
for b2, nm_ in n3:
    print(f"     beta^2={b2:.1f}  n_max={nm_:2d}")
print(f"     五档互不相同 -> {'通过' if ok_N3 else '判否'}")
rows.append(("N3", "n_max 随 beta 变（非体系定数）", "、".join(f"{b}:{v}" for b, v in n3), ok_N3))

print("[N4] Z_3 三档对三代（判据形式：严重不符才通过）")
print(f"     预测比 1 : {pred_3[1]:.3f} : {pred_3[2]:.3f}")
print(f"     观测比 1 : {MMU_OVER_ME:.1f} : {MTAU_OVER_ME:.0f}")
print(f"     相对差 mu {d_mu:.2%}、tau {d_tau:.2%} -> {'通过（候选判否）' if ok_N4 else '判否（候选未被否定）'}")
rows.append(("N4", "Z_3 三档候选（期望判否）", f"mu 差 {d_mu:.2%}、tau 差 {d_tau:.2%}", ok_N4))

print("[N5] 模态基两模式对 25 档（判据形式：档数不符才通过）")
print(f"     模式数 {n_modes}，n_max {nmax1} -> {'通过（候选判否）' if ok_N5 else '判否（候选未被否定）'}")
rows.append(("N5", "模态基候选（期望判否）", f"{n_modes} 档对 {nmax1} 档", ok_N5))

print("[N6] 四类候选联合判定")
for name, count, relation, verdict in cand:
    print(f"     {name:<16} 档数：{count}")
    print(f"     {'':<16} 关系：{relation}")
    print(f"     {'':<16} 判定：{verdict}")

print("-" * 96)
print(f"判据 {sum(1 for *_, ok in rows if ok)}/{len(rows)}")
print()
print("加性漂移表（M_n/n 相对 m）：")
for i in [0, 1, 2, 4, 7, 12, 18, nmax1 - 1]:
    print(f"     n={i+1:2d}  M_n/n={ratio[i]:.6f} m  偏离 {dev_all[i]:.2%}")
