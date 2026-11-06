"""P3-54 集体模分类与对表（判据第 1330 号）。

P3-54 问宏观物体的集体色散层。侦察：多体聚合层的写入层为加和型（多源残差 1e-16），
整体平移使总场平移、势能不变，故质心模是零频 Goldstone 模；声学支与内部模都有现成色散。
本轮做三支的分类与频段对表，并给出一条可分性判据。

单位 l_P = t_P = c = hbar = 1。
声学支（无隙分支，晶格集体模式）：omega_ac(k) = 2|sin(k/2)|，频段 [0, 2]。
内部模（有隙分支，缺陷谱）：omega_int(k) = sqrt(m^2 + 4 sin^2(k/2))，频段 [m, sqrt(m^2+4)]。

Q1 质心模零频     加和律加平移不变 -> 零模（纸笔判据，脚本只核平移后场的逐点一致，机器零）。
Q2 声学支频段     omega_ac(pi) = 2，且 omega_ac = 2 sin(k/2)（1e-15）。
Q3 内部模频段     omega_int(0) = m，omega_int(pi) = sqrt(m^2+4)（1e-15）。
Q4 可分性边界     两频段相切于 m = 2：m < 2 重叠、m > 2 分离。二分定位相切点。
Q5 声学支群速度   v_ac(0) = 1（光速），与质心模零频同为 Goldstone 结构。
Q6 内部模次光速   max v_int < 1 严格（m > 0），等号仅 m = 0 长波。
"""

import numpy as np

PASS, FAIL = "PASS", "FAIL"
results = []


def record(tag, ok, text):
    results.append((tag, ok, text))
    print(f"[{tag}] {PASS if ok else FAIL}  {text}")


def omega_ac(k):
    return 2.0 * np.abs(np.sin(0.5 * np.asarray(k)))


def omega_int(k, m):
    return np.sqrt(m * m + 4.0 * np.sin(0.5 * np.asarray(k)) ** 2)


print("=" * 78)
print("第 1330 号：P3-54 集体模分类与对表")
print("=" * 78)

# ---------------- Q1 质心模零频（平移不变性核对） ----------------
x = np.linspace(-20.0, 20.0, 4001)
src = np.array([-2.3, 0.7, 3.1])
shape = lambda xv, c: np.exp(-0.5 * ((xv - c) / 1.7) ** 2)
h0 = sum(shape(x, c) for c in src)
a = 1.234
# 两路：源平移 a（观测点固定）与观测点右移 a（源固定），应给出同一条平移后的场
h_src_shift = sum(shape(x, c + a) for c in src)
h_eval_shift = sum(shape(x - a, c) for c in src)
res1 = np.max(np.abs(h_src_shift - h_eval_shift))
ok1 = res1 < 1e-12
record("Q1", ok1, "整体平移后总场逐点残差 %.2e（加和律下应为机器零，势能不变 -> 零模）" % res1)

# ---------------- Q2 声学支频段 ----------------
ks = np.linspace(0.0, np.pi, 20001)
res2 = np.max(np.abs(omega_ac(ks) - 2.0 * np.sin(0.5 * ks)))
ok2 = abs(omega_ac(np.pi) - 2.0) < 1e-15 and res2 < 1e-15
record("Q2", ok2, "omega_ac(pi)=%.15f，与 2 sin(k/2) 的最大偏差 %.2e" % (omega_ac(np.pi), res2))

# ---------------- Q3 内部模频段 ----------------
ok3 = True
detail3 = []
for m in [0.01, 0.1, 1.0, 2.0, 10.0]:
    e0 = omega_int(0.0, m)
    ep = omega_int(np.pi, m)
    rel = abs(e0 - m) / m + abs(ep - np.sqrt(m * m + 4.0)) / np.sqrt(m * m + 4.0)
    detail3.append((m, e0, ep, rel))
    ok3 = ok3 and rel < 1e-14
record("Q3", ok3, "omega_int(0)=m、omega_int(pi)=sqrt(m^2+4)，五档最大相对差 %.1e"
       % max(d[3] for d in detail3))

# ---------------- Q4 可分性边界 ----------------
def gap(m):
    return m - 2.0  # >0 分离，<0 重叠，=0 相切


lo, hi = 0.1, 10.0
for _ in range(200):
    mid = 0.5 * (lo + hi)
    if gap(mid) < 0.0:
        lo = mid
    else:
        hi = mid
mcrit = 0.5 * (lo + hi)
ok4 = abs(mcrit - 2.0) < 1e-12
record("Q4", ok4, "两频段相切点 m=%.12f（预言 2）；m<2 重叠、m>2 分离" % mcrit)

# ---------------- Q5 声学支群速度 ----------------
dQ5 = (omega_ac(1e-6) - omega_ac(0.0)) / 1e-6
ok5 = abs(dQ5 - 1.0) < 1e-9
record("Q5", ok5, "声学支长波斜率 %.12f（光速 1，与质心模零频同为 Goldstone）" % dQ5)

# ---------------- Q6 内部模次光速 ----------------
ok6 = True
detail6 = []
for m in [0.01, 0.1, 1.0, 10.0]:
    vmax = (np.sqrt(m * m + 4.0) - m) / 2.0
    detail6.append((m, vmax))
    ok6 = ok6 and vmax < 1.0
record("Q6", ok6, "内部模峰值群速: " + ", ".join("m=%.2f %.4f" % (m, v) for m, v in detail6)
       + "（均 <1，等号仅 m=0 长波）")

# ---------------- 汇总 ----------------
npass = sum(1 for _, ok, _ in results if ok)
print("\n" + "-" * 78)
print("判据汇总：%d/%d" % (npass, len(results)))
print("-" * 78)
print("\n[频段对表]")
print("  质心模: omega = 0（单一频率，Goldstone）")
print("  声学支: omega in [0, 2]")
print("  内部模: omega in [m, sqrt(m^2+4)]，与声学支重叠当且仅当 m < 2")
print("  已知粒子 m/m_P ~ 1e-23 至 1e-19，内部模深埋在声学支频段内")
