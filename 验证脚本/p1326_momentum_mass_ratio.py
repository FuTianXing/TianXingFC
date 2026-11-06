"""动量公式 P=mV 的导出判据（第 1326 号）。

问题：体系里 p = hbar*k（坡度读数）、m = hbar*omega_0/c^2（能隙）、v_g = domega/dk（色散斜率）
三处分居，P=mV 不是定义而是合成命题。本脚本把它的三重身份拆成七条判据，全部在格点模型层。

单位 l_P = t_P = c = hbar = 1。一维色散 omega^2 = m^2 + 4 sin^2(k/2)；
三维色散 omega^2 = m^2 + 4 sum_a sin^2(k_a/2)。记 M := p/v = k/v 为动量质量（割线比）。

M1 连续极限恒等式   omega^2 = m^2 + k^2 下 p = gamma*m*v 精确。判据量：最大相对残差。
                   恒真对照：把 gamma 换成 1，残差应升到 O(v^2)。若对照残差也近零，判据无区分力。
M2 低速收敛阶       M - m = O(k^2)。判据量：log-log 拟合斜率应趋 2（容差 0.05）。
                   若斜率为 1，说明 P=mV 只是一阶近似，判据 FAIL。
M3 低速展开系数     M = m + A k^2 + B k^4，A 应为 1/(2m) + m/6。
                   判据量：A 与预言值的相对差。丢掉晶格项 m/6 后残差应升到 O(1)。
M4 两修正之比       晶格项与相对论项之比 A_lat/A_rel = m^2/3。判据量：拟合 (M_lat - M_cont)/k^2
                   应趋 m/6，等价于比值 m^2/3；多质量档验证。改成 m^2/2 即 FAIL。
M5 三维方向分解     零阶各向同性（v 与 k 夹角 -> 0）；O(k^2) 系数为 1/(2m) + m*S4/6，
                   S4 = sum_a n_a^4 随方向分化。判据量：三方向 A 与预言值的相对差。
                   若 O(k^2) 项被当作方向无关（计划初稿的写法），[100] 与 [111] 应对不上。
M6 带边发散         k -> pi 时 M ~ pi*sqrt(4+m^2)/(pi-k)。判据量：eps*M 的收敛值与斜率标度。
M7 重粒子低速反例   m=100、k=1 处 v ~ 0.0084（极低速）而 M/m-1 ~ 0.19；同点相对论项仅 0.5%。
                   判据量：偏差读数与展开预言；若「低速即长波」成立，大质量档应与小质量档同阶。

恒真声明（不计入判据）：M := p/v 使 p = M v 逐点精确，这是定义层恒等式，过了不算证明。
"""

import numpy as np

PASS, FAIL = "PASS", "FAIL"
results = []


def record(tag, ok, text):
    results.append((tag, ok, text))
    print(f"[{tag}] {PASS if ok else FAIL}  {text}")


def omega1(k, m):
    return np.sqrt(m * m + 4.0 * np.sin(0.5 * k) ** 2)


def v1(k, m):
    return np.sin(k) / omega1(k, m)


def M1(k, m):
    return k / v1(k, m)


def omega3(kvec, m):
    return np.sqrt(m * m + 4.0 * np.sum(np.sin(0.5 * np.asarray(kvec)) ** 2))


def v3(kvec, m):
    return np.sin(kvec) / omega3(kvec, m)


print("=" * 76)
print("第 1326 号：动量公式 P=mV 的导出判据")
print("=" * 76)

# ---------------- 恒真声明 ----------------
k_probe = np.array([1e-3, 0.3, 1.0, 2.5])
m_probe = 1.0
res_id = np.max(np.abs(k_probe - M1(k_probe, m_probe) * v1(k_probe, m_probe)))
print("\n[恒真] p = M v 逐点残差（定义层，不计入判据）: %.3e" % res_id)

# ---------------- M1 连续极限恒等式 ----------------
ms = np.array([0.1, 0.5, 1.0, 5.0, 10.0])
max_res, max_res_ctrl, v_ctrl_max = 0.0, 0.0, 0.0
for m in ms:
    ks = np.linspace(1e-3, 3.0 * m, 400)
    w = np.sqrt(m * m + ks * ks)
    v = ks / w
    gam = 1.0 / np.sqrt(1.0 - v * v)
    p = ks
    res = np.abs(p - gam * m * v) / np.maximum(p, 1e-300)
    max_res = max(max_res, res.max())
    ctrl = np.abs(p - m * v) / np.maximum(p, 1e-300)
    idx = np.argmax(ctrl)
    if ctrl[idx] > max_res_ctrl:
        max_res_ctrl, v_ctrl_max = ctrl[idx], v[idx]
record("M1", max_res < 1e-12 and max_res_ctrl > 1e-2,
       "gamma*m*v 恒等式最大相对残差 %.2e；对照（gamma=1）最大残差 %.3f（v=%.3f）"
       % (max_res, max_res_ctrl, v_ctrl_max))

# ---------------- M2 低速收敛阶 ----------------
slopes = {}
ok2 = True
for m in [0.1, 1.0, 10.0]:
    k0 = 0.1 * min(1.0, m)
    kk = k0 / 2.0 ** np.arange(0, 5)
    dd = M1(kk, m) - m
    slope = np.polyfit(np.log(kk), np.log(dd), 1)[0]
    slopes[m] = slope
    ok2 = ok2 and abs(slope - 2.0) < 0.05
record("M2", ok2, "收敛斜率 m=0.1/1/10: %.4f / %.4f / %.4f（预言 2）"
       % (slopes[0.1], slopes[1.0], slopes[10.0]))

# ---------------- M3 低速展开系数 ----------------
ok3 = True
detail3 = []
for m in [0.1, 1.0, 10.0]:
    kk = np.array([0.02, 0.01, 0.005]) * min(1.0, 1.0 / m)
    dd = M1(kk, m) - m
    Amat = np.vstack([kk ** 2, kk ** 4]).T
    A, B = np.linalg.lstsq(Amat, dd, rcond=None)[0]
    pred = 1.0 / (2.0 * m) + m / 6.0
    rel = abs(A - pred) / pred
    # 恒真对照：丢掉晶格项后残差量级
    ctrl = abs((1.0 / (2.0 * m) - pred) / pred)
    detail3.append((m, A, pred, rel, ctrl))
    ok3 = ok3 and rel < 1e-3
record("M3", ok3, "A 与预言相对差: " + ", ".join(
    "m=%.1f %.1e" % (m, rel) for m, _, _, rel, _ in detail3))

# ---------------- M4 两修正之比 ----------------
ok4 = True
detail4 = []
for m in [0.1, 1.0, 10.0, 100.0]:
    kk = np.array([0.01, 0.005, 0.0025]) * min(1.0, 1.0 / m)
    wl = omega1(kk, m)
    Ml = kk * wl / np.sin(kk)
    Mc = np.sqrt(m * m + kk * kk)
    ratio = (Ml - Mc) / kk ** 2
    pred = m / 6.0
    rel = abs(ratio[0] - pred) / pred
    detail4.append((m, ratio[0], pred, rel, m * m / 3.0))
    ok4 = ok4 and rel < 1e-2
record("M4", ok4, "晶格项系数与 m/6 相对差: " + ", ".join(
    "m=%.1f %.1e（比 m^2/3=%.3g）" % (m, rel, br) for m, _, _, rel, br in detail4))

# ---------------- M5 三维方向分解 ----------------
dirs = {"[100]": np.array([1.0, 0, 0]),
        "[110]": np.array([1.0, 1.0, 0]) / np.sqrt(2),
        "[111]": np.array([1.0, 1.0, 1.0]) / np.sqrt(3)}
ok5 = True
detail5 = []
for m in [0.1, 1.0, 10.0]:
    for name, nhat in dirs.items():
        kk = np.array([0.02, 0.01, 0.005]) * min(1.0, 1.0 / m)
        Mr = []
        for k in kk:
            kv = k * nhat
            vr = float(nhat @ v3(kv, m))
            Mr.append(k / vr)
        Mr = np.array(Mr)
        Amat = np.vstack([kk ** 2, kk ** 4]).T
        A, _ = np.linalg.lstsq(Amat, Mr - m, rcond=None)[0]
        S4 = float(np.sum(nhat ** 4))
        pred = 1.0 / (2.0 * m) + m * S4 / 6.0
        rel = abs(A - pred) / pred
        detail5.append((m, name, A, pred, rel, S4))
        ok5 = ok5 and rel < 1e-2

# 零阶各向同性必须用非对称方向测。三个高对称方向上 v 与 k 因点群对称严格平行（横向恒为零），
# 在那里测不出 O(k^2) 偏离。非对称方向的横向份额应为 O(k^2)，k 减半缩四倍。
nhat_asym = np.array([1.0, 2.0, 3.0]) / np.sqrt(14.0)
ks_asym = np.array([2e-3, 1e-3, 5e-4])
perp = []
for k in ks_asym:
    vv = v3(k * nhat_asym, 1.0)
    vr = float(nhat_asym @ vv)
    perp.append(float(np.linalg.norm(vv - vr * nhat_asym) / np.linalg.norm(vv)))
perp = np.array(perp)
slope_perp = np.polyfit(np.log(ks_asym), np.log(perp), 1)[0]
ok5 = ok5 and abs(slope_perp - 2.0) < 0.1
record("M5", ok5,
       "方向分解最大相对差 %.1e；非对称方向横向份额 %.2e、斜率 %.3f（预言 2）"
       % (max(r for _, _, _, _, r, _ in detail5), perp[0], slope_perp))

# ---------------- M6 带边发散 ----------------
m6 = 1.0
eps = np.array([1e-2, 1e-3, 1e-4, 1e-5])
M6 = M1(np.pi - eps, m6)
W = np.sqrt(4.0 + m6 * m6)
scaled = eps * M6
rel6 = np.abs(scaled - np.pi * W) / (np.pi * W)
ok6 = rel6[-1] < 1e-3 and np.all(np.diff(rel6) < 0)
record("M6", ok6, "eps*M 收敛到 pi*W=%.6f；相对偏差 %.2e/%.2e/%.2e/%.2e（应单调降）"
       % (np.pi * W, *rel6))

# ---------------- M7 重粒子低速反例 ----------------
m7, k7 = 100.0, 1.0
w7 = omega1(k7, m7)
v7 = v1(k7, m7)
M7 = k7 / v7
dev = M7 / m7 - 1.0
rel_term = k7 ** 2 / (2.0 * m7) / m7
lat_term = (m7 / 6.0) * k7 ** 2 / m7
pred1 = (k7 ** 2 / (2.0 * m7) + m7 * k7 ** 2 / 6.0) / m7
ok7 = (v7 < 0.01) and (dev > 0.1) and (rel_term < 0.01)
record("M7", ok7, "m=100,k=1: v=%.5f（低速）而 M/m-1=%.4f；相对论项 %.4f、晶格项 %.4f、一阶合计 %.4f、二阶残差 %.4f"
       % (v7, dev, rel_term, lat_term, pred1, dev - pred1))

# ---------------- 汇总 ----------------
npass = sum(1 for _, ok, _ in results if ok)
print("\n" + "-" * 76)
print("判据汇总：%d/%d" % (npass, len(results)))
print("-" * 76)

print("\n[M3/M4/M5 明细]")
for m, A, pred, rel, _ in detail3:
    print("  M3 m=%.1f: A=%.8f 预言=%.8f 相对差=%.2e" % (m, A, pred, rel))
for m, ratio, pred, rel, br in detail4:
    print("  M4 m=%.1f: 拟合=%.8f m/6=%.8f 相对差=%.2e 比 m^2/3=%.3f" % (m, ratio, pred, rel, br))
for m, name, A, pred, rel, S4 in detail5:
    print("  M5 m=%.1f %s: A=%.8f 预言=%.8f 相对差=%.2e S4=%.4f"
          % (m, name, A, pred, rel, S4))
