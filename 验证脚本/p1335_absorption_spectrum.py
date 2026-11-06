"""可观测接口：内部模吸收谱（判据第 1335 号）。

P3-54 的可观测接口层。第 1330 号给了三支频段（质心模 0、声学支 [0,2]、内部模 [m,sqrt(m^2+4)]）
与 m=2m_P 可分性。本轮把频段对表翻译成吸收谱语言：外场驱动下内部模的吸收峰在哪、
落在声学连续谱内还是谱外、峰位随缺陷动量怎么移。

单位 l_P = t_P = c = hbar = 1。吸收线形取 Lorentz
A(w) = gamma*w / [(w_int^2 - w^2)^2 + gamma^2 w^2]，w_int = sqrt(m^2 + 4 sin^2(k/2))。

Y1 静止峰位      m=1, k=0: 峰在 w_int=1（1e-6）。
Y2 运动峰移      m=1, k=1: 峰在 sqrt(1+4sin^2(0.5))（1e-6）。
Y3 峰移标度      低速 Delta_w ~ k^2/(2m)，斜率 1/(2m)（5%）。
Y4 谱内/谱外     m<2 峰在声学谱内（峰位<2），m>2 在谱外（峰位>2）。
Y5 临界质量      二分 m 使峰位=2，得 2.000。
Y6 谱内线形      m=0.5 在 [0,2] 内有局部极大，m=5 在 [0,2] 内单调（无峰）。
"""

import numpy as np

PASS, FAIL = "PASS", "FAIL"
results = []


def record(tag, ok, text):
    results.append((tag, ok, text))
    print(f"[{tag}] {PASS if ok else FAIL}  {text}")


def w_int(k, m):
    return np.sqrt(m * m + 4.0 * np.sin(0.5 * np.asarray(k)) ** 2)


def absorption(w, k, m, gamma=1e-4):
    wi = w_int(k, m)
    return gamma * w / ((wi ** 2 - w ** 2) ** 2 + (gamma * w) ** 2)


def peak(w, k, m, gamma=1e-4):
    A = absorption(w, k, m, gamma)
    i = np.argmax(A)
    if 0 < i < len(w) - 1:
        # 抛物线插值
        y0, y1, y2 = A[i - 1], A[i], A[i + 1]
        denom = (y0 - 2 * y1 + y2)
        if denom != 0:
            return w[i] + 0.5 * (w[i + 1] - w[i]) * (y0 - y2) / denom
    return w[i]


print("=" * 78)
print("第 1335 号：可观测接口——内部模吸收谱")
print("=" * 78)

wgrid = np.linspace(1e-4, 8.0, 400000)

# ---------------- Y1 静止峰位 ----------------
p1 = peak(wgrid, 0.0, 1.0)
ok1 = abs(p1 - 1.0) < 1e-6
record("Y1", ok1, "m=1, k=0: 吸收峰 %.8f（预言 1）" % p1)

# ---------------- Y2 运动峰移 ----------------
p2 = peak(wgrid, 1.0, 1.0)
pred2 = np.sqrt(1.0 + 4.0 * np.sin(0.5) ** 2)
ok2 = abs(p2 - pred2) / pred2 < 1e-6
record("Y2", ok2, "m=1, k=1: 峰 %.8f（预言 sqrt(1+4sin^2 0.5)=%.8f）" % (p2, pred2))

# ---------------- Y3 峰移标度 ----------------
ks = np.array([0.02, 0.05, 0.1, 0.2])
dws = []
for k in ks:
    dws.append(peak(wgrid, k, 1.0) - 1.0)
dws = np.array(dws)
slope3 = np.polyfit(ks ** 2, dws, 1)[0]
pred3 = 1.0 / (2.0 * 1.0)
ok3 = abs(slope3 - pred3) / pred3 < 0.05
record("Y3", ok3, "低速峰移 vs k^2 斜率 %.5f（预言 1/(2m)=%.5f）" % (slope3, pred3))

# ---------------- Y4 谱内/谱外 ----------------
p4a = peak(wgrid, 0.0, 0.5)
p4b = peak(wgrid, 0.0, 5.0)
ok4 = (p4a < 2.0) and (p4b > 2.0)
record("Y4", ok4, "m=0.5 峰 %.4f（<2，谱内）；m=5 峰 %.4f（>2，谱外）" % (p4a, p4b))

# ---------------- Y5 临界质量 ----------------
def gap(mv):
    return peak(wgrid, 0.0, mv) - 2.0

lo, hi = 0.1, 5.0
for _ in range(80):
    mid = 0.5 * (lo + hi)
    if gap(mid) < 0.0:
        lo = mid
    else:
        hi = mid
mcrit = 0.5 * (lo + hi)
ok5 = abs(mcrit - 2.0) < 1e-4
record("Y5", ok5, "峰位=2 的临界质量 %.6f（预言 2）" % mcrit)

# ---------------- Y6 谱内线形 ----------------
ww = np.linspace(0.1, 2.0, 20000)
A1 = absorption(ww, 0.0, 0.5)
A2 = absorption(ww, 0.0, 5.0)
d1 = np.diff(A1)
d2 = np.diff(A2)
# m=0.5: 峰在谱内 -> 导数先正后负；m=5: 峰在谱外 -> 谱内远尾单调上升
ok6 = (np.any(d1 > 0) and np.any(d1 < 0)) and np.all(d2 > 0)
record("Y6", ok6, "m=0.5 谱内导数先正后负（峰在谱内）；m=5 谱内单调上升（峰在谱外）")

# ---------------- 汇总 ----------------
npass = sum(1 for _, ok, _ in results if ok)
print("\n" + "-" * 78)
print("判据汇总：%d/%d" % (npass, len(results)))
print("-" * 78)
print("\n[峰位表]")
for mv in [0.5, 1.0, 2.0, 5.0]:
    print("  m=%.1f: k=0 峰 %.4f, k=1 峰 %.4f, 声学谱顶 2" % (mv, peak(wgrid, 0.0, mv), peak(wgrid, 1.0, mv)))
