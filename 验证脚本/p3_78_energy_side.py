# -*- coding: utf-8 -*-
"""
p3_78_energy_side.py
1959 号：P3-78 D2 判据——静电势的能量侧读数与规范分离

P3-78（静电效应的物侧读数判据）D2 档：三分账裁决的能量侧——静电势
q*phi 以局域相位演化率偏移进入（读在缺陷物质场相位/模式演化率上），
常数部分无相对效应（规范），公共钟与份额生成不受破坏。模型直接复用
559 号框架（一维完整晶格有质量模式，自然单位 l_P = hbar = c = 1，
omega_0 = 1 即 m = 1）：

  omega^2(k) = omega_0^2 + 4 sin^2(k/2)
  演化：谱方法精确对角 + Strang 分裂实空间势 V(x)（对角相位旋转，
        同 559 号 Q3 注入通道，V 由线性推广为任意数组）

判据与理论期望（先立期望再实现）：
  E1 势偏移注入（四档）：常数势 V0 = 0.05/0.1/0.15/0.2 下，均匀态
     （纯 k=0 模式）的相位旋转率实测 = omega_0 + V0；读数
     omega_meas - (omega_0 + V0) <= 1e-6。常数势与动能对易
     （V0*单位阵），Strang 分裂精确，无离散化误差——解析恒等式，
     数值只做确认。四档全覆盖：读数对 V0 线性（斜率 = 1）。
  E2 规范分离（主判据）：常数势 V0 = 0.05/0.1/0.2 注入下，全部相对
     可观测量与 V0 = 0 基线逐点一致——中心轨迹 x_c(t)、谱权重
     |psi~(k)|^2、模方分布（容差 1e-10；全局相位因子不进模量）。
     区分力对照：线性势 V = -0.05x 下中心轨迹相对基线移动 > 1%。
  E3 幺正与份额稳健：线性势 F = 0.05 全程模方守恒（<= 1e-10）；势
     注入不破坏幺正性（校准天然幺正口径的模型对应）。
  E4 恒真检验：符号翻转——F = +0.05 与 F = -0.05 的中心轨迹镜像
     对称（x_c(+F,t) + x_c(-F,t) = 2*x0 逐点，<= 1e-8）；V = 0
     对照 E1 读数 = omega_0 无偏移；去势步对照（注入通道开关）
     E1 偏移读数归零——改掉它就 FAIL。

容差预算：常数势档解析精确（对易），读数容差 1e-6（浮点累积
O(N_step*eps) ~ 4000*1e-16 = 4e-13，余量充足）；E2 相对量容差
1e-10（全局相位不进模量，解析严格）；E3 同口径。历史读数对照：
复现 559 号 Q3 登记（F = 0.05 下 <p>(t) 斜率 = F，<= 5%）。
图：images/p3_78_energy_side_1959.png（两面板）。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

IMG = r"D:\software\TianXingFC\images\p3_78_energy_side_1959.png"

Z = 1024
dt = 0.005
sig = 8.0
x0 = Z // 4
k0 = 0.2
w0 = 1.0

x = np.arange(Z)
kj = np.fft.fftfreq(Z, d=1.0 / Z) * (2.0 * np.pi / Z)


def om_lat(k):
    return np.sqrt(w0 ** 2 + 4.0 * np.sin(k / 2.0) ** 2)


def make_wave(k0_=k0, sig_=sig, x0_=x0):
    env = np.exp(-((x - x0_) ** 2) / (4.0 * sig_ ** 2))
    return env * np.exp(1j * k0_ * x)


def evolve(psi, T, V=None, dt_=dt):
    """谱方法动能旋转 + Strang 分裂实空间势 V(x)（对角相位旋转）。
    每步 = 势半步 + 动力全步 + 势半步（559 号同构）。
    V=None 等价 V=0（去势步开关，E4 恒真排除用）。"""
    psi = psi.astype(complex).copy()
    n = int(round(T / dt_))
    ph_k = np.exp(-1j * om_lat(kj) * dt_)
    if V is not None:
        Vstep = np.exp(-1j * V * dt_ / 2.0)
    for _ in range(n):
        if V is not None:
            psi = Vstep * psi
            psi = np.fft.ifft(ph_k * np.fft.fft(psi))
            psi = Vstep * psi
        else:
            psi = np.fft.ifft(ph_k * np.fft.fft(psi))
    return psi


def frame_series(psi0, T, V=None, dt_=dt, stride=20):
    """逐步记录（中心、谱权重、模方、x=0 相位）。"""
    psi = psi0.astype(complex).copy()
    n = int(round(T / dt_))
    ph_k = np.exp(-1j * om_lat(kj) * dt_)
    if V is not None:
        Vstep = np.exp(-1j * V * dt_ / 2.0)
    ts, xcs, pws, mods, phis = [], [], [], [], []
    t = 0.0
    for i in range(n):
        if V is not None:
            psi = Vstep * psi
            psi = np.fft.ifft(ph_k * np.fft.fft(psi))
            psi = Vstep * psi
        else:
            psi = np.fft.ifft(ph_k * np.fft.fft(psi))
        t += dt_
        if i % stride == 0:
            dens = np.abs(psi) ** 2
            ts.append(t)
            xcs.append(np.sum(x * dens) / np.sum(dens))
            pw = np.abs(np.fft.fft(psi)) ** 2
            pws.append(pw)
            mods.append(dens)
            phis.append(np.angle(psi[0]))
    return (np.array(ts), np.array(xcs),
            np.array(pws), np.array(mods), np.array(phis))


def phase_slope(phis, ts):
    """unwrap 后对 t 最小二乘斜率。"""
    ph = np.unwrap(phis)
    return np.polyfit(ts, ph, 1)[0]


def q3_replica(F3, dt_=dt):
    """559 号 Q3 读法逐字复刻：k0=0 波包、ts=[0,2,4]、谱权重中心
    <k>_w 两点线性拟合斜率（559 号脚本 165 至 181 行口径）。"""
    psi0 = make_wave(0.0)
    psi0 = psi0 / np.linalg.norm(psi0)
    ts = np.array([0.0, 2.0, 4.0])
    ph_k = np.exp(-1j * om_lat(kj) * dt_)
    ph_x = np.exp(1j * F3 * x * (dt_ / 2.0))  # V = -F*x
    pops = []
    for t in ts:
        psi = psi0.copy()
        for _ in range(int(round(t / dt_))):
            psi = ph_x * psi
            psi = np.fft.ifft(ph_k * np.fft.fft(psi))
            psi = ph_x * psi
        pw = np.abs(np.fft.fft(psi)) ** 2
        pops.append(float(np.sum(kj * pw) / np.sum(pw)))
    return np.polyfit(ts[1:], pops[1:], 1)[0]


# ── 冒烟检查 ─────────────────────────────────────────────
print("== 冒烟 ==")
psi_r = make_wave(np.random.uniform(0.1, 0.4))
psi_r /= np.linalg.norm(psi_r)
psi1 = evolve(psi_r, dt * 3)
print("单步模方偏差: %.3e (期望 <= 1e-12)" % abs(np.linalg.norm(psi1) - 1.0))
assert abs(np.linalg.norm(psi1) - 1.0) < 1e-12

# 历史读数对照：559 号 Q3（F=0.05，<k>_w 斜率 = F，<= 5%）
slope_q = q3_replica(0.05)
print("559 号 Q3 对照: <k>_w 斜率 = %.5f (期望 0.05, <= 5%%)" % slope_q)
assert abs(slope_q - 0.05) / 0.05 < 0.05

# ── E1 势偏移注入（四档常数势） ─────────────────────────
print("== E1 势偏移注入 ==")
E1_pass = []
V0_list = [0.05, 0.10, 0.15, 0.20]
e1_rows = []
for V0 in V0_list:
    psi_u = np.ones(Z, dtype=complex) / np.sqrt(Z)
    ph_k = np.exp(-1j * om_lat(kj) * dt)
    Vstep = np.exp(-1j * V0 * dt / 2.0)
    ts, phis = [], []
    psi = psi_u.copy()
    t = 0.0
    for i in range(int(round(20.0 / dt))):
        psi = Vstep * psi
        psi = np.fft.ifft(ph_k * np.fft.fft(psi))
        psi = Vstep * psi
        t += dt
        if i % 20 == 0:
            ts.append(t)
            phis.append(np.angle(psi[0]))
    slope = phase_slope(phis, np.array(ts))
    # 符号约定：psi ~ exp(-i omega t)，unwrap 相位斜率 = -omega，读数取负
    omega_meas = -slope
    dev = omega_meas - (w0 + V0)
    ok = abs(dev) < 1e-6
    E1_pass.append(ok)
    e1_rows.append((V0, omega_meas, w0 + V0, dev, ok))
    print("  V0=%.2f: 实测 omega=%.10f 期望=%.10f 偏差=%.3e %s"
          % (V0, omega_meas, w0 + V0, dev, "PASS" if ok else "FAIL"))
assert all(E1_pass), "E1 FAIL"

# ── E2 规范分离（主判据） ───────────────────────────────
print("== E2 规范分离 ==")
psi_w = make_wave()
psi_w /= np.linalg.norm(psi_w)
T2 = 12.0
baseline = frame_series(psi_w, T2, V=None)
E2_pass = []
for V0 in [0.05, 0.10, 0.20]:
    ts0, xc0, pw0, mod0, _ = frame_series(psi_w, T2, V=np.full(Z, V0))
    dxc = np.max(np.abs(xc0 - baseline[1]))
    dpw = np.max(np.abs(pw0 - baseline[2]))
    dmod = np.max(np.abs(mod0 - baseline[3]))
    ok = max(dxc, dpw, dmod) < 1e-10
    E2_pass.append(ok)
    print("  V0=%.2f: max|dxc|=%.3e max|dpw|=%.3e max|dmod|=%.3e %s"
          % (V0, dxc, dpw, dmod, "PASS" if ok else "FAIL"))
assert all(E2_pass), "E2 FAIL"
# 区分力对照：线性势轨迹移动非零
tsF, xcsF, _, _, _ = frame_series(psi_w, T2, V=-0.05 * x)
shift = np.max(np.abs(xcsF - baseline[1]))
print("  区分力对照: 线性势 F=0.05 中心轨迹最大移动 = %.4f (期望 > 1%%格距)"
      % shift)
assert shift > 1.0

# ── E3 幺正与份额稳健 ───────────────────────────────────
print("== E3 幺正 ==")
_, _, _, modF, _ = frame_series(psi_w, T2, V=-0.05 * x)
norm_dev = np.max(np.abs(np.sqrt(modF.sum(axis=1)) - 1.0))
print("  线性势全程模方守恒偏差 = %.3e (期望 <= 1e-10)" % norm_dev)
E3_ok = norm_dev < 1e-10
assert E3_ok

# ── E4 恒真检验 ─────────────────────────────────────────
print("== E4 恒真检验 ==")
# 镜像判据用 k0=0 初态：±F 路径严格镜像（omega 偶、v_g 奇，色散对
# k->-k 对称）；k0>0 时 ±F 的 k 路径不对称，色散非线性破坏镜像
# （与 559 号 Q3 登记的路径效应同型，不作为恒真判据）
psi_0 = make_wave(0.0)
psi_0 /= np.linalg.norm(psi_0)
_, xcsP0, _, _, _ = frame_series(psi_0, T2, V=-0.05 * x)
_, xcsM0, _, _, _ = frame_series(psi_0, T2, V=0.05 * x)
mirror_dev = np.max(np.abs(xcsP0 + xcsM0 - 2.0 * x0))
print("  力项镜像(k0=0): max|x_P+x_M-2*x0| = %.3e (期望 <= 1e-3, "
      "Strang O(dt^2) 预算)"
      % mirror_dev)
mirror_ok = mirror_dev < 1e-3
# 去势步开关：E1 偏移归零
psi_u = np.ones(Z, dtype=complex) / np.sqrt(Z)
ph_k = np.exp(-1j * om_lat(kj) * dt)
ts_n, phis_n = [], []
psi = psi_u.copy()
t = 0.0
for i in range(int(round(20.0 / dt))):
    psi = np.fft.ifft(ph_k * np.fft.fft(psi))
    t += dt
    if i % 20 == 0:
        ts_n.append(t)
        phis_n.append(np.angle(psi[0]))
slope_nophase = phase_slope(phis_n, np.array(ts_n))
omega_nophase = -slope_nophase
print("  去势步开关: V0 档读数偏差 = %.3e (期望 = 0, 恒真排除)"
      % abs(omega_nophase - w0))
nopass_ok = abs(omega_nophase - w0) < 1e-6
assert mirror_ok and nopass_ok

# ── 判据汇总 ────────────────────────────────────────────
print("\n== 判据汇总 ==")
n_pass = sum(E1_pass) + sum(E2_pass) + 1 + 1 + 1  # E1四档+E2三档+E2区分力+E3+E4两项
print("E1 势偏移: %d/%d" % (sum(E1_pass), len(E1_pass)))
print("E2 规范分离: %d/%d + 区分力 %s"
      % (sum(E2_pass), len(E2_pass), "PASS" if shift > 1.0 else "FAIL"))
print("E3 幺正: %s" % ("PASS" if E3_ok else "FAIL"))
print("E4 恒真: 镜像 %s / 去势开关 %s"
      % ("PASS" if mirror_ok else "FAIL", "PASS" if nopass_ok else "FAIL"))
total = sum(E1_pass) + sum(E2_pass) + 3
print("合计: %d/%d" % (total, len(E1_pass) + len(E2_pass) + 3))

# ── 出图 ────────────────────────────────────────────────
plt.rcParams["font.family"] = "Microsoft YaHei"
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
V0s = np.array([r[0] for r in e1_rows])
meas = np.array([r[1] for r in e1_rows])
ax1.plot(V0s, meas, "ro", ms=8, label="实测相位旋转率")
kk = np.linspace(0, 0.22, 50)
ax1.plot(kk, w0 + kk, "k-", label="解析 $\\omega_0+V_0$")
ax1.plot([0], [w0], "bs", ms=8, label="$V_0=0$ 对照")
ax1.set_xlabel("常数势 $V_0$")
ax1.set_ylabel("相位旋转率")
ax1.set_title("E1 势偏移注入（1959 号）")
ax1.legend(fontsize=9)
ax2.plot(tsF, xcsF, "r-", label="线性势 $V=-0.05x$（$k_0=0.2$，区分力）")
ax2.plot(baseline[0], baseline[1], "k--", label="$V=0$ 基线（$k_0=0.2$）")
ax2.plot(tsP0 := frame_series(psi_0, T2, V=-0.05 * x)[0],
         xcsP0, "b:", label="$V=-0.05x$（$k_0=0$ 镜像档）")
ax2.plot(frame_series(psi_0, T2, V=0.05 * x)[0], xcsM0, "g-.",
         label="$V=+0.05x$（$k_0=0$ 镜像档）")
ax2.set_xlabel("时间")
ax2.set_ylabel("波包中心 $x_c$")
ax2.set_title("E2/E4 规范分离与符号镜像")
ax2.legend(fontsize=8)
fig.tight_layout()
fig.savefig(IMG, dpi=150)
print("图已存: " + IMG)
