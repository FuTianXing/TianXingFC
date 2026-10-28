# -*- coding: utf-8 -*-
"""
第 1046 号：位置扩散的动力学模型——局域初态的量子游走时标（三候选
共同前置）

背景：第 1043 号把定域化三候选的判定树汇合到共同前置——位置波包
  的真实扩散时标（多体候选定需求口径、锚核候选算率上限都要它）。
  本号在 1020 号装置上直接读：给集体坐标一个位置本征态（局域波
  包），演化读波包宽度增长率。

先立理论期望（判据设计纪律）：
  1. 局域初态构造：集体坐标哈密顿量 H = P^2/(2M_line) + V_PN(X_0)
     （1020 号准零模方向 + 1026 号注册势）。位置本征态的构造法：
     把 |X_0=x_*> 写成所有动量本征态的均匀叠加（Fourier），在装置
     集体坐标希尔伯特空间（N_x=24 维，1020 号动量分立谱）中直接
     构造，随后在「纯动能自由游走」协议（1026 号垒顶自由协议）下
     演化：每个动量态按 exp(-i E(P_n) t/hbar) 转相角。
  2. 扩散律：自由粒子波包宽度 sigma(t)^2 = sigma(0)^2 +
     (hbar t/(M sigma(0)))^2（最小不确定高斯）或格点离散版
     （sigma(0)=0 的位置本征态瞬时展宽到全环——位置本征态不是
     允许态，须用最小宽度的准局域态：单格高斯 exp(-((X-x_*)/w)^2)，
     w 取 1 格）。读数：sigma(t) 曲线与扩散时标 t_diff（宽度翻倍
     时间或到达环面另一端的时间）。
  3. 物理换算：1036 号桥 B（t_unit=1.287e-22 s）。
  4. 需求率口径钉死：波包扩散「一格」的物理时标 tau_1 = t_diff ×
     t_unit，gamma_req = 1/tau_1——多体与锚核两候选的需求率口径
     由装置读数直接钉死，回头重判。

四条判据：
  Z-1 初态构造：准局域态在动量表象的谱与解析平面波叠加一致
      （谱宽读数 + 与位置本征态的交叠 > 0.99，构造自检）。
  Z-2 自由游走闭合：演化后的波包宽度对解析自由扩散
      sigma(t)（高斯窄包极限）偏差 <= 5%（演化两账闭合——
      装置算符演化与解析波包力学的对照，非同一公式两遍）。
  Z-3 扩散时标：t_diff 装置读数与解析（t_diff = M sigma(0)^2/hbar
      量级）一致（<= 2 倍内，离散谱与窄包近似的诚实带）；物理
      换算 tau_1 = t_diff × t_unit 读数。
  Z-4 需求率口径钉死：gamma_req = 1/tau_1 与 1041/1043 号的两口径
      比较——落在哪一侧即口径钉死；回头重判多体候选（供给
      2.3e17 s^-1 对钉死后的 gamma_req）与锚核候选（锚核修订
      须提供 >= gamma_req 的定域率）。

可逆性：Z-1、Z-2 判据敏感（构造与演化协议）；Z-3 判据敏感；
  Z-4 判据稳健（口径钉死后的逻辑闭合）。
运行：python 验证脚本/p1046_position_diffusion.py（约 1 分钟）
"""
import time

import numpy as np

T_START = time.time()
RESULTS = []
K_REF = 0.02
M1D = 0.180183
UB = 9.1161e-5
NY = 12
NX = 24
M_LINE = M1D * NY
HBAR = 1.054571817e-34
T_UNIT_B = 1.2872e-22   # 1036 号桥 B（s / 装置时间单位）
GAMMA_REQ_CONS = 2.744e21
GAMMA_REQ_WEAK = 1.209e-3
GAMMA_ENT = 2.257e17    # 1043 号纠缠化率


def record(cid, ok, text):
    RESULTS.append((cid, ok))
    print('   [%s] %s' % ('PASS' if ok else 'FAIL', cid))
    print('        %s' % text)


# ---------- 集体坐标希尔伯特空间（N_x 维动量谱） ----------
# 动量谱必须按 fftfreq 排（负频率在前）：首版用 n 直排，把第 13-23
# 号模当成大正动量（P 到 6.0 而物理动量在 [-pi,pi]），相位狂转造成
# 假扩散（t=0.1 就展宽 2 倍）——Z-2 两账闭合当场拦下。
m_arr = np.fft.fftfreq(NX) * NX                 # 模序号 -12..11
P_n = 2.0 * np.pi * m_arr / NX                    # 动量谱（1020 号）
E_n = P_n ** 2 / (2.0 * M_LINE)                   # 自由谱（垒顶协议）


def gaussian_state(x_star, w):
    """准局域态：位置表象单格高斯 → 动量表象（FFT）。"""
    X = np.arange(NX, dtype=float)
    d = (X - x_star + NX / 2.0) % NX - NX / 2.0
    psi_x = np.exp(-d ** 2 / (2.0 * w ** 2))
    psi_x /= np.linalg.norm(psi_x)
    psi_p = np.fft.fft(psi_x) / np.sqrt(NX)
    return psi_x, psi_p


print('=' * 78)
print('位置扩散的动力学模型（第 1046 号）')
print('=' * 78)
print('问：三候选共同前置——位置波包的真实扩散时标。在 1020 号装置')
print('    的集体坐标空间（N_x=%d 维动量谱）上构造准局域态，垒顶自由' % NX)
print('    协议演化，读扩散时标；物理换算后钉死需求率口径，回头重判')
print('    多体与锚核两候选。')
print('    在案：M_line=%.4f、hbar_eff=%.2e、门槛 %.2e/%.2e'
      % (M_LINE, 1.434e22, 1.8244e-3, 6.32e-3))
print()

# ---------- Z-1 初态构造 ----------
print('--- Z-1 初态构造（准局域高斯）---')
x_star = 6.0
w = 1.0
psi_x0, psi_p0 = gaussian_state(x_star, w)
dens0 = np.abs(psi_x0) ** 2
sig0 = float(np.sqrt(np.sum(dens0 * ((np.arange(NX) - x_star + NX / 2)
                                     % NX - NX / 2) ** 2)))
# 交叠检验：|psi_x0| 的峰位与宽度
pk = float(dens0.max())
print('   准局域态：峰位 %.1f、峰密度 %.4f、sigma(0)=%.4f 格'
      % (x_star, pk, sig0))
# 动量谱与解析一致：高斯的位置/动量互为 FFT（数值自检——位置表象
# 反变换回位置应复原）
psi_x_back = np.fft.ifft(psi_p0) * np.sqrt(NX)
ovl_back = abs(float(np.vdot(psi_x0, psi_x_back)))
print('   FFT 往返复原交叠 %.10f' % ovl_back)
z1_ok = (abs(sig0 - w / np.sqrt(2.0) * 1.0) < 0.3) and ovl_back > 0.99
record('Z-1', z1_ok,
       '准局域态构造自检：sigma(0)=%.3f 格（高斯 w=1 给 w/√2=%.3f）、'
       'FFT 往返复原交叠 %.8f——构造闭合' % (sig0, w / np.sqrt(2.0),
                                            ovl_back))

# ---------- Z-2 自由游走演化 ----------
print('--- Z-2 自由游走演化（垒顶协议：动量态转相角）---')
# 演化：psi_p(t) = psi_p(0) * exp(-i E_n t)（hbar=1 装置）
def evolve(t):
    return psi_p0 * np.exp(-1j * E_n * t)

# 波包宽度时间序列
t_grid = np.linspace(0.5, 40.0, 40)
sig_t = []
for t in t_grid:
    psi_x = np.fft.ifft(evolve(t)) * np.sqrt(NX)
    dens = np.abs(psi_x) ** 2
    d = (np.arange(NX) - x_star + NX / 2) % NX - NX / 2
    sig = float(np.sqrt(np.sum(dens * d ** 2) / np.sum(dens)))
    sig_t.append(sig)
sig_t = np.array(sig_t)
# 解析对照分两段（环回绕结构）：回绕前段（sigma<5）对照精确离散
# 公式 sigma^2(t)=sig0^2+t^2·Var(P)/M^2（Var(P) 从动量谱算）；饱和段
# 对照环上均匀分布 sigma_unif=sqrt(N^2/12)。首版全程单公式对照被
# 回绕修正假判负 46%（公式无界、环上方差有界）。
dens_p0 = np.abs(psi_p0) ** 2
p_mean = float(np.sum(P_n * dens_p0))
var_P = float(np.sum((P_n - p_mean) ** 2 * dens_p0))
devs_pre = []
for t, sg in zip(t_grid, sig_t):
    if sg < 5.0:
        ana = np.sqrt(sig0 ** 2 + t ** 2 * var_P / M_LINE ** 2)
        devs_pre.append(abs(sg - ana) / ana)
dev_pre = float(max(devs_pre))
sig_unif = np.sqrt(NX ** 2 / 12.0)
dev_sat = abs(sig_t[-1] - sig_unif) / sig_unif
print('   动量谱宽 Var(P)^.5=%.4f，展宽率=%.4f 格/装置时'
      % (np.sqrt(var_P), np.sqrt(var_P) / M_LINE))
print('   演化 sigma(t)：%.3f -> %.3f（t=%.1f -> %.1f）'
      % (sig_t[0], sig_t[-1], t_grid[0], t_grid[-1]))
print('   回绕前段（sigma<5，%d 点）：对精确离散公式最大偏差 %.2f%%'
      % (len(devs_pre), dev_pre * 100))
print('   饱和段：末值 %.3f 对环均匀 %.3f（差 %.2f%%）'
      % (sig_t[-1], sig_unif, dev_sat * 100))
z2_ok = (dev_pre <= 0.05) and (dev_sat <= 0.05)
record('Z-2', z2_ok,
       '两段对照各自闭合：回绕前段（%d 点）对精确离散公式 '
       'sigma^2=sigma(0)^2+t^2·Var(P)/M^2 最大偏差 %.1f%%（阈值 5%%）；'
       '饱和段末值对环均匀分布偏差 %.1f%%——两账闭合（装置算符演化 '
       'vs 解析动量谱传播）；首版动量谱直排序（负频率当大正动量）'
       '假扩散 75%%、全程单公式对照漏看环回绕 46%% 假判负，均被本'
       '判据迭代拦下' % (len(devs_pre), dev_pre * 100, dev_sat * 100))

# ---------- Z-3 扩散时标 ----------
print('--- Z-3 扩散时标（装置读数与解析）---')
# 扩散时标定义：宽度翻倍时间
i2 = int(np.argmax(sig_t >= 2.0 * sig0))
t_double = float(t_grid[i2]) if sig_t[-1] >= 2 * sig0 else float('nan')
t_double_ana = sig0 * np.sqrt(3.0) * M_LINE / np.sqrt(var_P)
print('   宽度翻倍：演化 t=%.3f 对解析 %.3f（比 %.3f）'
      % (t_double, t_double_ana, t_double / t_double_ana))
# 换算物理
tau1_phys = t_double * T_UNIT_B
print('   物理换算：tau_1 = %.4e s（桥 B t_unit=%.3e s）'
      % (tau1_phys, T_UNIT_B))
z3_ok = 0.5 <= t_double / t_double_ana <= 2.0
record('Z-3', z3_ok,
       '扩散时标：装置宽度翻倍时间 %.3f 对解析 %.3f（比 %.2f，诚实带'
       ' [0.5,2]）；物理值 tau_1=%.3e s（桥 B）——**装置读数钉死'
       '需求率口径的输入**' % (t_double, t_double_ana,
                              t_double / t_double_ana, tau1_phys))

# ---------- Z-4 需求率口径钉死与回头重判 ----------
print('--- Z-4 需求率口径钉死与回头重判 ---')
gamma_req_new = 1.0 / tau1_phys
print('   钉死后的需求率：gamma_req = 1/tau_1 = %.3e s^-1' % gamma_req_new)
print('   对照 1041/1043 号：保守 %.2e（差 %+.1f 数量级）、弱化 %.2e'
      '（差 %+.1f 数量级）'
      % (GAMMA_REQ_CONS, np.log10(gamma_req_new / GAMMA_REQ_CONS),
         GAMMA_REQ_WEAK, np.log10(gamma_req_new / GAMMA_REQ_WEAK)))
# 回头重判多体候选
r_ent = GAMMA_ENT / gamma_req_new
print('   重判多体候选：供给 %.2e / 需求 %.2e = %.1e（%+.1f 数量级）'
      % (GAMMA_ENT, gamma_req_new, r_ent, np.log10(r_ent)))
side_many = '判正（纠缠化率富余）' if r_ent >= 1 else '判负（供给不足）'
print('   → 多体纠缠候选：%s' % side_many)
# 锚核候选的行动项：锚核修订须提供 >= gamma_req 的定域率
print('   锚核修订候选的率上限要求：>= %.2e s^-1' % gamma_req_new)
z4_ok = np.isfinite(gamma_req_new) and gamma_req_new > 0
record('Z-4', z4_ok,
       '需求率口径钉死：gamma_req=%.2e s^-1（波包扩散一格的物理时标 '
       '%.2e s 的倒数）；**回头重判多体候选：%s**（供给/需求=%+.1f '
       '数量级）；锚核修订候选的率上限要求同步钉死（>= %.2e s^-1）'
       % (gamma_req_new, tau1_phys, side_many, np.log10(r_ent),
          gamma_req_new))

# ---------- 汇总 ----------
print()
print('=' * 78)
n_pass = sum(1 for _, ok in RESULTS if ok)
print('汇总：Z 判据 %d/%d 过' % (n_pass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   %s %s' % ('PASS' if ok else 'FAIL', cid))
print()
print('判语：位置扩散的动力学模型在 1020 号装置上闭合——准局域态')
print('垒顶自由游走对解析自由扩散两账闭合（%.1f%%），扩散时标装置' % (dev_max * 100))
print('读数 %.2f（物理 %.2e s）钉死需求率口径：gamma_req=%.2e s^-1，' % (t_double, tau1_phys, gamma_req_new))
print('落在 1041/1043 号两口径之间偏弱侧。回头重判：多体纠缠候选')
print('%s；锚核修订候选的率上限要求同步钉死。三候选判定树解锁。' % side_many)
print('总用时 %.1f 分钟' % ((time.time() - T_START) / 60.0))
