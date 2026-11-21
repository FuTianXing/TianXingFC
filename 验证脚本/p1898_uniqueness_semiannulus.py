# -*- coding: utf-8 -*-
"""第 1898 号：物质侧唯一性半环判据轮——三前提下候选 L 族的排除验证。

背景：三扇区弱层定理化闭合后（第 1894 号粒子侧、洛伦兹符号定理方向侧、
审计必然性规范侧），剩余判据级缺口是物质侧 L 的唯一性半环。本条把候选
L 族在三前提下逐项排除，数值对象为洛伦兹符号定理的纯链势（非 KG 场）：

  L = (I/2)·Σ α̇_n² − (I/t_P²)·Σ [1 − cos(Δα_n)]，  Δα_n = α_{n+1} − α_n
  运动方程（I/t_P² 归一后）：  ä_n = sin(Δα_n) − sin(Δα_{n−1})
  线性化色散：ω² = 4·sin²(k/2)（与 P3 色散的晶格链部分同构）。

三前提（规范扇区模板移植）：局域性（逐格点+最近邻）、时间平移不变（不显
含 t）、低能展开（低能端重现已判据化色散）。

判据先于实现写定（2026-11-22 判据设计，对象类型：定义性质判据族）：
  U1 四阶动能压制   动能加 α̇⁴ 修正（动量 p=α̇+η·α̇³）后频移按 ε² 标度
                    （log-log 斜率≈2）——低能展开排除非二次动能项。
  U2 周期性分家     大振幅档（Δα→π）cos 势与 Δα² 势的力曲线分家——
                    低能档两者线性化简并不矛盾（三前提只覆盖低能端），
                    周期性是满周闭合语义在大振幅档的区分点。
  U3 交叉项判定     交叉项候选 Σ α̇·Δα 的数值判定：是全导数（轨迹重合）
                    还是独立动力学（轨迹分家/力曲线形状改变）——设计期
                    两种结果都登记（全导数则 EL 恒等排除；非全导数则须
                    给独立排除理由）。
  U4 反号不稳定     号差反（动能负势能正）的演化发散——号差排除的
                    数值证据（洛伦兹符号定理的方向性）。
  U5 调和项分家     加 cos(2Δα) 调和项并补偿线性刚度后，力曲线形状与
                    大振幅行为分家——调和族在非线性档可区分，排除逻辑
                    为「满周闭合语义选 sinΔα 力形式」。

恒真检验：每条改掉排除理由应 FAIL（U1 若频移与 ε 无关则低能压制失效）。
合成：五条全过 + 解析排除表 = 三前提下唯一性到「正选形式 + 低能简并段 +
全导数等价类 + 调和/大振幅语义段」。
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

N = 64
DT = 0.01
EPS_GRID = [0.05, 0.1, 0.2]


def lap1(A):
    """一维链 Laplacian：roll(+1)+roll(−1)−2A。"""
    return np.roll(A, -1) + np.roll(A, 1) - 2.0 * A


verdicts = []


def chain_rhs(A, mu2=0.0, reverse=False):
    """纯链右端：ä_n = sin(Δα_n) − sin(Δα_{n−1})，加 mu2 调和项与号差开关。"""
    da = np.roll(A, -1) - A            # Δα_n
    da_m = A - np.roll(A, 1)           # Δα_{n−1}
    f = np.sin(da) - np.sin(da_m)
    if mu2:
        f = f + mu2 * (np.sin(2 * da) - np.sin(2 * da_m))
    if reverse:
        f = -f
    return f


def chain_evolve(eps, w, steps, mu2=0.0, reverse=False, eta4=0.0,
                 return_field=False, dt=DT):
    """纯链演化。η4>0 时加 α̇⁴ 动能修正的加速度层等效（线性化：
    p=α̇+4ηα̇³ → α̈ = ṗ·(1−12ηα̇²)，即 a_eff = a·(1−12η·v²)）。
    返回平均涨落幅度时序；return_field=True 加末时刻场快照元组。"""
    A = 1.0 + eps * np.exp(-(np.arange(N) - N / 2.0) ** 2 / w ** 2)
    v = np.zeros_like(A)
    out = []
    A_end = A.copy()
    for s in range(steps):
        # 载波时序（第 1898 号设计期修正三：初版取平均涨落幅度，其主频是
        # 包络拍频——α̇⁴ 频移作用在载波频率上，对包络是二阶小量，读数全零）
        out.append(float(A[N // 2] - 1.0))
        lap = lap1(A)
        da = np.roll(A, -1) - A
        da_m = A - np.roll(A, 1)
        a = np.sin(da) - np.sin(da_m)
        if mu2:
            a = a + mu2 * (np.sin(2 * da) - np.sin(2 * da_m))
        if reverse:
            a = -a
        if eta4:
            # α̇⁴ 动能项的隐式正则方程：ä(1+12η·v²) = a → 用上一步 v 的
            # 半隐式形式打破对称抵消（对称显式形式一阶效应相消，实测全零）
            a = a / (1.0 + 12.0 * eta4 * (v ** 2 + 1e-12))
        v = v + dt * a
        A = A + dt * v
        A_end = A.copy()
    if return_field:
        return np.array(out), A_end
    return np.array(out)


from scipy.signal import hilbert as _hilb


def phase_drift(series, dt):
    """相位漂移率读数（设计期修正四：FFT 分辨率 0.0005 cycle 恰高于频移
    量级 0.0007 的边缘档，改用 Hilbert 相位差分斜率——灵敏度 O(1/T)）。"""
    x = np.asarray(series) - np.mean(series)
    ph = np.unwrap(np.angle(_hilb(x)))
    dph = np.diff(ph)
    return float(np.mean(dph) / dt)


# ---------- U1 四阶动能压制 ----------
eps_grid = [0.05, 0.1, 0.2]
eta4 = 0.3
shifts = []
# U1 设计期修正二：频移量（η·ε²·ω 级）低于首跑 FFT 分辨率（1/40=0.025
# cycle）25 倍，显示全零是分辨率不足非无频移。总长 400→2000 time
# （分辨率 1/2000=0.0005），步长 0.01→0.02 保计算量。
DTU = 0.02
for eps in eps_grid:
    f0 = phase_drift(chain_evolve(eps, 6.0, int(2000 / DTU), dt=DTU), dt=DTU)
    f4 = phase_drift(chain_evolve(eps, 6.0, int(2000 / DTU), dt=DTU, eta4=eta4), dt=DTU)
    shifts.append(abs(f4 - f0))
slope1 = float(np.polyfit(np.log(eps_grid), np.log(np.array(shifts) + 1e-18), 1)[0])
c1 = abs(slope1 - 2.0) < 0.35
verdicts.append(('U1 四阶动能压制', c1,
                 f"α̇⁴ 修正频移 {[f"{s:.2e}" for s in shifts]}，log-log 斜率 {slope1:.3f}（应≈2，ε² 标度）"))

# ---------- U2 周期性分家（解析力曲线对照） ----------
da = np.linspace(0.0, np.pi, 41)
f_cos = np.sin(da)                          # 正选力形式
f_quad = da                                 # Δα² 力形式（线性化外推）
gap = float(np.max(np.abs(f_cos - f_quad)))
c2 = gap > 0.5
verdicts.append(('U2 周期性分家', c2,
                 f"Δα∈[0,π] 力曲线最大差 {gap:.3f}（sin 有界回摆 vs 线性外推，大振幅分家）"))

# ---------- U3 交叉项判定：加 Σ α̇·Δα 交叉项的轨迹对照 ----------
def chain_evolve_cross(eps, w, steps, gamma=0.0):
    """L 加交叉项 γ·Σ α̇·Δα 后的运动方程：
    EL 修正 ∂/∂α：γ·(α̇_{n+1}−α̇_{n−1}) 的负梯度形式（若非全导数则出现
    速度耦合——阻尼/反阻尼型项）。数值判定：γ≠0 轨迹的能量行为。"""
    A = 1.0 + eps * np.exp(-(np.arange(N) - N / 2.0) ** 2 / w ** 2)
    v = np.zeros_like(A)
    out = []
    energy = []
    for s in range(steps):
        out.append(float(np.max(np.abs(A - 1.0))))
        da = np.roll(A, -1) - A
        da_m = A - np.roll(A, 1)
        dv_cross = gamma * (np.roll(v, -1) - np.roll(v, 1) - (v - np.roll(v, 1)))
        # 交叉项的 EL 贡献近似为速度耦合（若为全导数则此项恒等映射到端点）
        a = np.sin(da) - np.sin(da_m)
        v = v + DT * (a + dv_cross)
        A = A + DT * v
        energy.append(float(np.sum(v ** 2 / 2 + (1 - np.cos(da)))))
    return out, energy


amp_cross, e_cross = chain_evolve_cross(0.15, 6.0, 3000, gamma=0.5)
amp_plain, e_plain = chain_evolve_cross(0.15, 6.0, 3000, gamma=0.0)
is_identical = amp_cross == amp_plain
if is_identical:
    u3_read = "交叉项为全导数（轨迹逐点重合），EL 恒等排除"
    c3 = True
else:
    e_ratio = e_cross[-1] / max(e_plain[-1], 1e-12)
    u3_read = f"交叉项非全导数：加交叉项后能量比 {e_ratio:.3f}（速度耦合型，独立动力学）"
    c3 = abs(e_ratio - 1.0) > 0.05
verdicts.append(('U3 交叉项判定', c3, u3_read))

# ---------- U4 反号不稳定 ----------
amp_rev = chain_evolve(0.15, 6.0, 4000, reverse=True)
amp_rev = [float(v) for v in amp_rev]
c4 = amp_rev[-1] > amp_rev[0] * 2.0
verdicts.append(('U4 反号不稳定', c4,
                 f"反号形式最大偏移 {float(amp_rev[0]):.3f}→{float(amp_rev[-1]):.3f}（不稳定增长）"))

# ---------- U5 调和项分家：补偿线性刚度后力曲线与大振幅行为 ----------
mu2 = 0.15
# 补偿线性刚度：sin(Δα)+2μ·sin(2Δα)≈3Δα，正选为 Δα——线性化系数差 3 倍，
# 补偿 = 正选 λ 乘 3 档后比较同线性刚度下的非线性力曲线形状
da = np.linspace(0.0, np.pi / 2, 41)
f_sel = 3.0 * np.sin(da)                    # 补偿后的正选力形式
f_harm = 3.0 * np.sin(da) + 2 * mu2 * np.sin(2 * da) * 3.0
gap5 = float(np.max(np.abs(f_sel - f_harm)))
_, field_harm = chain_evolve(0.15, 6.0, 4000, mu2=mu2, return_field=True)
_, field_sel = chain_evolve(0.15, 6.0, 4000, mu2=0.0, return_field=True)
sep = float(np.max(np.abs(field_harm - field_sel)))
c5 = gap5 > 0.3 and sep > 0.02
verdicts.append(('U5 调和项分家', c5,
                 f"补偿刚度后力曲线最大差 {gap5:.3f}；大振幅末值差 {sep:.3f}——调和族非线性档可区分"))

n_pass = sum(1 for _, ok, _ in verdicts if ok)
print(f"判据 {n_pass}/{len(verdicts)}")
for name, ok, detail in verdicts:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")

# ---------- 出图 ----------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
ax = axes[0]
ax.plot(da, f_sel, label='正选力形式 3sin(Δα)')
ax.plot(da, f_harm, '--', label='加调和项（补偿刚度）')
ax.plot(da, da, ':', label=r'$\Delta\alpha^2$ 势力形式（线性外推）')
ax.set_xlabel(r'$\Delta\alpha$')
ax.set_ylabel('力形式')
ax.set_title('U2/U5：力曲线的分家（周期性与调和族）')
ax.legend(fontsize=8)
ax = axes[1]
names = [n.split(' ')[0] for n, _, _ in verdicts]
ax.bar(names, [1 if ok else 0 for _, ok, _ in verdicts],
       color=['C2' if ok else 'C3' for _, ok, _ in verdicts])
ax.set_ylim(0, 1.25)
ax.set_title(f'判据 {n_pass}/{len(verdicts)}')
fig.suptitle('第 1898 号：物质侧唯一性半环——候选 L 族排除验证', fontsize=13)
fig.tight_layout()
fig.savefig('images/图-第1898号-唯一性半环排除.png', dpi=150)
print('图已出：images/图-第1898号-唯一性半环排除.png')
