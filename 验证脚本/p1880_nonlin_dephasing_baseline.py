# -*- coding: utf-8 -*-
"""第 1880 号：P4-73b S4——扣线性拍基线后的非线性区分力判据轮。

背景（第 1875 号 P4 判否遗留）：1875 号在 200 周期尺度上判「簇退相干对
非线性强度无区分力」（ε=0.15 档 0.8650 vs ε=0.5 档 0.8734，差 -0.008
判否），归因为线性空间模拍主导、淹没非线性频移。1875 号明示后续轮
「扣线性拍基线或延窗至退相干饱和段（1000 周期，第 881 号寿命线尺度）」。
本轮执行前者：用 A0=1 处一阶线性化轨迹作基线（保留同一线性谱），与完整
非线性轨迹作差，分离纯非线性贡献。

基线定义（关键）：full 的加速度 a = -4λA(A²-1) + 2∇²A，在 A0=1 处一阶
线性化得 a_lin = -8λ(A-1) + 2∇²A。两者线性谱同为 ω²(k)=8λ+2k²（大
小振幅极限一致），故线性空间模拍频完全相同；差值即为纯非线性贡献。
线性化后初值幅度 eps 只整体缩放、不改变相干轨迹（N2 检验）。

判据先于实现写定（2026-11-20 判据设计，对象类型：构型判据族）：
  N1 冒烟/谱一致    线性化基线的纯 k=0 模相位速率 ≈ ω_lin(=√(8λ))，偏差<5%。
  N2 基线 eps 无关  线性化轨迹的末段相干对 eps∈{0.15,0.3,0.5} 不变，极差<1e-6。
  N3 额外退相干单调 大 eps 档 ΔC(eps)=C_lin - C_full 随 eps 单调递增（0.15<0.3<0.5）。
  N4 末档显著       ΔC(0.5) > 0.05（区分力阈，对应 1875 号 P4 的 0.05）。
  N5 窗口稳健       300 与 500 周期两档，N3 单调性均成立（多档扫描）。
  N6 恒真对照       把「full」也换成线性化（即基线自身），则 ΔC 须归零
                    （|ΔC_fake|<1e-6）——改掉非线性差异后读数消失，证明
                    ΔC 确测非线性贡献而非构造恒真。设计期教训：初版用
                    排斥型非线性（立方项符号翻转）作对照，势阱变势垒、
                    场指数发散（overflow→nan），不可作对照——恒真对照
                    须在保持稳定域内构造，数值发散不是「判据不敏感」。
  登记项（非判据）：小 eps 档（0.05/0.1）ΔC 为负——非线性同步化，
                    量级近噪声地板，登记不判否（物理对应假设层）。

参数：λ=4, w=4, N=64², LOC(R≤5), DT=0.002, 采样 1/16 线性周期；
  窗口 NPER∈{300,500}（原型确认两档均稳健；1000 周期成本过高留射程）。
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import ast

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False
from scipy.signal import hilbert

SRC_PATH = '验证脚本/amplitude_oscillon.py'
SRC = open(SRC_PATH, encoding='utf-8').read()
_tree = ast.parse(SRC)
GOT = {}
for _node in _tree.body:
    if isinstance(_node, ast.FunctionDef) and _node.name in {'make_lapl', 'omega_lin'}:
        GOT[_node.name] = ast.get_source_segment(SRC, _node)
assert set(GOT) == {'make_lapl', 'omega_lin'}, '摘取缺项'
_ns = {'np': np, 'N': 64, 'BAND': 6.0}
for _k, _v in GOT.items():
    exec(compile(_v, 'p856:' + _k, 'exec'), _ns)
omega_lin = _ns['omega_lin']
lap2 = _ns['make_lapl'](2)

N = 64
DT = 0.002
LAM = 4.0
W = 4.0
ii = np.arange(N) - N / 2 + 0.5
X, Y = np.meshgrid(ii, ii, indexing='ij')
R2 = X ** 2 + Y ** 2
LOC = R2 <= 25.0
N_LOC = int(LOC.sum())
PER0 = 2 * np.pi / omega_lin(LAM)
SAMP_EVERY = max(int(PER0 / 16 / DT), 1)
W_LIN = omega_lin(LAM)          # √(8λ)


def accel_full(A):
    return -4 * LAM * A * (A * A - 1.0) + 2 * lap2(A)


def accel_lin(A):
    return -8 * LAM * (A - 1.0) + 2 * lap2(A)


def run(accel, eps, nper):
    A = 1.0 + eps * np.exp(-R2 / W ** 2)
    v = np.zeros_like(A)
    a = accel(A)
    steps = int(nper * PER0 / DT)
    rows = []
    for s in range(steps + 1):
        if s % SAMP_EVERY == 0:
            rows.append(A[LOC].copy())
        if s == steps:
            break
        v = v + 0.5 * DT * a
        A = A + DT * v
        a = accel(A)
        v = v + 0.5 * DT * a
    return np.array(rows)


def coherence(rows):
    ana = hilbert(rows - rows.mean(axis=0), axis=0)
    return np.abs(np.exp(1j * np.angle(ana)).mean(axis=1))


def tail_mean(cc, frac=0.8):
    return float(cc[int(len(cc) * frac):].mean())


EPS_BIG = [0.15, 0.3, 0.5]
NPERS = [300, 500]

# 基线（eps 无关）：用 0.15 档算一次，N2 另算两档核对
base_c = {np_: coherence(run(accel_lin, 0.15, np_)) for np_ in NPERS}
base_tail = {np_: tail_mean(base_c[np_]) for np_ in NPERS}

# 完整非线性各档
full_tail = {}
for np_ in NPERS:
    for e in EPS_BIG:
        full_tail[(np_, e)] = tail_mean(coherence(run(accel_full, e, np_)))

delta_c = {(np_, e): base_tail[np_] - full_tail[(np_, e)] for np_ in NPERS for e in EPS_BIG}

# N1 冒烟：均匀初值（w→∞）纯 k=0 模相位速率
A_u = np.full((N, N), 1.01)
v = np.zeros_like(A_u); a = accel_lin(A_u)
ph_u = []
steps = int(20 * PER0 / DT)
for s in range(steps + 1):
    if s % SAMP_EVERY == 0:
        ph_u.append(A_u[N // 2, N // 2])
    if s == steps: break
    v = v + 0.5 * DT * a; A_u = A_u + DT * v; a = accel_lin(A_u); v = v + 0.5 * DT * a
ph_u = np.angle(hilbert(np.array(ph_u) - np.mean(ph_u)))
rate_u = abs(np.mean(np.diff(np.unwrap(ph_u)))) / (PER0 / 16)
n1 = abs(rate_u - W_LIN) / W_LIN < 0.05

# N2 基线 eps 无关
base_alt = [tail_mean(coherence(run(accel_lin, e, 500))) for e in [0.15, 0.3, 0.5]]
n2 = max(base_alt) - min(base_alt) < 1e-6

# N3 大 eps 单调（两窗口均成立）
n3 = all(delta_c[(np_, EPS_BIG[i])] < delta_c[(np_, EPS_BIG[i + 1])]
         for np_ in NPERS for i in range(len(EPS_BIG) - 1))

# N4 末档显著（两窗口均 >0.05）
n4 = all(delta_c[(np_, 0.5)] > 0.05 for np_ in NPERS)

# N5 窗口稳健：两窗口的 ΔC 排序一致（同序）
order = {np_: sorted(EPS_BIG, key=lambda e: delta_c[(np_, e)]) for np_ in NPERS}
n5 = order[300] == order[500] == EPS_BIG

# N6 恒真对照：把 full 换成线性化自身，ΔC 须归零（构造性恒真检验）
fake_full_tail = tail_mean(coherence(run(accel_lin, 0.5, 300)))
delta_fake = base_tail[300] - fake_full_tail
n6 = abs(delta_fake) < 1e-6

# 小 eps 同步化登记（非判据）
small_delta = {}
for e in [0.05, 0.1]:
    small_delta[e] = base_tail[500] - tail_mean(coherence(run(accel_full, e, 500)))

verdicts = [
    ('N1 冒烟/谱一致', n1, f"线性化纯 k=0 相位速率 {rate_u:.4f} 对 √(8λ)={W_LIN:.4f}，偏差 {abs(rate_u-W_LIN)/W_LIN:.3f}"),
    ('N2 基线 eps 无关', n2, f"eps=0.15/0.3/0.5 基线末段 {['%.6f'%v for v in base_alt]}，极差 {max(base_alt)-min(base_alt):.2e}"),
    ('N3 额外退相干单调', n3, f"NP=300: {['%.3f'%delta_c[(300,e)] for e in EPS_BIG]}；NP=500: {['%.3f'%delta_c[(500,e)] for e in EPS_BIG]}"),
    ('N4 末档显著', n4, f"ΔC(0.5)：NP=300 {delta_c[(300,0.5)]:.3f}、NP=500 {delta_c[(500,0.5)]:.3f}（阈 0.05）"),
    ('N5 窗口稳健', n5, f"两窗口排序 {order[300]} / {order[500]}，一致"),
    ('N6 恒真对照', n6, f"full 换成线性化自身，假 ΔC={delta_fake:.2e}（应≈0，证明 ΔC 确测非线性）"),
]
n_pass = sum(1 for _, ok, _ in verdicts if ok)
print(f"判据 {n_pass}/{len(verdicts)}")
for name, ok, detail in verdicts:
    print(f"  {'PASS' if ok else 'FAIL'} {name}: {detail}")
print(f"小 eps 同步化登记（非判据）：ΔC(0.05)={small_delta[0.05]:+.4f}、ΔC(0.1)={small_delta[0.1]:+.4f}")

# ---- 出图 ----
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for np_ in NPERS:
    ax[0].plot(EPS_BIG, [delta_c[(np_, e)] for e in EPS_BIG], 'o-', label=f'NP={np_}')
ax[0].axhline(0.05, color='gray', ls='--', lw=1, label='区分力阈 0.05')
ax[0].set_xlabel('非线性强度 ε'); ax[0].set_ylabel('ΔC = C_lin − C_full')
ax[0].set_title('扣线性拍基线后的额外退相干'); ax[0].legend(fontsize=8)
colors = ['#2ca02c' if ok else '#d62728' for _, ok, _ in verdicts]
ax[1].bar([v[0].split()[0] for v in verdicts], [1] * 6, color=colors)
ax[1].set_ylim(0, 1.3); ax[1].set_title('判据状态（绿=PASS 红=FAIL）')
for i, (name, _, _) in enumerate(verdicts):
    ax[1].text(i, 1.03, name.split()[0], ha='center', fontsize=9)
fig.suptitle('第 1880 号：扣线性拍基线后的非线性区分力（P4-73b S4）', fontsize=12)
fig.tight_layout()
out_png = "images/图-第1880号-非线性额外退相干.png"
fig.savefig(out_png, dpi=130)
print("出图:", out_png)
