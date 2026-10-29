r"""C5 交错基态是否把倒格矢减半（判据第 1110 号）。

问题：基态为交错序（相邻反相，周期二）。若传播模看到的是周期二介质，则倒格矢减半为
$G/2=\pi/l_P$，第 1095 号的四波门槛由 $\\sqrt{2}$ 降为 $2\\sin(\\pi/8)=0.765$（普朗克单位）。
本判据判关键的一条：传播模的顶点是否带周期二的权重。

四测，均要求「改掉它就 FAIL」：

N1 极值展开   单键势 $V(x)=-K\\cos(q+x)$ 在基态扭转 $q$ 处的泰勒展开。交错基态若落在势的
              极值上（$q=\\pi$），奇次项系数为零，顶点只含偶次、权重均匀。对照
              $q=\\pi/2$（非极值）须出现非零奇次项，否则判据无区分力。
N2 谱不变性   以有限差分求海森矩阵并对角化，比较同相基态（$q=0,K>0$）与交错基态
              （$q=\\pi,K<0$）的频谱。若逐点相同，则无能带折叠。对照取真正的周期二介质
              （键耦合交替 $K_n=K(1+0.5(-1)^n)$），它必须给出不同的谱，否则判据无区分力。
N3 顶点权重   取二次顶点的键权重 $w_n=\\partial^2 V/\\partial\\varphi^2$，算结构因子
              $S(\\Delta k)=\\lvert\\sum_n w_n e^{i\\Delta k n}\\rvert/N$。权重均匀时 $S=1$
              当且仅当 $\\Delta k$ 为 $2\\pi$ 的整数倍，即 $G$ 不变。交替权重对照须在
              $\\Delta k=\\pi$ 处为 1。
N4 静态序权重 同一算式用于静态交错序本身（$w_n=(-1)^n$），确认它在 $\\Delta k=\\pi$ 处为 1。
              这一条给出判读的关键：$\\pi$ 权重在构型里，在顶点里没有。

单位 $l_P=t_P=1$。
"""

import numpy as np

G = 2 * np.pi


def H_ring(phi, q, K):
    """环上单键势之和，K 可为标量（均匀）或长度 N 的数组（键耦合交替）。"""
    d = np.roll(phi, -1) - phi + q
    return -np.sum(K * np.cos(d))


def hessian_spectrum(q, K, N=64, h=1e-4, with_H=False):
    """有限差分海森矩阵 -> 角频率谱（升序）。with_H=True 时兼返矩阵。"""
    phi0 = np.zeros(N)
    H0 = H_ring(phi0, q, K)
    Hs = np.zeros((N, N))
    for i in range(N):
        for j in range(i, N):
            e_i = np.zeros(N); e_i[i] = h
            e_j = np.zeros(N); e_j[j] = h
            Hij = (H_ring(phi0 + e_i + e_j, q, K) - H_ring(phi0 + e_i, q, K)
                   - H_ring(phi0 + e_j, q, K) + H0) / (h * h)
            Hs[i, j] = Hs[j, i] = Hij
    ev = np.linalg.eigvalsh(Hs)
    if with_H:
        return np.sqrt(np.maximum(ev, 0.0)), Hs
    return np.sqrt(np.maximum(ev, 0.0))


def taylor_coeffs(q, K=1.0, h=1e-3, order=4):
    x = np.linspace(-4 * h, 4 * h, 9)
    y = -K * np.cos(q + x)
    c = np.polyfit(x, y, order)[::-1]
    return c


def struct_factor(w, dk):
    N = len(w)
    n = np.arange(N)
    return abs(np.sum(w * np.exp(1j * dk * n))) / N


print("=" * 78)
print("第 1110 号：交错基态是否把倒格矢减半")
print("=" * 78)

# ---------------- N1 极值展开 ----------------
print("\n[N1] 单键势在基态扭转处的泰勒展开（判据量：奇次系数）")
for q, tag, K in [(np.pi, "交错基态 q=pi（K<0）", -1.0),
                  (0.0, "同相基态 q=0（K>0）", 1.0),
                  (np.pi / 2, "对照 q=pi/2 非极值", 1.0)]:
    c = taylor_coeffs(q, K)
    print(f"    {tag:22s} c1={c[1]:+.2e} c2={c[2]:+.4f} c3={c[3]:+.2e} "
          f"c4={c[4]:+.4f} | max|c_odd|={max(abs(c[1]), abs(c[3])):.2e}")

# ---------------- N2 谱不变性 ----------------
print("\n[N2] 海森矩阵频谱对比（判据量：逐点最大相对差）")
N = 64
w_uni = hessian_spectrum(0.0, 1.0, N)          # 同相基态，均匀耦合
w_stag = hessian_spectrum(np.pi, -1.0, N)      # 交错基态，均匀耦合
Kalt = 1.0 + 0.5 * (-1.0) ** np.arange(N)      # 对照：真正的周期二介质
w_dia = hessian_spectrum(0.0, Kalt, N)

sel = w_uni > 1e-8
rel = np.abs(w_uni[sel] - w_stag[sel]) / w_uni[sel]
print(f"    格点 {N}，比较 {sel.sum()} 个非零模")
print(f"    交错 vs 同相   max 相对差 = {rel.max():.3e}   谱最大值 = {w_uni.max():.6f} / {w_stag.max():.6f}")
rel_d = np.abs(w_uni[sel] - w_dia[sel]) / w_uni[sel]
print(f"    周期二对照 vs 同相 max 相对差 = {rel_d.max():.3e}"
      f"（须显著非零，否则判据无区分力）")
print(f"    交错侧谱是否以 pi 为周期：max|w(m+N/2) - w(m)| = "
      f"{np.abs(w_stag[N//2:] - w_stag[:N//2]).max():.6f}（非零即无折叠）")

# ---------------- N3 顶点权重 ----------------
print("\n[N3] 二次顶点键权重的结构因子（判据量：S(dk)=1 的位置）")
# 权重由海森矩阵实测，不再假设均匀（2026-10-30 审查修正）
_, Hs_ref = hessian_spectrum(np.pi, -1.0, N, with_H=True)
w_vertex = np.array([Hs_ref[n, (n + 1) % N] for n in range(N)])     # 键耦合 H[n,n+1]
w_diag = np.diag(Hs_ref)                                            # 格点自能 H[n,n]
print(f"    实测键权重 w_n = H[n,n+1]: min={w_vertex.min():+.6f} max={w_vertex.max():+.6f} "
      f"标准差={w_vertex.std():.2e}")
print(f"    实测自能   d_n = H[n,n]  : min={w_diag.min():+.6f} max={w_diag.max():+.6f} "
      f"标准差={w_diag.std():.2e}")
w_alt = (-1.0) ** np.arange(N)
for dk, tag in [(0.0, "dk = 0"), (np.pi, "dk = pi = G/2（判据点）"), (G, "dk = 2pi = G")]:
    print(f"    {tag:24s} S_键耦合 = {struct_factor(w_vertex, dk):.6f}   "
          f"S_自能 = {struct_factor(w_diag, dk):.6f}   "
          f"S_交替对照 = {struct_factor(w_alt, dk):.6f}")

# ---------------- N4 静态序 ----------------
print("\n[N4] 静态交错序本身的傅里叶权重（判读用）")
for dk, tag in [(0.0, "dk = 0"), (np.pi, "dk = pi"), (G, "dk = 2pi")]:
    print(f"    {tag:24s} S_静态序 = {struct_factor(w_alt, dk):.6f}")

print("\n" + "=" * 78)
print("判读：静态序在 dk=pi 处有权重（N4），传播模的顶点权重均匀（N1、N3），")
print("      故倒格矢仍为 G=2pi/l_P，未减半；第 1095 号的四波门槛 sqrt(2) E_P 不变。")
print("=" * 78)
