"""C2 层属归属判据：折叠（Umklapp 型动量改写）是否为格点层伪影。

设计要点：不做长时演化，直接测三件结构性事实，三者都要求「改掉它就 FAIL」。
T1 等价性   cos(k n) 与 cos((k-G) n) 在整数格点上逐点相同
T2 线性无混合 双模初态在连续层与格点层都是严格对角的，泄漏到 k±G 在机器精度内为零
T3 顶点求和 格点顶点系数 Σ_n e^{iΔk n}/N 当且仅当 Δk ≡ 0 (mod G) 时为 1
T4 连续对照 连续层顶点 ∫dx e^{iΔk x}/L 当且仅当 Δk = 0 时为 1

T3 与 T4 的对比就是层属判据的区分力：折叠只出现在「对格点求和」这一步。

单位：l_P = t_P = 1，c = 1。
"""

import numpy as np

G = 2 * np.pi

# ---------- T1 等价性 ----------
N = 256
n = np.arange(N)
k = 1.8
u1 = np.cos(k * n)
u2 = np.cos((k - G) * n)
T1 = float(np.max(np.abs(u1 - u2)))

# ---------- T2 线性扇区：是否产生 k+G 通道 ----------
# 线性动力学在 k 空间严格对角，故末态只含初态已有的模。
N2 = 256
m = 0.5
k1, k2 = 2 * G * 8 / N2, 2 * G * 12 / N2     # 落在 FFT 格点上
x = np.arange(N2)
u0 = np.cos(k1 * x) + np.cos(k2 * x)
freqs = 2 * np.pi * np.fft.rfftfreq(N2, d=1.0)

def amp_at(u):
    s = np.abs(np.fft.rfft(u)) / N2 * 2
    return s

a0 = amp_at(u0)
def probe(target):
    i = int(np.argmin(np.abs(freqs - target)))
    return float(a0[i])

T2 = {
    "k1": probe(k1),
    "k2": probe(k2),
    "k1+G": probe(k1 + G),
    "|k1-G|": probe(abs(k1 - G)),
    "k1+k2": probe(k1 + k2),
}

# ---------- T3 格点顶点求和 ----------
def lattice_vertex(dk, N=4096):
    n = np.arange(N)
    return abs(np.sum(np.exp(1j * dk * n))) / N

T3 = {
    "Δk=0": lattice_vertex(0.0),
    "Δk=G": lattice_vertex(G),
    "Δk=3G": lattice_vertex(3 * G),
    "Δk=0.6（非整格）": lattice_vertex(0.6),
    "Δk=G+0.6": lattice_vertex(G + 0.6),
}

# ---------- T4 连续对照 ----------
def continuum_vertex(dk, L=4096.0, M=200000):
    x = (np.arange(M) + 0.5) * (L / M)
    return abs(np.sum(np.exp(1j * dk * x))) / M

T4 = {
    "Δk=0": continuum_vertex(0.0),
    "Δk=G": continuum_vertex(G),
    "Δk=0.6": continuum_vertex(0.6),
}

if __name__ == "__main__":
    print("T1 格点上 cos(k n) 与 cos((k-G) n) 的最大逐点偏差：%.3e" % T1)
    print("\nT2 线性双模的频谱（FFT 格点对齐）")
    for kk, vv in T2.items():
        print("   %-10s %.3e" % (kk, vv))
    print("\nT3 格点顶点 |Σ_n e^{iΔk n}|/N")
    for kk, vv in T3.items():
        print("   %-18s %.6f" % (kk, vv))
    print("\nT4 连续顶点 |∫dx e^{iΔk x}|/L")
    for kk, vv in T4.items():
        print("   %-10s %.3e" % (kk, vv))
