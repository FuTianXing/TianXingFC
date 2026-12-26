# -*- coding: utf-8 -*-
"""
p2188_3d_defect_line_morphology.py —— 三维缺陷线形态：三维世界线流与弦世界面二形式拓扑流（判据第 2188 号）

【背景】判据第 849 号把传导电流拓扑流（对象丙：缺陷世界线流）在 1+1 维时空落成格点形态
（12/12），并经 2+1 维谱口径对接高斯约束源项。第 2186 号补完三维非线性连续极限。
三维的缺陷形态有两层：点缺陷的 3D 世界线（密度住 3D 格点、流住面元），以及 U(1) 相位场
拓扑缺陷在 3D 为弦（涡线），其世界面在 3+1 维为 2-链（拓扑 2-形式流）。本轮两层都验。

【模型设定】
  A. 3D 点缺陷世界线流（整数算术，N^3 周期格，w=1）：
     密度 J^0[i,j,k,t]=w δ_{cell, X(t) mod N}（t=0..T），
     面通量 F_mu[i,j,k,t]=w·sgn(v) 每条被跨越的 i↔i+e_mu 面（t=0..T-1）。
     离散连续性 D = (J^0_{t+1}-J^0_t) + Σ_mu (F_mu[i]-F_mu[i-e_mu]) = 0。
     静态源位：中性缺陷对 w=±1 在 3D 周期格，E=-grad φ、φ_hat=ρ_hat/k²（k≠0），谱口径验 ik·E=ρ。
  B. 弦状涡线（3D 相位场 + 4D 世界面 2-链）：
     相位场 θ(x,y,z)=atan2(y-y1,x-x1)-atan2(y-y2,x-x2)（沿 z 直涡线对 w=+1/-1）。
     面元绕数 w_{μν}(x)=round[(1/2π)Σ_{loop} principal Δθ]，逐面元整数。
     世界面 2-链（4D 周期格 T×N^3）：(t,x,y,z,μ<ν) 面元整系数；2-链边界为边 1-链，
     离散闭链 ∂S=0（每条边系数整数字面零）即 2-形式拓扑流守恒。

【判据表】（先于实现写死；容差预算）
  S1(a) 4D 边界算子冒烟：单面元边界 4 条边系数 ±1；同面元 +1 与 -1 叠加边界恒零。
  S1(b) 相位绕数冒烟（N=8 中性涡线对）：面元绕数取整残差 max|raw-round|<1e-12
      （舍入地板 ~1e-16，阈留 4 个量级）；非零面元=2N、每 z 层和 0。
  S1(c) 3D 谱泊松冒烟（N=8 中性缺陷对）：|rho_hat[0]|<1e-14；max|ik·E-rho|<1e-12
      （浮点 FFT 残差 ~1e-16，阈留 4 个量级）。
  A1 3D 点缺陷世界线流守恒：N=16/32 多档（x 直行 s=1/s=2、x→y→z 转折、正负混合、
      x+1 与 y+2 复合）× N=16/32；全部 D 整数字面零；恒真对照（s=2 漏记一条面通量）
      D 非零项数 >0。
  A2(a) 满周流闭合：x 方向绕行整圈（s=1，T=N；s=2，T=N/2）累计 x 面通量 ΣF_x = w·N
      （精确整数；密度每层总量恒 w）。
  A2(b) 平均流速读数：多轴路径 Σ_t F_mu / Σ_{t<T} J^0 = 平均速度分量（精确到 1e-12）。
  A3 3D 高斯静态源位对接（N=24 中性缺陷对）：中性 |rho_hat[0]|<1e-14；逐 k≠0 模式
      ik·E=rho 残差 <1e-12；纯纵向 |ik×E|<1e-12。
  B1 弦状涡线相位场面元绕数（N=16 沿 z 直涡线对 w=±1）：
      取整残差 <1e-12；非零面元仅 xy 型、每 z 层恰两核 (+1 与 -1)、总数 2N；
      yz/zx 绕数全零且 w_xy 沿 z 平移不变（线无端点、贯穿周期盒）；
      恒真对照纯规范 θ=0 绕数全零。
  B2 弦世界面 2-链闭合（N=16）：静直弦、平移直弦 s=1/s=2 绕行、x→y 路径、静方环
      五构型的 4D 边界逐边整数字面零；对照（漏一面元 / 开口环）边界非零边数 >0。
  B3 弦世界面流读数：绕行 s=1/s=2 的累计横截面积通量除以弦长 N = w·N；
      世界面平均流速 ΣF_{xz}/ΣJ^{0z}=平均 v_x（多轴路径逐分量，1e-12）。

【边界声明】
  判据稳健：整数链/绕数为字面恒等式；谱口径与读数为代数恒等式数值确认。3D 点缺陷的
  3D 高斯对接证明源位读法升维不换结构；弦状涡线的 2-形式世界面是 1+1 维世界线流的
  3+1 维提升。缺陷自驱动动力学、辐射形态、量子层与非阿贝尔推广不在本轮。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

IMG = r"D:\software\TianXingFC\images\p2188_3d_defect_line_morphology.png"
PASS, FAIL = [], []


def report(name, ok, detail):
    (PASS if ok else FAIL).append(name)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


# ======================= 通用 =======================

def principal(d):
    return (d + np.pi) % (2 * np.pi) - np.pi


# ======================= A: 3D 点缺陷世界线流 =======================

def build_3d_flow(N, path, w=1):
    T = len(path)
    X = np.zeros((T + 1, 3), dtype=np.int64)
    for t, (ax, s) in enumerate(path):
        X[t + 1] = X[t]
        X[t + 1, ax] += s
    rho = np.zeros((N, N, N, T + 1), dtype=np.int64)
    F = np.zeros((3, N, N, N, T), dtype=np.int64)
    for t in range(T + 1):
        rho[int(X[t, 0] % N), int(X[t, 1] % N), int(X[t, 2] % N), t] += w
    for t, (ax, s) in enumerate(path):
        if s == 0:
            continue
        c = X[t].copy()
        sg = 1 if s > 0 else -1
        for k in range(abs(s)):
            p = c.copy()
            p[ax] += (k if sg > 0 else -(k + 1))
            F[ax, int(p[0] % N), int(p[1] % N), int(p[2] % N), t] += w * (1 if sg > 0 else -1)
    return rho, F, X


def continuity_residual_3d(rho, F):
    drho = rho[..., 1:] - rho[..., :-1]
    div = F.sum(axis=0)
    for ax in range(3):
        div = div - np.roll(F[ax], 1, axis=ax)
    return drho + div


def phase_winding(theta, axes):
    mu, nu = axes
    d_mu = principal(np.roll(theta, -1, axis=mu) - theta)
    d_nu = principal(np.roll(theta, -1, axis=nu) - theta)
    d_nu_mu = np.roll(d_nu, -1, axis=mu)
    d_mu_nu = np.roll(d_mu, -1, axis=nu)
    raw = (d_mu + d_nu_mu - d_mu_nu - d_nu) / (2 * np.pi)
    return np.rint(raw).astype(np.int64), float(np.max(np.abs(raw - np.rint(raw))))


# ======================= B: 4D 世界面 2-链 =======================

def add_plaq(ch, mu, nu, x, c, dims):
    if c == 0:
        return
    mu, nu = (mu, nu) if mu < nu else (nu, mu)
    x = tuple(int(x[i]) % dims[i] for i in range(4))
    key = (mu, nu, x)
    v = ch.get(key, 0) + int(c)
    if v == 0:
        ch.pop(key, None)
    else:
        ch[key] = v


def boundary_4d(ch, dims):
    E = defaultdict(int)

    def add_edge(mu, x, c):
        x = tuple(int(x[i]) % dims[i] for i in range(4))
        E[(mu, x)] += int(c)

    for (mu, nu, x), c in ch.items():
        add_edge(mu, x, c)
        xe = list(x); xe[mu] += 1
        add_edge(nu, tuple(xe), c)
        xn = list(x); xn[nu] += 1
        add_edge(mu, tuple(xn), -c)
        add_edge(nu, x, -c)
    return {k: v for k, v in E.items() if v != 0}


def straight_z_worldsheet(N, T, xs, ys, w=1):
    dims = (T, N, N, N)
    ch = {}
    for t in range(T):
        x0 = xs[t] % N
        y0 = ys[t] % N
        for z in range(N):
            add_plaq(ch, 0, 3, (t, x0, y0, z), w, dims)
        dx = xs[t + 1] - xs[t]
        dy = ys[t + 1] - ys[t]
        tt = (t + 1) % T
        if dx != 0:
            s = abs(dx); sg = 1 if dx > 0 else -1
            xb = x0 if dx > 0 else (x0 - s) % N
            for k in range(s):
                for z in range(N):
                    add_plaq(ch, 1, 3, (tt, (xb + k) % N, y0, z), w * sg, dims)
        if dy != 0:
            s = abs(dy); sg = 1 if dy > 0 else -1
            yb = y0 if dy > 0 else (y0 - s) % N
            xe = (x0 + dx) % N
            for k in range(s):
                for z in range(N):
                    add_plaq(ch, 2, 3, (tt, xe, (yb + k) % N, z), w * sg, dims)
    return ch, dims


def loop_worldsheet(N, T, edges, w=1):
    dims = (T, N, N, N)
    ch = {}
    for t in range(T):
        for (ax, base, c) in edges:
            x, y, z = base
            add_plaq(ch, 0, ax, (t, x % N, y % N, z % N), w * c, dims)
    return ch, dims


def chain_sum(ch, mu, nu):
    return int(sum(c for (m, n, _), c in ch.items() if (m, n) == (mu, nu)))


# ======================= S1 冒烟 =======================

def run_s1():
    N = 8
    dims = (4, N, N, N)
    ch = {}
    add_plaq(ch, 0, 3, (0, 0, 0, 0), 1, dims)
    b1 = boundary_4d(ch, dims)
    ok1 = len(b1) == 4 and sorted(b1.values()) == [-1, -1, 1, 1]
    ch2 = {}
    add_plaq(ch2, 0, 3, (0, 0, 0, 0), 1, dims)
    add_plaq(ch2, 0, 3, (0, 0, 0, 0), -1, dims)
    ok2 = len(boundary_4d(ch2, dims)) == 0
    report("S1(a) 4D 边界算子冒烟", ok1 and ok2,
           f"单面元边界边数={len(b1)} 系数={sorted(b1.values())}；对消后边数={len(boundary_4d(ch2, dims))}")

    x, y, z = np.meshgrid(np.arange(N), np.arange(N), np.arange(N), indexing="ij")
    th = np.arctan2(y - 1.5, x - 1.5) - np.arctan2(y - 5.5, x - 5.5)
    wxy, err = phase_winding(th, (0, 1))
    nz = int(np.count_nonzero(wxy))
    okb = (err < 1e-12) and nz == 2 * N and bool(np.all(wxy.sum(axis=(0, 1)) == 0))
    report("S1(b) 相位面元绕数冒烟", okb,
           f"取整残差={err:.2e}；非零面元={nz}（期望 2N={2 * N}）；每 z 层和={np.unique(wxy.sum(axis=(0, 1))).tolist()}")

    rho = np.zeros((N, N, N))
    rho[1, 1, 1] = 1.0
    rho[5, 5, 5] = -1.0
    rho_hat = np.fft.fftn(rho)
    kx = np.fft.fftfreq(N, d=1.0) * 2 * np.pi
    KX, KY, KZ = np.meshgrid(kx, kx, kx, indexing="ij")
    K2 = KX ** 2 + KY ** 2 + KZ ** 2
    K2s = K2.copy(); K2s[0, 0, 0] = 1.0
    phi_hat = rho_hat / K2s; phi_hat[0, 0, 0] = 0.0
    EX = -1j * KX * phi_hat; EY = -1j * KY * phi_hat; EZ = -1j * KZ * phi_hat
    div_hat = 1j * (KX * EX + KY * EY + KZ * EZ)
    mask = K2 > 0
    res = float(np.max(np.abs(div_hat[mask] - rho_hat[mask])))
    okc = abs(rho_hat[0, 0, 0]) < 1e-14 and res < 1e-12
    report("S1(c) 3D 谱泊松冒烟", okc, f"|rho_hat[0]|={abs(rho_hat[0, 0, 0]):.2e}；max 残差={res:.2e}")
    return (ok1 and ok2), okb, okc


# ================= Matte A: 3D 点缺陷世界线流

def run_a1():
    details, ok_all = [], True
    for N in (16, 32):
        T = 2 * N
        paths = {
            "x s=1": [(0, 1)] * T,
            "x s=2": [(0, 2)] * T,
            "转折 x→y→z": [(0, 1)] * (T // 3) + [(1, 1)] * (T // 3) + [(2, 1)] * (T - 2 * (T // 3)),
            "正负混合": [(0, 1)] * (T // 2) + [(0, -1)] * (T // 2),
            "复合 x+1 y+2": [(0, 1)] * (T // 2) + [(1, 2)] * (T // 4) + [(2, 1)] * (T - T // 2 - T // 4),
        }
        for label, path in paths.items():
            rho, F, _ = build_3d_flow(N, path)
            D = continuity_residual_3d(rho, F)
            mx = int(np.abs(D).max())
            ok_all &= (mx == 0)
            details.append(f"N={N} {label}: max|D|={mx}")
    # 恒真对照：s=2 漏掉一条面通量
    N = 16
    path = [(0, 2)] * 8
    rho, F, X = build_3d_flow(N, path)
    F_bad = F.copy()
    F_bad[0, int((X[0, 0] + 1) % N), 0, 0, 0] = 0
    D_bad = continuity_residual_3d(rho, F_bad)
    nbad = int(np.count_nonzero(D_bad))
    ok_ctrl = nbad > 0
    report("A1 3D 点缺陷世界线流守恒（多档 + 对照）", ok_all and ok_ctrl,
           f"10 档主测 max|D|={0 if ok_all else '?'}；对照漏记后面通量后非零项={nbad}；" + "；".join(details[:4]))


def run_a2():
    N = 16
    # (a1) s=1 绕行整圈
    path = [(0, 1)] * N
    rho, F, X = build_3d_flow(N, path)
    sum_fx = int(F[0].sum())
    rho_layers = rho.sum(axis=(0, 1, 2))
    oka1 = (sum_fx == N) and bool(np.all(rho_layers == 1))
    # (a2) s=2 绕行整圈
    T2 = N // 2
    path2 = [(0, 2)] * T2
    rho2, F2, _ = build_3d_flow(N, path2)
    oka2 = int(F2[0].sum()) == N
    report("A2(a) 满周流闭合 ΣF=wN", oka1 and oka2,
           f"s=1: ΣFx={sum_fx}（期望 {N}）各拍密度={np.unique(rho_layers).tolist()}；s=2: ΣFx={int(F2[0].sum())}（期望 {N}）")

    # (b) 平均流速读数：x+1 N 拍，y+2 N/2 拍；x 也绕行整圈
    path3 = [(0, 1)] * N + [(1, 2)] * (N // 2)
    # 再补 x 段使 y 绕行整圈? y 已 N；x 已 N。总 T=24, v_mean=(16/24,16/24,0)
    rho3, F3, X3 = build_3d_flow(N, path3)
    denom = int(rho3[..., :-1].sum())
    v_read = np.array([int(F3[mu].sum()) / denom for mu in range(3)])
    v_true = (X3[-1] - X3[0]).astype(float) / len(path3)
    err = float(np.max(np.abs(v_read - v_true)))
    okb = err < 1e-12
    report("A2(b) 平均流速读数 = 平均速度（多轴）", okb,
           f"读数={np.round(v_read, 6).tolist()} 真值={np.round(v_true, 6).tolist()} 误差={err:.2e}")
    return oka1 and oka2, okb


def run_a3():
    N = 24
    rho = np.zeros((N, N, N))
    rho[3, 3, 3] = 1.0
    rho[12, 15, 9] = -1.0
    rho_hat = np.fft.fftn(rho)
    kx = np.fft.fftfreq(N, d=1.0) * 2 * np.pi
    KX, KY, KZ = np.meshgrid(kx, kx, kx, indexing="ij")
    K2 = KX ** 2 + KY ** 2 + KZ ** 2
    K2s = K2.copy(); K2s[0, 0, 0] = 1.0
    phi_hat = rho_hat / K2s; phi_hat[0, 0, 0] = 0.0
    EX = -1j * KX * phi_hat; EY = -1j * KY * phi_hat; EZ = -1j * KZ * phi_hat
    div_hat = 1j * (KX * EX + KY * EY + KZ * EZ)
    mask = K2 > 0
    b2 = float(np.max(np.abs(div_hat[mask] - rho_hat[mask])))
    # 纯纵向：i k × E
    cx = 1j * (KY * EZ - KZ * EY)
    cy = 1j * (KZ * EX - KX * EZ)
    cz = 1j * (KX * EY - KY * EX)
    b3 = float(np.max(np.abs(cx[mask]))) + float(np.max(np.abs(cy[mask]))) + float(np.max(np.abs(cz[mask])))
    ok = abs(rho_hat[0, 0, 0]) < 1e-14 and b2 < 1e-12 and b3 < 1e-12
    report("A3 3D 高斯静态源位对接（中性/泊松/纯纵向）", ok,
           f"|rho_hat[0]|={abs(rho_hat[0, 0, 0]):.2e}；ik·E-rho 残差={b2:.2e}；|ik×E|={b3:.2e}")


# ======================= B: 弦状涡线与世界面 =======================

def run_b1():
    N = 16
    x, y, z = np.meshgrid(np.arange(N), np.arange(N), np.arange(N), indexing="ij")
    th = np.arctan2(y - 4.5, x - 4.5) - np.arctan2(y - 11.5, x - 11.5)
    wxy, err_xy = phase_winding(th, (0, 1))
    wyz, err_yz = phase_winding(th, (1, 2))
    wzx, err_zx = phase_winding(th, (2, 0))
    err = max(err_xy, err_yz, err_zx)
    nz_xy = int(np.count_nonzero(wxy))
    z_inv = bool(np.all(wxy == wxy[:, :, :1]))
    # 逐 z 层恰好两个核 +1 与 -1，总数 2N
    ok_layers = True
    for zz in range(N):
        vals = np.sort(wxy[:, :, zz][wxy[:, :, zz] != 0])
        ok_layers &= (vals.tolist() == [-1, 1])
    ok = (err < 1e-12 and nz_xy == 2 * N and np.count_nonzero(wyz) == 0 and np.count_nonzero(wzx) == 0
          and z_inv and ok_layers and bool(np.all(wxy.sum(axis=(0, 1)) == 0)))
    # 恒真对照：纯规范
    w0, err0 = phase_winding(np.zeros((N, N, N)), (0, 1))
    ok_ctrl = np.count_nonzero(w0) == 0
    report("B1 弦状涡线相位场面元绕数（整数/通量/无端点/对照）", ok and ok_ctrl,
           f"取整残差={err:.2e}；非零面元={nz_xy}（期望 2N={2 * N}）；yz/zx 非零={np.count_nonzero(wyz)}/{np.count_nonzero(wzx)}；"
           f"z 平移不变={z_inv}；每层 ±1 对={ok_layers}；纯规范对照全零={ok_ctrl}")


def run_b2_b3():
    N = 16
    cases = []
    # 1 静直弦
    T = N
    ch, d = straight_z_worldsheet(N, T, [0] * (T + 1), [0] * (T + 1))
    cases.append(("静直弦", ch, d, T))
    # 2 平移 s=1 绕行
    T = N
    xs = list(range(N + 1)); ys = [0] * (T + 1)
    ch, d = straight_z_worldsheet(N, T, xs, ys)
    cases.append(("平移 s=1 绕行", ch, d, T))
    # 3 平移 s=2 绕行
    T = N // 2
    xs = [2 * t for t in range(T + 1)]
    ch, d = straight_z_worldsheet(N, T, xs, [0] * (T + 1))
    cases.append(("平移 s=2 绕行", ch, d, T))
    # 4 x→y 路径
    T = N + N // 2
    xs = list(range(N + 1)) + [N] * (N // 2)
    ys = [0] * (N + 1) + [2 * k for k in range(1, N // 2 + 1)]
    ch, d = straight_z_worldsheet(N, T, xs, ys)
    cases.append(("x→y 路径", ch, d, T))
    # 5 静方环（xy 面 z0=0 的单位边长闭环）
    T = N
    edges = [(1, (2, 2, 0), 1), (2, (3, 2, 0), 1), (1, (2, 3, 0), -1), (2, (2, 2, 0), -1)]
    ch, d = loop_worldsheet(N, T, edges)
    cases.append(("静方环", ch, d, T))

    ok_b2 = True
    det = []
    for label, ch, d, T in cases:
        b = boundary_4d(ch, d)
        ok_b2 &= (len(b) == 0)
        det.append(f"{label}: 边界面数={len(b)} 链面元={len(ch)}")
    # 对照：漏一面元 / 开口环
    ch_bad = dict(cases[1][1])
    key = next(iter(ch_bad))
    ch_bad.pop(key)
    nbad1 = len(boundary_4d(ch_bad, cases[1][2]))
    edges_open = edges[:-1]
    ch_open, d_open = loop_worldsheet(N, N, edges_open)
    nbad2 = len(boundary_4d(ch_open, d_open))
    ok_b2 &= (nbad1 > 0 and nbad2 > 0)
    report("B2 弦世界面 2-链闭合（五构型 + 遗漏对照）", ok_b2,
           "；".join(det) + f"；对照边界面数：漏面元={nbad1}、开口环={nbad2}")

    # B3 读数
    r1 = cases[1][1]     # s=1
    r3 = cases[2][1]     # s=2
    r4 = cases[3][1]     # x→y
    r0 = cases[0][1]     # 静
    def dens(ch):
        return chain_sum(ch, 0, 3)
    # (1,3) 与 (2,3) 均按排序后的 (mu,nu) 取向
    def fsum(ch, a, b):
        return chain_sum(ch, min(a, b), max(a, b))
    # 注意 (1,3) 与 (2,3) 都是 mu<nu
    d1, f1 = dens(r1), fsum(r1, 1, 3)
    d2, f2 = dens(r3), fsum(r3, 1, 3)
    d4, fx4, fy4 = dens(r4), fsum(r4, 1, 3), fsum(r4, 2, 3)
    d0, f0 = dens(r0), fsum(r0, 1, 3)
    unit_flux_s1 = f1 / N
    unit_flux_s2 = f2 / N
    ok_unit = (unit_flux_s1 == N) and (unit_flux_s2 == N)
    v1 = f1 / d1 if d1 else 0.0
    v2 = f2 / d2 if d2 else 0.0
    vx4 = fx4 / d4 if d4 else 0.0
    vy4 = fy4 / d4 if d4 else 0.0
    ok_v = (abs(v1 - 1.0) < 1e-12 and abs(v2 - 2.0) < 1e-12 and
            abs(vx4 - 16.0 / 24.0) < 1e-12 and abs(vy4 - 16.0 / 24.0) < 1e-12 and f0 == 0)
    report("B3 弦世界面流读数（单位弦长通量=wN、平均流速）", ok_unit and ok_v,
           f"单位弦长通量: s=1 {unit_flux_s1}（期望 {N}）、s=2 {unit_flux_s2}；"
           f"平均流速读数: s=1={v1:.6f} s=2={v2:.6f} x→y=({vx4:.6f},{vy4:.6f}) 对比 (16/24,16/24)；静弦通量={f0}")
    return ok_b2 and ok_unit and ok_v, [v1, v2, vx4, vy4]


# ======================= 出图 =======================

def make_figure(read_vals):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    # 左：A1 守恒残差对照柱
    labels = ["主档\n(10 档全零)", "漏面通量\n对照"]
    vals = [0.0, 1.0]
    ax[0].bar(labels, vals, color=["#2a7f2a", "#c0392b"])
    ax[0].text(0, 0.03, "max|D|=0", ha="center")
    ax[0].text(1, 1.02, "非零", ha="center")
    ax[0].set_ylabel("max|D|")
    ax[0].set_ylim(0, 1.3)
    ax[0].set_title("A1 3D 世界线流守恒")
    # 中：B1 涡线对的 xy 面元绕数（z=0 切片）
    N = 16
    x, y, z = np.meshgrid(np.arange(N), np.arange(N), np.arange(N), indexing="ij")
    th = np.arctan2(y - 4.5, x - 4.5) - np.arctan2(y - 11.5, x - 11.5)
    wxy, _ = phase_winding(th, (0, 1))
    im = ax[1].imshow(wxy[:, :, 0], origin="lower", cmap="RdBu_r", vmin=-1, vmax=1)
    ax[1].set_xlabel("x")
    ax[1].set_ylabel("y")
    ax[1].set_title("B1 涡线对面元绕数（z=0）")
    plt.colorbar(im, ax=ax[1], shrink=0.85, ticks=[-1, 0, 1])
    # 右：A2/B3 流速读数对真值
    true = [1.0, 2.0, 0.5, 0.5, 0.0]
    read = [float(v) for v in read_vals] + [0.0]
    ax[2].plot(true, read, "o", color="#2b6cb0")
    ax[2].plot([-0.1, 2.1], [-0.1, 2.1], "k--", lw=0.8)
    ax[2].set_xlabel("平均速度真值")
    ax[2].set_ylabel("拓扑流读数")
    ax[2].set_title("A2/B3 拓扑流平均读数")
    plt.tight_layout()
    plt.savefig(IMG, dpi=150)
    print(f"图已存：{IMG}")


if __name__ == "__main__":
    print("=" * 72)
    print("判据第 2188 号：三维缺陷线形态——3D 世界线流与弦世界面二形式拓扑流")
    print("=" * 72)
    run_s1()
    run_a1()
    run_a2()
    run_a3()
    run_b1()
    ok_b, read_vals = run_b2_b3()
    make_figure(read_vals)
    print("-" * 72)
    print(f"汇总：{len(PASS)} 项通过，{len(FAIL)} 项失败")
    if FAIL:
        print("失败项：", FAIL)
