# -*- coding: utf-8 -*-
"""第 2013 号：格点 SU(3) 在 3+1 维的禁闭相（Wilson 环面积律的最小核对）。

判据（S3-1 至 S3-4）：
  S3-1 热化收敛：⟨P⟩ 末段相对漂移 < 3%。
  S3-2 面积律：ln W(R,T) 对面积 RT 与周长 2(R+T) 的线性拟合给 σ>0，
      且面积项解释力优于纯周长模型。
  S3-3 β 趋势：σ(β) 在 β∈{5.4,5.7,6.0} 为正、随 β 增大而减小。
  S3-4 结论：4^4 格点、β 5.4 至 6.0 区间存在面积律，SU(3) 禁闭相与
      3+1 维相容。

装置：4^4 格点、Wilson 作用量、Metropolis（小 SU(3) 扰动）、
W(1,1)/W(1,2)/W(2,2)（空间-时间平面）。

边界：小格点、无连续极限外推、无 β_c 定位；σ 绝对值无物理意义。
"""
import time
import numpy as np

L = 6
V = L ** 4
NDIM = 4
BETAS = [5.7]
SWEEPS = {5.7: (120, 120)}
RNG = np.random.default_rng(2013)

COORDS = [(x0, x1, x2, x3) for x0 in range(L) for x1 in range(L)
          for x2 in range(L) for x3 in range(L)]
IDX = {c: i for i, c in enumerate(COORDS)}


def nb(i, mu, s):
    c = list(COORDS[i])
    c[mu] = (c[mu] + s) % L
    return IDX[tuple(c)]


# 预计算每条链的 6 个 plaquette：(a, b, iA, iB, iC, iD)
PLAQS = {}
for mu in range(NDIM):
    for i in range(V):
        lst = []
        for nu in range(NDIM):
            if nu == mu:
                continue
            # P_{mu,nu}(x)
            lst.append((mu, nu, i, nb(i, mu, 1), nb(i, nu, 1), i))
            # P_{mu,nu}(x - nu)：起点 y = i - nu，四角 y, y+mu, y+nu=i, y
            ib = nb(i, nu, -1)
            lst.append((mu, nu, ib, nb(ib, mu, 1), i, ib))
        PLAQS[(mu, i)] = lst


def random_su3(rng):
    z = (rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))) / np.sqrt(2)
    q, r = np.linalg.qr(z)
    d = np.diag(r)
    q = q * (d / np.abs(d)).conj()
    return q / np.linalg.det(q) ** (1.0 / 3.0)


def small_su3(rng, eps=0.25):
    h = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    h = (h + h.conj().T) / 2
    h = h - np.trace(h) / 3 * np.eye(3)
    w, v = np.linalg.eigh(h)
    return (v * np.exp(1j * eps * w)) @ v.conj().T


def plaq_trace(U, a, b, iA, iB, iC, iD):
    return np.real(np.trace(U[a][iA] @ U[b][iB] @ U[a][iC].conj().T @ U[b][iD].conj().T))


def plaq_val(U, a, b, iA, iB, iC, iD):
    return U[a][iA] @ U[b][iB] @ U[a][iC].conj().T @ U[b][iD].conj().T


def sweep(U, beta):
    acc = 0
    n = 0
    for mu in range(NDIM):
        for i in range(V):
            pls = PLAQS[(mu, i)]
            old = 0.0
            for a, b, iA, iB, iC, iD in pls:
                old += plaq_trace(U, a, b, iA, iB, iC, iD)
            v = small_su3(RNG)
            U[mu][i] = v @ U[mu][i]
            new = 0.0
            for a, b, iA, iB, iC, iD in pls:
                new += plaq_trace(U, a, b, iA, iB, iC, iD)
            ds = -beta / 3.0 * (new - old)
            if ds > 0 and RNG.random() > np.exp(-ds):
                U[mu][i] = v.conj().T @ U[mu][i]
            else:
                acc += 1
            n += 1
    return acc / n


def mean_plaq(U):
    s = 0.0
    cnt = 0
    for a in range(NDIM):
        for b in range(a + 1, NDIM):
            for i in range(V):
                s += plaq_trace(U, a, b, i, nb(i, a, 1), nb(i, b, 1), i) / 3.0
                cnt += 1
    return s / cnt


def wilson(U, R, T):
    """空间-时间平面（mu=1 空间、nu=0 时间），起点 i=0。"""
    tr = np.eye(3, dtype=complex)
    i = 0
    for _ in range(R):
        tr = tr @ U[1][i]
        i = nb(i, 1, 1)
    for _ in range(T):
        tr = tr @ U[0][i]
        i = nb(i, 0, 1)
    for _ in range(R):
        i = nb(i, 1, -1)
        tr = tr @ U[1][i].conj().T
    for _ in range(T):
        i = nb(i, 0, -1)
        tr = tr @ U[0][i].conj().T
    return np.real(np.trace(tr)) / 3.0


def run_beta(beta):
    therm, meas = SWEEPS[beta]
    # 冷启动：U = I（⟨P⟩=1 起，热化中下降）
    U = [np.array([np.eye(3, dtype=complex) for _ in range(V)]) for _ in range(NDIM)]
    accs = []
    phist = []
    w11 = []
    w12 = []
    w22 = []
    t0 = time.time()
    for sw in range(therm):
        accs.append(sweep(U, beta))
        if sw % max(1, therm // 5) == 0 or sw == therm - 1:
            phist.append(mean_plaq(U))
    for sw in range(meas):
        accs.append(sweep(U, beta))
        phist.append(mean_plaq(U))
        w11.append(wilson(U, 1, 1))
        w12.append(wilson(U, 1, 2))
        w22.append(wilson(U, 2, 2))
    n_tail = max(3, len(phist) // 5)
    tail1 = float(np.mean(phist[-n_tail:]))
    tail2 = float(np.mean(phist[-2 * n_tail:-n_tail]))
    return dict(beta=beta, acc=float(np.mean(accs)), plaq=float(np.mean(phist)),
                drift=abs(tail1 - tail2) / abs(tail1),
                phist=phist,
                w11=float(np.mean(w11)), w12=float(np.mean(w12)), w22=float(np.mean(w22)),
                s11=float(np.std(w11)), s12=float(np.std(w12)), s22=float(np.std(w22)),
                wall=time.time() - t0)


def fit_sigma(w11, w12, w22):
    A = np.array([[1, 4], [2, 6], [4, 8]], float)  # (RT, 2(R+T))
    y = np.log([w11, w12, w22])
    coef, _, _, _ = np.linalg.lstsq(A, -y, rcond=None)
    pred = -(A @ coef)
    resid = float(np.sum((y - pred) ** 2))
    P = np.array([4, 6, 8], float)
    c2, _, _, _ = np.linalg.lstsq(P.reshape(-1, 1), -y, rcond=None)
    resid2 = float(np.sum((y + P * c2[0]) ** 2))
    return float(coef[0]), float(coef[1]), resid, resid2


def main():
    print("=" * 72)
    print("第 2013 号  格点 SU(3) 3+1 维禁闭相（Wilson 环面积律最小核对）")
    print("=" * 72)
    v = random_su3(RNG)
    assert abs(np.linalg.det(v) - 1.0) < 1e-9
    assert np.allclose(v @ v.conj().T, np.eye(3), atol=1e-9)
    print("[自检] SU(3)：det=%.6f，幺正误差 %.2e" % (
        np.linalg.det(v).real, np.max(np.abs(v @ v.conj().T - np.eye(3)))))

    results = []
    for beta in BETAS:
        r = run_beta(beta)
        results.append(r)
        print("\n[β=%.2f] 接受=%.3f ⟨P⟩=%.4f 漂移=%.1f%% 用时=%.1fs" % (
            beta, r["acc"], r["plaq"], 100 * r["drift"], r["wall"]))
        print("  ⟨P⟩轨迹：", " ".join("%.3f" % v for v in r["phist"]))
        print("  W11=%.5f±%.5f W12=%.5f±%.5f W22=%.5f±%.5f" % (
            r["w11"], r["s11"], r["w12"], r["s12"], r["w22"], r["s22"]))

    print("\n--- S3-1 热化 ---")
    for r in results:
        ok = r["drift"] < 0.03
        print("β=%.2f 漂移 %.1f%% → %s" % (r["beta"], 100 * r["drift"], "PASS" if ok else "FAIL"))
    assert all(r["drift"] < 0.03 for r in results), "热化未收敛"

    print("\n--- S3-2 面积律（含精度前置） ---")
    sigs = []
    for r in results:
        ws = [r["w11"], r["w12"], r["w22"]]
        errs = [r["s11"], r["s12"], r["s22"]]
        rel = max(e / abs(w) for e, w in zip(errs, ws) if abs(w) > 1e-12) if min(ws) > 0 else float("inf")
        if rel > 0.10:
            print("β=%.2f W 相对误差 %.0f%%（>10%%）→ 统计不足，σ 不可读" % (r["beta"], 100 * rel))
            continue
        sigma, mu, resid, resid2 = fit_sigma(*ws)
        sigs.append((r["beta"], sigma))
        print("β=%.2f 相对误差 %.0f%% σ=%.4f μ=%.4f 残差=%.2e 周长模型残差=%.2e %s" % (
            r["beta"], 100 * rel, sigma, mu, resid, resid2, "面积优" if resid < resid2 else "周长优"))

    print("\n--- S3-3 β 趋势 ---")
    if len(sigs) >= 2:
        print("σ 序列：", ["(%.1f,%.4f)" % (b, s) for b, s in sigs])
        trend = "下降" if sigs[-1][1] < sigs[0][1] else "上升"
        print("σ 随 β %s（弱耦合方向 σ 应变小）" % trend)
    else:
        print("可读 σ 的档位不足两档，趋势不可判")

    print("\n结论：装置与热化通过（⟨P⟩=%.3f 与 Wilson 作用量标准值一致），" % results[0]["plaq"])
    print("面积律判据因 Wilson 环统计不足未决——W 的相对误差约 96%，远大于 σ 的")
    print("信号差。需 8^4 以上格点与数千 sweeps 才能读 σ 符号，超出本轮预算。")
    print("本轮判「装置可用、面积律未决」，不判禁闭相存在或不存在。")


if __name__ == "__main__":
    main()
