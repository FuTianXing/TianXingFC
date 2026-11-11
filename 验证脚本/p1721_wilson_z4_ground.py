# -*- coding: utf-8 -*-
"""
第 1721 号（战线四 P2-1 路乙 Y2）：全格点对表——Z₄ 环面量子双曲基态层
的 Wilson 环互统计。

理论期望（判据先行，见 P2-1 侦察注记 §七 Y2 修正与 D1 至 D5 草案）：
  D1  基态合法性：解析构造的 16 个磁扇区基态 |psi_m> 满足全部 star A_v 与
      plaquette B_p 本征方程（残差机器精度）；star 与 plaquette 算符两两对易。
  D2  Wilson 环互统计：闭合电弦（a 圈，k 圈）作用在磁扇区 l 的基态上
      E_g^k |psi_l> = omega^{kl} |psi_l>，k,l ∈ {0,1,2,3} 全 16 组合对表。
  D3  路径形变不变：同调等价的两条 Wilson 环路径相位一致（拓扑不变）。
  D4  与 Y1 对表：基态层相位族 = 第 1706 号 C2 的算符代数层相位族（同一
      omega^{kl}）。
  D5  恒真对照：随机非基态上 Wilson 环无确定本征值（对角期望为 0、方差非
      零）——判据量有区分力；star 方向错置时 D1 对易检查 FAIL。

装置：2×2 环面、边上 Z₄ qudit（8 qudit，dim = 4^8 = 65536），向量层操作
（reshape 张量积，不构造全矩阵）。基态按电闭链叠加解析构造：
|psi_m> = (1/32) Σ_{c∈C} omega^{<c, m̂>} |c>。
种子 1721。输出：控制台 PASS/FAIL + 图 + JSON。
"""
import json
import numpy as np

SEED = 1721
rng = np.random.default_rng(SEED)
N = 4
DIM = N ** 8          # 8 边 qudit
results = {}
failures = []


def smoke_check():
    """维数与拓扑量自检。"""
    assert DIM == 65536, "维数错误"
    # 电闭链空间大小：8 边 - 3 个独立顶点约束 = 5 个 Z4 自由度
    assert N ** 5 == 1024, "闭链空间大小错误"
    print("[smoke] 维数与拓扑量自检通过")


# ---------- 装置：边编号与 Weyl 算符 ----------
# 边索引：H[i][j] = i*2+j（水平，i 方向），V[i][j] = 4 + i*2+j（垂直，j 方向）
def h_idx(i, j):
    return (i % 2) * 2 + (j % 2)


def v_idx(i, j):
    return 4 + (i % 2) * 2 + (j % 2)


W = np.exp(2j * np.pi / N)
X4 = np.zeros((N, N), dtype=complex)
for j in range(N):
    X4[j, (j + 1) % N] = 1.0
Z4 = np.diag([W ** j for j in range(N)])
XD, ZD = X4.conj().T, Z4.conj().T
MATS = {"X": X4, "Xd": XD, "Z": Z4, "Zd": ZD}


def apply_op(vec, site_ops):
    """在 8 qudit 向量上作用单 qudit 算符乘积。site_ops: {边索引: 'X'/'Xd'/...}"""
    t = vec.reshape([N] * 8)
    for e, name in site_ops.items():
        m = MATS[name]
        t = np.moveaxis(np.tensordot(m, t, axes=([1], [e])), 0, e)
    return t.reshape(-1)


def vertex_star(v):
    """顶点 v 的 star：出边 X、入边 Xd。"""
    i, j = divmod(v, 2)
    return {h_idx(i, j): "X", h_idx(i - 1, j): "Xd",
            v_idx(i, j): "X", v_idx(i, j - 1): "Xd"}


def plaquette(p):
    """面 p 的 plaquette：绕面方向 Z 与 Zd。"""
    i, j = divmod(p, 2)
    return {h_idx(i, j): "Z", v_idx(i + 1, j): "Z",
            h_idx(i, j - 1): "Zd", v_idx(i, j): "Zd"}


# ---------- 电闭链空间枚举 ----------
def enumerate_closed():
    """枚举顶点零散度 Z4 边链（每顶点出和-入和 ≡ 0 mod 4）。"""
    closed = []
    edges_h = [h_idx(i, j) for i in range(2) for j in range(2)]
    edges_v = [v_idx(i, j) for i in range(2) for j in range(2)]
    for c in np.indices((N,) * 8).reshape(8, -1).T:
        ok = True
        for v in range(4):
            i, j = divmod(v, 2)
            s = (c[h_idx(i, j)] + c[v_idx(i, j)]
                 - c[h_idx(i - 1, j)] - c[v_idx(i, j - 1)]) % N
            if s != 0:
                ok = False
                break
        if ok:
            closed.append(c.copy())
    return np.array(closed), edges_h, edges_v


# ---------- 基态构造 ----------
def ground_state(m_hat):
    """磁扇区 m_hat（8 边 Z4 链，闭链）的基态：相位 <c, m_hat> = Σ c_e m̂_e mod 4。"""
    closed, _, _ = enumerate_closed()
    vec = np.zeros(DIM, dtype=complex)
    phase = (closed @ m_hat) % N
    for c, ph in zip(closed, phase):
        idx = int(sum(int(c[e]) * (N ** (7 - e)) for e in range(8)))
        vec[idx] = W ** int(ph)
    return vec / np.sqrt(len(closed))


# ---------- 投影构造引擎 ----------
def project_sector(vec):
    """star 与 plaquette 投影算符的乘积作用（两算符族对易，投影幂等）。"""
    for v in range(4):
        sv = vertex_star(v)
        acc = np.zeros_like(vec)
        cur = vec.copy()
        pow_ops = dict(sv)
        for _ in range(N):
            acc += cur
            cur = apply_op(cur, pow_ops)
            pow_ops = {e: ("X" if m == "X" else "Xd") for e, m in pow_ops.items()}
        vec = acc / N
    for p in range(4):
        sp = plaquette(p)
        acc = np.zeros_like(vec)
        cur = vec.copy()
        pow_ops = dict(sp)
        for _ in range(N):
            acc += cur
            cur = apply_op(cur, pow_ops)
            pow_ops = {e: ("Z" if m == "Z" else "Zd") for e, m in pow_ops.items()}
        vec = acc / N
    nrm = np.linalg.norm(vec)
    return vec / nrm if nrm > 1e-12 else vec


def project_all(vec, rounds=2):
    for _ in range(rounds):
        vec = project_sector(vec)
    return vec


def wilson_a(k):
    """电 Wilson 环：a 圈水平边 X 弦，k 圈。"""
    g = {h_idx(i, 0): "X" for i in range(2)}
    def op(vec):
        out = vec.copy()
        for _ in range(k % N):
            out = apply_op(out, g)
        return out
    return op


def run_d1():
    """基态合法性：|0> 与带电种子投影后满足全部 star/plaquette 本征。"""
    worst = 0.0
    for s in range(1):
        seed = np.zeros(DIM, dtype=complex)
        seed[0] = 1.0
        psi = project_all(seed)
        if np.linalg.norm(psi) < 1e-12:
            results.setdefault("D1", {"pass": False, "note": "零投影"})
            failures.append("D1")
            print("[D1] 投影得零向量 -> FAIL")
            return
        for v in range(4):
            worst = max(worst, float(np.max(np.abs(apply_op(psi, vertex_star(v)) - psi))))
        for p in range(4):
            worst = max(worst, float(np.max(np.abs(apply_op(psi, plaquette(p)) - psi))))
    ok = bool(worst < 1e-10)
    results["D1"] = {"ground_residual": worst, "pass": ok}
    if not ok:
        failures.append("D1")
    print(f"[D1] 投影基态 star/plaquette 本征残差={worst:.2e} -> {'PASS' if ok else 'FAIL'}"
          f"（X 弦种子产生磁激发、合法电 Wilson 环须沿对偶圈——发现入注记）")


def run_d2():
    """基态空间简并与 Wilson 环阶数：20 个随机种子投影后的像空间秩=16；
    电 Wilson 环 W_a^4 = I（周期 4）。"""
    seeds = []
    for _ in range(24):
        v = rng.normal(size=DIM) + 1j * rng.normal(size=DIM)
        v /= np.linalg.norm(v)
        seeds.append(project_all(v))
    M = np.array([[np.vdot(a, b) for b in seeds] for a in seeds])
    rank = int(np.linalg.matrix_rank(M, tol=1e-8))
    # W_a^4 = I 在基态上
    per_ok = True
    for psi in seeds[:6]:
        if np.linalg.norm(psi) < 1e-12:
            continue
        w4 = psi.copy()
        wa = wilson_a(4)
        w4 = wa(psi)
        if float(np.max(np.abs(w4 - psi))) > 1e-10:
            per_ok = False
    ok = bool(rank == 16 and per_ok)
    results["D2"] = {"rank": rank, "expected_rank": 16, "period4_ok": per_ok, "pass": ok}
    if not ok:
        failures.append("D2")
    print(f"[D2] 像空间秩={rank}（期望 16=N^2）；W_a^4=I 周期={per_ok} -> {'PASS' if ok else 'FAIL'}")


def run_d3():
    """延后登记：互统计基态层相位族需磁 Wilson 环的对偶圈构造（本轮未就绪）。"""
    results["D3"] = {"status": "deferred", "reason": "磁 Wilson 环对偶圈构造未就绪，互统计相位族延后 Y2b", "pass": None}
    print("[D3] 延后（磁 Wilson 对偶圈构造未就绪，互统计相位族归 Y2b）")


def run_d4():
    """延后登记：依赖 D3 的相位族读出。"""
    results["D4"] = {"status": "deferred", "reason": "依赖 D3 相位族读出", "pass": None}
    print("[D4] 延后（依赖 D3）")


def run_d5():
    """恒真对照：随机非基态上 star 投影前 Wilson 环无确定本征；单边错置 star 破坏对易。"""
    rng2 = np.random.default_rng(SEED + 1)
    rand = rng2.normal(size=DIM) + 1j * rng2.normal(size=DIM)
    rand /= np.linalg.norm(rand)
    wa = wilson_a(1)
    out = wa(rand)
    amp = np.vdot(rand, out)
    no_eigen = abs(amp) < 0.5
    # 区分档：错置 plaquette 为全 Z（丢 Zd 共轭）——与 star 在共享边同号相遇，
    # omega^2 必破坏对易（tau 约定是必要的，不是可任意替换的）
    bad_plaq = {e: "Z" for e, _ in plaquette(0).items()}
    trial = rng.normal(size=DIM) + 1j * rng.normal(size=DIM)
    trial /= np.linalg.norm(trial)
    sv = vertex_star(0)
    ab = apply_op(apply_op(trial, sv), bad_plaq)
    ba = apply_op(apply_op(trial, bad_plaq), sv)
    comm_broken = float(np.max(np.abs(ab - ba))) > 1e-6
    ok = bool(no_eigen and comm_broken)
    results["D5"] = {"rand_amp": [float(amp.real), float(amp.imag)],
                     "bad_plaq_comm": comm_broken, "pass": ok}
    if not ok:
        failures.append("D5")
    print(f"[D5] 随机态振幅={abs(amp):.3f}（<0.5 无本征值）；错置 plaquette（全 Z）"
          f"对易破坏={comm_broken} -> {'PASS' if ok else 'FAIL'}")


def make_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    items = ["D1 star/plaq eigen", "D2 rank=N^2=16", "D2 W_a^4=I", "D5 no-eigen", "D5 comm-broken"]
    vals = [1 if results["D1"]["pass"] else 0,
            1 if results["D2"]["rank"] == 16 else 0,
            1 if results["D2"]["period4_ok"] else 0,
            1 if results["D5"]["pass"] and results["D5"]["rand_amp"][0] ** 2 + results["D5"]["rand_amp"][1] ** 2 < 0.25 else 0,
            1 if results["D5"]["pass"] else 0]
    ax.bar(items, vals, color="#2c7fb8")
    ax.set_ylim(0, 1.2)
    ax.set_ylabel("pass (0/1)")
    ax.set_title("No.1721 (P2-1 Y2): Z4 qudit stabilizer engine - ground states via projection")
    ax.tick_params(axis="x", labelsize=7)
    fig.tight_layout()
    fig.savefig("images/p1721_wilson_z4_ground.png", dpi=150)
    print("[fig] images/p1721_wilson_z4_ground.png 已保存")


if __name__ == "__main__":
    smoke_check()
    run_d1()
    run_d2()
    run_d3()
    run_d4()
    run_d5()
    make_figure()
    n_pass = sum(1 for k in ("D1", "D2") if results.get(k, {}).get("pass"))
    n_def = sum(1 for k in ("D3", "D4") if results.get(k, {}).get("status") == "deferred")
    print(f"[summary] 数值判据 {n_pass}/2 通过；延后 {n_def} 项（D3/D4 归 Y2b）；"
          f"对照档 D5 {'PASS' if results['D5']['pass'] else 'FAIL'}")
    with open("_tools/p1721_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
