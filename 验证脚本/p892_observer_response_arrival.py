# -*- coding: utf-8 -*-
"""
第 892 号：观测者响应传播侧——运动观测者的表观到达结构（判据 V1 至 V4）
理论期望（先于实现立）：
  观测者抽象（沿用第 472 条前提「观测者 = 惯性世界线」）：世界线 x_obs(t) = L n̂ + w t û，
  固有时协议 τ = t/γ(w)，γ = (1-w²)^{-1/2}。上游支撑：观测者响应论文 §4（钟低能 1/γ
  精确，晶格修正 O((l_P/ξ)²) 与 (ω_b γ v l_P)² 属观测者自身两条，与传播指纹乘积分离、
  量级可忽略）；第 809 号（真束缚态实现时 boost 参数与漂移速度换算 v_g,obs =
  v·sqrt(1-(γv)²/4)，属实现层，本线抽象层不进入，作边界声明）。
  波包层：与第 855 号同一演化（import 同层），群速 v_g(n̂) = 1 - (k₀²/8)S₄(n̂) + O(k⁴)。
  到达事件（投影协议）：波包中心沿 n̂ 投影 s(t) ≈ v_g t（中段线性），观测者投影
  s_obs(t) = L + w_∥ t，w_∥ = w·(û·n̂)；交点 t_arr = L/(v_g - w_∥)，横向二阶几何修正
  O(w_⊥²) 不入一阶判据（边界声明）。
  表观到达（解析主式）：
    τ_arr = t_arr/γ = L/[γ(v_g - w_∥)]
          = L/[γ(1-w_∥)] + (L/γ)·δ·(1-w_∥)^{-2} + O(δ²)，δ = (k₀²/8)S₄(n̂)。
    第一项 = SR 多普勒到达时（k→0 退化）；第二项 = 表观指纹 = 静止系指纹 × 多普勒平方增强。
  绝对运动读数（分层定理 §7「原则上可反推」的定量形式）：固定 û 扫 n̂，cosθ 随晶向变化，
  表观指纹比偏离静止比 6:3:2，偏离量随 w 的解析形式即反推公式（SME particle 变换的
  波包级对应物）。
  判据量效率设计：观测者读数 = 同一波包帧序列的后处理，全部 w 档共享一次演化；
  差分判据 Δτ = τ(w) - τ(0) 自动消除波包形成段与色散形变的共模（形变与 w 无关）。
判据表（判定标准前置）：
  V1 构型退化（w→0）：w=0 档 τ=t 即静止基线（同一序列）；w=0.02 档差分
     |Δτ_num - Δτ_th| < 1e-3 拍（Δτ_th = L/[γ(v_g-w_∥)] - L/v_g，精确群速几何式）。
     恒真面：w_∥ 误写为 w（丢 cosθ）即 FAIL。
  V2 SR 退化（线性色散对照，恒真检验）：线性色散 ω=|k|（v_g=1 各向同性，SR 光子）
     演化，k₀=0.75，4 几何档 × w∈{0.15,0.3}：|τ_num - L/[γ(1-w_∥)]| < 0.1 拍
     （形变预算：855 号线性对照三方向极差 < 0.05 拍，取 2 倍；协议错——固有时漏除 γ
     或几何丢 cosθ——致 ≥ 0.9 拍偏差，超容差 9 倍，必 FAIL）。
  V3 表观指纹（晶格色散，k₀=0.5 与 0.75，5 几何档含一般方向 [210]）：
     (a) 差分强判据：全档 |Δτ_num - Δτ_th| < 1e-3 拍（插值误差预算：拍间线性插值，
        序列曲率贡献 < 1e-4，取 10 倍）；
     (b) 一阶结构：k₀=0.5 档归一 q = F_num/F_th1 ∈ [0.95, 1.05] 跨全几何全 w
        （F_th1 = F1(w) - F1(0) 一阶指纹差分：F1(w) = L/(γ(1-w_∥-δ̄))
        - L/(γ(1-w_∥))，F1(0) = L/(1-δ̄) - L；δ̄ = 1-v_g,eff 谱平均口径，
        含横向带宽减速；残差源 = O(k⁴) 群速高阶与谱二阶矩，预算 < 0.05）。
  V4 反推读数与乘积分离：
     (a) 乘积结构：q 的档间漂移 |q(0.3)/q(0.15) - 1| < 0.05（交叉项 w²δ 受控）；
     (b) 表观比调制：R(w) = F_num([100]+)/F_num([111]) 对照解析 R_th（同 F1
        差分式之比），相对偏差 < 0.05；且 R(0.3) 对 R(0)=3.0（6:3:2）的偏离显著
        （|R-3|/3 > 0.3）。恒真面：几何项丢失（cosθ 恒 1）则 R 不随 w 变，FAIL。
  【协议稳定性审计】V3(b) 换单模一阶口径或 δ 相位口径（S₄/24）则 q 偏离 FAIL——
     绑定谱平均速度口径 δ̄（855 号 J4 相位/J3 速度口径分工的到达时刻版）。V2 换
     晶格色散则指纹偏差进入、容差失效——绑定线性色散对照。双口径互检写入过程记录。
  【轮次教训（归因记录）】一轮：解析对照用单模群速口径 vg_dir，球形波包横向带宽
  减速 ε ~ σ_k²/2 ≈ 0.014（方向无关；855 号第二轮同源教训的读数协议版）在长基线
  交点上放大为 ε·t_arr/(v_g-w_∥)，V2 残差 +0.08 至 +0.29 拍、V3a 偏差 0.38 拍全
  FAIL；线性色散档残差严格随交点时刻增长，确证伪影源在协议层而非色散层。改谱平均
  口径 vg_eff（晶格版 vg_spectral_mean、线性版 vg_spec_linear）后 V1/V2/V3a 残差
  降至 1e-5 拍级（线性色散下中心投影为谱平均的严格线性函数，V2 残差因此最小）。
  二轮：V3b/V4 仍 FAIL（q 从 0.15 到 -2.1 系统偏离），归因判据量构造漏静止基准——
  SR 静止到达时 τ_SR(0) = L（w=0 时 γ=1）误作 L/γ，F1(0) = L/(1-δ̄) - L 整项
  遗漏；基准配对补齐后 q 全档 1.0000、R 数值解析一致。两轮均为判据量口径问题，
  物理主式（表观到达 τ = L/[γ(v_g-w_∥)]）一轮即对。
冒烟检查：M1 γ 闭式（γ(0)=1、γ(0.3)=1.04828）；M2 投影交点自测（线性序列解析解
  10.9091）；M3 S₄ 表与解析（[210] 的 0.68）；M4 流式演化范数守恒 < 1e-12；
  M5 [210] 单模频率亏损归一 q ∈ [0.94, 1.06]（855 号 J4 口径，K3 一般方向前置）。
"""
import numpy as np
from two_layer_arrival_fingerprint import (
    N, OMEGA, KX, KY, KZ, DIRS, S4, wavepacket, evolve, vg_dir, single_mode_omega,
    mode_kvec, L_PROBE, vg_spectral_mean)

STEPS = 30
L_OBS = 12.0
WS = (0.02, 0.15, 0.3)
K0S = (0.5, 0.75)
UHAT = np.array([1.0, 0.0, 0.0])  # 观测者速度方向固定（现实探测：地球速度沿某轴）
GEO = {
    "[100]+": DIRS["[100]"],                        # cosθ = 1（同向飞离）
    "[110]":  DIRS["[110]"],                        # cosθ = 1/√2
    "[111]":  DIRS["[111]"],                        # cosθ = 1/√3
    "[100]-": -DIRS["[100]"],                       # cosθ = -1（迎向源）
    "[210]":  np.array([2.0, 1.0, 0.0]) / np.sqrt(5.0),  # 一般方向，cosθ = 2/√5
}
GEO_S4 = {"[100]+": 1.0, "[110]": 0.5, "[111]": 1.0 / 3.0,
          "[100]-": 1.0, "[210]": 17.0 / 25.0}
LIN_OMEGA = np.sqrt(KX**2 + KY**2 + KZ**2)

def gamma_of(w):
    return 1.0 / np.sqrt(1.0 - w * w)

def vg_spec_linear(psi0, nhat):
    """线性色散的谱平均群速：径向单位矢的 n̂ 投影加权（横向带宽减速的解析承载，
    零模取 k→0 极限 = 1）。一轮教训：单模口径解析式漏掉球形波包横向带宽减速
    ε ~ σ_k²/2 ≈ 0.014（方向无关），在长基线交点上放大为 ε·t_arr/(v_g-w_∥)，
    V2 残差 +0.08 至 +0.29 拍、V3a 偏差 0.38 拍，全部 FAIL；换谱平均口径后该
    减速进入解析。855 号第二轮同源教训（横向带宽淹没方向指纹）的读数协议版。"""
    w2 = np.abs(np.fft.fftn(psi0)) ** 2
    w2 /= w2.sum()
    kmag = np.sqrt(KX**2 + KY**2 + KZ**2)
    proj = (KX * nhat[0] + KY * nhat[1] + KZ * nhat[2]) / np.where(
        kmag > 1e-12, kmag, 1.0)
    return float((w2 * np.where(kmag > 1e-12, proj, 1.0)).sum())

def stream_series(k0, nhat, sigma=6.0, nsteps=STEPS, disp="lat"):
    """流式演化：只存中心投影序列与范数（内存 2 帧），波包层与 855 号同一初态。
    同时返回谱平均群速 vg_eff（解析对照量的速度口径）。"""
    psi = wavepacket(k0, nhat, sigma)
    omega = OMEGA if disp == "lat" else LIN_OMEGA
    vg_eff = (vg_spectral_mean(psi, nhat) if disp == "lat"
              else vg_spec_linear(psi, nhat))
    ph = np.exp(-1j * omega)
    pk = np.fft.fftn(psi)
    x = np.arange(N) - (N - 1) / 2
    P = nhat[0] * x[:, None, None] + nhat[1] * x[None, :, None] + nhat[2] * x[None, None, :]
    w0 = np.abs(psi) ** 2
    s_list = [float((w0 * P).sum() / w0.sum())]
    nrm = [float(np.linalg.norm(psi))]
    cur = psi
    for _ in range(nsteps):
        pk *= ph
        cur = np.fft.ifftn(pk)
        wgt = np.abs(cur) ** 2
        s_list.append(float((wgt * P).sum() / wgt.sum()))
        nrm.append(float(np.linalg.norm(cur)))
    return np.array(s_list), np.array(nrm), vg_eff

def obs_arrival(ser, L, wpar):
    """波包中心投影追上观测者投影 s_obs(t) = L + w_∥ t 的时刻（线性插值）。"""
    d = ser - (L + wpar * np.arange(len(ser)))
    for i in range(len(d) - 1):
        if d[i] < 0.0 <= d[i + 1]:
            return i + (-d[i]) / (d[i + 1] - d[i])
    return float("nan")

def tau_exact(L, w, wpar, vg):
    return L / (gamma_of(w) * (vg - wpar))

def smoke():
    assert abs(gamma_of(0.0) - 1.0) < 1e-14
    assert abs(gamma_of(0.3) - 1.0482848367219213) < 1e-12, "M1 γ 闭式失败"
    t = obs_arrival(0.9 * np.arange(30), 12.0, -0.2)
    assert abs(t - 12.0 / 1.1) < 1e-10, "M2 交点自测失败: %r" % t
    s210 = float(np.sum((np.array([2.0, 1.0, 0.0]) / np.sqrt(5.0)) ** 4))
    assert abs(s210 - GEO_S4["[210]"]) < 1e-14 and abs(GEO_S4["[210]"] - 0.68) < 1e-14, "M3 S₄ 失败"
    _, nrm, _ = stream_series(0.75, GEO["[100]+"], nsteps=6)
    assert max(abs(nrm - 1.0)) < 1e-12, "M4 范数失败: %r" % max(abs(nrm - 1.0))
    kv = mode_kvec((4, 2, 0))
    kstar = float(np.linalg.norm(kv))
    w_num = single_mode_omega(kv)
    q = (1.0 - w_num / kstar) / (kstar**2 * GEO_S4["[210]"] / 24.0)
    assert 0.94 <= q <= 1.06, "M5 [210] 单模归一越带: %r" % q
    print("[冒烟] M1-M5 全过；[210] 单模 q = %.4f（三晶向带内）" % q)
    return q

def main():
    q210 = smoke()
    series = {}   # (geo, k0, dispersion) -> (s_arr, vg_eff)
    normmax = 0.0
    for gname, nhat in GEO.items():
        for k0 in K0S:
            s, nrm, vge = stream_series(k0, nhat)
            series[(gname, k0, "lat")] = (s, vge)
            normmax = max(normmax, float(max(abs(nrm - 1.0))))
        s, nrm, vge = stream_series(0.75, nhat, disp="lin")
        series[(gname, 0.75, "lin")] = (s, vge)
        normmax = max(normmax, float(max(abs(nrm - 1.0))))
    print("[演化] 14 次流式演化完成；最大范数偏差 %.2e" % normmax)

    rows = []
    for gname, nhat in GEO.items():
        cth = float(np.dot(UHAT, nhat))
        for k0 in K0S:
            ser, vge = series[(gname, k0, "lat")]
            t0 = obs_arrival(ser, L_OBS, 0.0)
            dbar = 1.0 - vge  # 谱平均口径的群速亏损（含横向带宽减速）
            for w in WS:
                wpar = w * cth
                t_arr = obs_arrival(ser, L_OBS, wpar)
                tau = t_arr / gamma_of(w)
                dtau_num = tau - t0
                dtau_th = tau_exact(L_OBS, w, wpar, vge) - L_OBS / vge
                f_th1 = (L_OBS / gamma_of(w)) * (
                    1.0 / (1.0 - wpar - dbar) - 1.0 / (1.0 - wpar)) \
                    - L_OBS / (1.0 - dbar) + L_OBS
                # 一阶指纹差分 F1(w) - F1(0)：F1(w) = L/(γ(1-w_∥-δ̄)) - L/(γ(1-w_∥))，
                # F1(0) = L/(1-δ̄) - L。基准项遗漏曾致 q 系统偏离（二轮归因）。
                sr_diff = L_OBS / (gamma_of(w) * (1.0 - wpar)) - L_OBS
                # SR 差分基准 τ_SR(0) = L（w=0 时 γ=1），误写 L/γ 曾致同源偏离
                f_num = dtau_num - sr_diff
                q = f_num / f_th1 if abs(f_th1) > 1e-12 else float("nan")
                rows.append(dict(geo=gname, k0=k0, w=w, cth=cth, t0=t0,
                                 tarr=t_arr, tau=tau, dnum=dtau_num,
                                 dth=dtau_th, fnum=f_num, fth1=f_th1, q=q,
                                 vge=vge, dbar=dbar))
        # V2：线性色散档（SR 光子）
        ser, vge_lin = series[(gname, 0.75, "lin")]
        t0 = obs_arrival(ser, L_OBS, 0.0)
        for w in (0.15, 0.3):
            wpar = w * cth
            t_arr = obs_arrival(ser, L_OBS, wpar)
            tau = t_arr / gamma_of(w)
            sr = L_OBS / (gamma_of(w) * (vge_lin - wpar))
            rows.append(dict(geo=gname, k0=0.75, w=w, cth=cth, t0=t0,
                             tarr=t_arr, tau=tau, sr_res=tau - sr, sr=sr,
                             vge=vge_lin))

    # ---- 判据汇总 ----
    V = {}
    dv1 = [abs(r["dnum"] - r["dth"]) for r in rows
           if r["w"] == 0.02 and r["k0"] == 0.75]
    V["V1"] = max(dv1) < 1e-3
    sr_res = [abs(r["sr_res"]) for r in rows if "sr_res" in r]
    V["V2"] = max(sr_res) < 0.1
    dva = [abs(r["dnum"] - r["dth"]) for r in rows
           if "dnum" in r and r["w"] > 0.02]
    V["V3a"] = max(dva) < 1e-3
    qb = [r["q"] for r in rows if r["k0"] == 0.5 and r["w"] > 0.02
          and np.isfinite(r["q"])]
    V["V3b"] = all(0.95 <= q <= 1.05 for q in qb)
    q15 = [r["q"] for r in rows if r["k0"] == 0.5 and r["w"] == 0.15]
    q30 = [r["q"] for r in rows if r["k0"] == 0.5 and r["w"] == 0.3]
    drift = abs(np.mean(q30) / np.mean(q15) - 1.0)
    V["V4a"] = drift < 0.05
    f100 = {r["w"]: r["fnum"] for r in rows
            if "fnum" in r and r["geo"] == "[100]+" and r["k0"] == 0.75}
    f111 = {r["w"]: r["fnum"] for r in rows
            if "fnum" in r and r["geo"] == "[111]" and r["k0"] == 0.75}
    rnum = {w: f100[w] / f111[w] for w in (0.15, 0.3)}
    rth = {}
    dbar100 = [r["dbar"] for r in rows
               if "dbar" in r and r["geo"] == "[100]+" and r["k0"] == 0.75][0]
    dbar111 = [r["dbar"] for r in rows
               if "dbar" in r and r["geo"] == "[111]" and r["k0"] == 0.75][0]
    for w in (0.15, 0.3):
        g = gamma_of(w)
        a = L_OBS / g * (1.0 / (1.0 - w - dbar100) - 1.0 / (1.0 - w)) \
            - L_OBS / (1.0 - dbar100) + L_OBS
        b = L_OBS / g * (1.0 / (1.0 - w / np.sqrt(3.0) - dbar111)
                         - 1.0 / (1.0 - w / np.sqrt(3.0))) \
            - L_OBS / (1.0 - dbar111) + L_OBS
        rth[w] = a / b
    rok = all(abs(rnum[w] / rth[w] - 1.0) < 0.05 for w in (0.15, 0.3))
    sig = abs(rnum[0.3] - 3.0) / 3.0 > 0.3
    V["V4b"] = rok and sig

    print("\n==== 判据表（第 892 号）====")
    print("V1 w=0.02 差分最大偏差 %.2e 拍（阈值 1e-3）-> %s" % (max(dv1), "PASS" if V["V1"] else "FAIL"))
    print("V2 线性色散 SR 残差最大 %.2e 拍（阈值 0.1）-> %s" % (max(sr_res), "PASS" if V["V2"] else "FAIL"))
    print("V3a 差分强判据最大偏差 %.2e 拍（阈值 1e-3，全档）-> %s" % (max(dva), "PASS" if V["V3a"] else "FAIL"))
    print("V3b 一阶归一 q（k0=0.5）: %s -> %s" % (
        {("%.2f/%s" % (r["w"], r["geo"])): "%.4f" % r["q"] for r in rows
         if r["k0"] == 0.5 and r["w"] > 0.02}, "PASS" if V["V3b"] else "FAIL"))
    print("V4a q 档间漂移 %.4f（阈值 0.05）-> %s" % (drift, "PASS" if V["V4a"] else "FAIL"))
    print("V4b 表观比 R: 数值 %s vs 解析 %s（基线 R(0)=3.0）-> %s" % (
        {w: "%.3f" % rnum[w] for w in (0.15, 0.3)},
        {w: "%.3f" % rth[w] for w in (0.15, 0.3)}, "PASS" if V["V4b"] else "FAIL"))

    print("\n详细读数（晶格色散档）：")
    for r in rows:
        if "dnum" in r:
            print("  %s k0=%.2f w=%.2f cosθ=%.3f: t0=%.4f t_arr=%.4f "
                  "Δτ_num=%+.5f Δτ_th=%+.5f q=%s" % (
                      r["geo"], r["k0"], r["w"], r["cth"], r["t0"], r["tarr"],
                      r["dnum"], r["dth"], ("%.4f" % r["q"]) if np.isfinite(r["q"]) else "n/a"))
    print("线性色散档（V2）：")
    for r in rows:
        if "sr_res" in r:
            print("  %s w=%.2f: τ=%.4f SR=%.4f 残差=%+.5f" % (
                r["geo"], r["w"], r["tau"], r["sr"], r["sr_res"]))

    # ---- 出图（三面板）----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    ax = axes[0]
    wgrid = np.linspace(0.0, 0.32, 60)
    for gname in ("[100]+", "[110]", "[111]", "[100]-"):
        cth = float(np.dot(UHAT, GEO[gname]))
        vgk = vg_dir(0.75, GEO[gname])
        pts = [(r["w"], r["tau"]) for r in rows if r["geo"] == gname and r["k0"] == 0.75]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "o", label=gname)
        ax.plot(wgrid, [L_OBS / (gamma_of(w) * (vgk - w * cth)) for w in wgrid],
                "--", lw=0.8, color="gray")
    ax.set_xlabel("观测者速度 $w$（$c$ 单位）")
    ax.set_ylabel("表观到达时 $\\tau_{arr}$（拍）")
    ax.set_title("(a) 表观到达时随速度：数值点 + 解析线（$k_0$=0.75）")
    ax.legend(fontsize=8)
    ax = axes[1]
    marks = {"[100]+": "o", "[110]": "s", "[111]": "^", "[100]-": "v", "[210]": "D"}
    for gname in GEO:
        pts = [(r["w"], r["q"]) for r in rows
               if r["geo"] == gname and r["k0"] == 0.5 and r["w"] > 0.02]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marks[gname] + "-",
                label=gname)
    ax.axhspan(0.95, 1.05, color="0.85", zorder=0)
    ax.set_xlabel("观测者速度 $w$")
    ax.set_ylabel("归一指纹 $q$")
    ax.set_title("(b) 一阶结构跨档一致（$k_0$=0.5，灰带=容差）")
    ax.legend(fontsize=8)
    ax = axes[2]
    ws_ = sorted(rnum)
    ax.plot([0.0] + ws_, [3.0] + [rnum[w] for w in ws_], "o-", label="数值 $R(w)$")
    wgrid2 = np.linspace(0.01, 0.32, 60)
    def rth_of(w):
        g = gamma_of(w)
        a = L_OBS / g * (1.0 / (1.0 - w - dbar100) - 1.0 / (1.0 - w)) \
            - L_OBS / (1.0 - dbar100) + L_OBS
        b = L_OBS / g * (1.0 / (1.0 - w / np.sqrt(3.0) - dbar111)
                         - 1.0 / (1.0 - w / np.sqrt(3.0))) \
            - L_OBS / (1.0 - dbar111) + L_OBS
        return a / b if abs(b) > 1e-12 else float("nan")
    ax.plot(wgrid2, [rth_of(w) for w in wgrid2], "--", lw=0.8, color="gray",
            label="解析 $R_{th}(w)$")
    ax.axhline(3.0, color="k", lw=0.6, ls=":")
    ax.set_xlabel("观测者速度 $w$")
    ax.set_ylabel("表观指纹比 $R=[100]+/[111]$")
    ax.set_title("(c) 绝对运动读数：$R$ 偏离 6:3:2 基线（虚线=3.0）")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig("images/observer_response_arrival_892.png", dpi=150)
    print("[图] images/observer_response_arrival_892.png 已生成")
    np.save("_tools/_r892_summary.npy", np.array([V, rows], dtype=object),
            allow_pickle=True)

if __name__ == "__main__":
    main()
