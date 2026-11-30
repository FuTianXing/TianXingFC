# 注记-一般N关联指纹的形式证明：Walsh展开与四类普适指纹（第1985号）

| 元数据 | |
|---|---|
| 日期 | 2026-11-30 09:00:00 |
| 脚本 | 无（纯纸笔证明轮，判据级演示见第 1983 号） |
| 判据 | 引理 1 至 2、定理 1、推论 1 至 2（形式证明，非数值判据） |
| 可逆性等级 | 定理级（在模型假设内为形式证明；不依赖采样与容差） |
| 关联 | [[注记-N体关联指纹矩阵：判别签名范式推广到一般N（判据N1至N5，第1983号）]]（本次证明的对象）、[[换基关联相位：自旋与多体叠加的场侧签名]]（正稿 §5.2「形式证明待办」的闭合） |

## 一、要证什么

第 1983 号用 N=4 演示四类关联指纹，并跨 N=2/3/4 回代一致，但注明「属判据级演示 + 归纳推广，不是形式证明」。本轮补上形式证明：在 Rademacher 系综模型内，对**任意** $N\geq3$ 证明四类构造的指纹向量普适且两两不同。

## 二、设置与记号

设 $\zeta_1,\ldots,\zeta_N$ 为独立 Rademacher 变量，$\mathbb{E}[\zeta_i]=\varepsilon_i$（无偏时 $\varepsilon_i=0$，有偏时 $\varepsilon_i=\varepsilon\in(0,1)$）。对子集 $S\subseteq\{1,\ldots,N\}$ 记 Walsh 字符 $\chi_S=\prod_{i\in S}\zeta_i$，$\chi_\varnothing=1$。关联读数 $A_i=a_i\xi_i$（$a_i>0$ 为幅度常数，$\xi_i$ 为构造变量）。$k$ 体关联指 $\mathbb{E}[\chi_S]$，$|S|=k\geq2$。

**定义（指纹向量）**：对一组构造 $\{\xi_i\}$，其指纹向量为 $\mathbf{n}=(n_2,\ldots,n_N)$，其中 $n_k=\#\{S:|S|=k,\ \mathbb{E}[\chi_S]\neq0\}$，即在 $k$ 体层关联非零的子集个数。

## 三、引理

**引理 1（Walsh 系数的可乘性）**：$\mathbb{E}[\chi_S]=\prod_{i\in S}\varepsilon_i$。
证明：独立性给出 $\mathbb{E}[\prod_{i\in S}\zeta_i]=\prod_{i\in S}\mathbb{E}[\zeta_i]=\prod_{i\in S}\varepsilon_i$。$\square$

**引理 2（无偏零化）**：若 $\varepsilon_i=0$ 对某 $i\in S$，则 $\mathbb{E}[\chi_S]=0$。
证明：直接由引理 1。$\square$

## 四、四类构造的普适指纹（定理 1）

**定理 1**：在模型设置内，对任意 $N\geq3$，下列四类构造的指纹向量为：

1. **乘积态** $\xi_i=\zeta_i$（全部无偏独立）：$\mathbf{n}_{\rm prod}=(0,\ldots,0)$。
2. **单对纠缠** $\xi_1=\xi_2=\zeta_1$（无偏），$\xi_i=\zeta_i\ (i\geq3)$：$\mathbf{n}_{\rm pair}=(1,0,\ldots,0)$。
3. **GHZ 态** $\xi_i=\zeta_i\ (i<N)$，$\xi_N=\cos\varphi\prod_{i=1}^{N-1}\zeta_i+\sin\varphi\,\zeta_N$（全部无偏，$\cos\varphi\neq0$）：$\mathbf{n}_{\rm GHZ}=(0,\ldots,0,1)$。
4. **W 态** $\xi_i=\zeta_i$（全部有偏 $\varepsilon\in(0,1)$）：$\mathbf{n}_{\rm W}=(C(N,2),C(N,3),\ldots,C(N,N))$。

**证明**：

(1) 乘积态：对 $|S|=k\geq2$，$\mathbb{E}[\prod_{i\in S}\xi_i]=\prod_{i\in S}\varepsilon_i=0$（全部无偏），故每个 $k$ 层无子集非零，$n_k=0$。

(2) 单对纠缠：子集 $\{1,2\}$ 给出 $\mathbb{E}[\xi_1\xi_2]=\mathbb{E}[\zeta_1^2]=1\neq0$——注意这里 $\zeta_1$ 出现两次，引理 1 的「不同下标独立」不直接适用，但 $\mathbb{E}[\zeta_1^2]=1$ 恒成立。其余任一 $|S|\geq2$ 子集若含 $i\geq3$ 的 $\zeta_i$ 一次方（无偏）则期望为零；若 $S=\{1,2\}$ 之外的纯前两格子集不存在（仅两格），故只有 $\{1,2\}$ 非零。$n_2=1$，$n_k=0\ (k\geq3)$。

(3) GHZ 态：先看 $|S|=k<N$。若 $N\notin S$，则 $\prod_{i\in S}\xi_i=\prod_{i\in S}\zeta_i$，各 $\zeta_i$ 无偏且各出现一次，期望为零。若 $N\in S$，展开 $\xi_N$：$\prod_{i\in S,i<N}\zeta_i\cdot(\cos\varphi\prod_{j<N}\zeta_j+\sin\varphi\zeta_N)$。第一项中凡 $j\in S\setminus\{N\}$ 者以 $\zeta_j^2=1$ 消去，但 $j\notin S$ 的 $j<N$ 者仍以一次方出现（因 $S$ 是 $\{1,\ldots,N\}$ 的真子集，$S\setminus\{N\}\neq\{1,\ldots,N-1\}$，故存在未配对的 $j$），期望为零；第二项含 $\zeta_N$ 一次方（无偏），期望为零。故 $n_k=0\ (k<N)$。再看 $|S|=N$（全体）：$\prod_{i=1}^{N}\xi_i=\prod_{i<N}\zeta_i\cdot(\cos\varphi\prod_{j<N}\zeta_j+\sin\varphi\zeta_N)=\cos\varphi+\sin\varphi\prod_{i=1}^{N}\zeta_i$，取期望得 $\cos\varphi\neq0$，故 $n_N=1$。

(4) W 态：全部有偏且同 $\varepsilon$，引理 1 给出 $\mathbb{E}[\chi_S]=\varepsilon^{|S|}\neq0$ 对**任意**非空 $S$。$k$ 体层有 $C(N,k)$ 个子集，全部非零，故 $n_k=C(N,k)$。$\square$

**推论 1（指纹互异）**：四个向量 $(0,\ldots,0)$、$(1,0,\ldots,0)$、$(0,\ldots,0,1)$、$(C(N,2),\ldots,C(N,N))$ 两两不同（$N\geq3$ 时 $C(N,2)\geq3>1$，且前两者与后两者在末位或首位分岔）。判别矩阵在期望层成立。

**推论 2（相位定位）**：GHZ 态的 N 体关联为 $\cos\varphi$（证明见 (3) 末式），相位依赖只出现在最高阶；W 态的各阶关联为 $\varepsilon^{k}$，强度随阶数指数衰减但无相位依赖（有偏参数固定时）——两类的签名居所由指纹向量与相位依赖进一步区分。

## 五、边界声明

- **定理的强度**：形式证明在 Rademacher 系综**模型内**成立——它证明的是「这些构造的关联期望具有普适指纹」，不是「任何物理纠缠态都必须满足此分类」。
- **与数值判据的关系**：第 1983 号的判据在有限样本上以 $5\sigma$ 判定非零；本定理给的是期望层的解析值。有限样本下 $\varepsilon^k$ 随 $k$ 衰减会压低高阶层信噪比（第 1983 号标度档经验），属统计实践问题，不伤定理。
- **量子态层**：Walsh 系数对应经典统计关联，不是量子密度矩阵的纠缠度量；量子 W/GHZ 不等式的违反不在本证明射程。

## 六、结论

四类关联指纹的普适性由 Walsh 字符的期望结构（引理 1 至 2）严格给出，对任意 $N\geq3$ 成立：乘积全零、单对仅 2 体 1 个、GHZ 仅 N 体 1 个、W 全阶 $C(N,k)$。第 1983 号的 N=4 演示与跨 N 回代是这个定理的实例核对。正稿 §5.2「形式证明待办」由此闭合，定理级结论可转正。

## 七、下一步

- 把定理 1 写入正稿 §5.4 作为形式支撑，更新 §5.2 射程。
- 判别矩阵的逆问题：给定任意指纹向量，构造对应系综（Walsh 系数反演）。
