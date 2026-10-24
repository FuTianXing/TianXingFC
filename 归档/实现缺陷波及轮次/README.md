# 实现缺陷波及轮次（归档）

**归档日期**：2026-10-24
**归档依据**：第 808 号轮定位到三处装置级实现缺陷，第 812 号轮在订正后的装置上测得动源档 16/16 全通过。本目录收存读数受这两轮波及、或读数已被这两轮作废的轮次产物。
**处置方式**：只读保存，内容未改一字。`git log --follow <路径>` 可查完整历史，`验证脚本/README.md` 的对应条目保留并标注归档位置。

## 三处装置级实现缺陷（第 808 号定位）

1. **3D 侧 Christoffel 求导下标错位**：`D[(i,j,k)] = d1_keep(gam[i,j], k, eps)` 的键语义与 `D[(mu,nu,sig)]` 的使用不一致，导致求导沿错轴进行。
2. **4D 侧 Ricci 标量收缩式漏指标**：`R = Ric00 + ...` 的对角和写法，正确式应按逆度规全收缩 `R = g^{mu nu} R_{mu nu}`。
3. **4D 侧 `R_{mu nu}` 的 a2 分项反号**：`a1 - a2` 应为 `a1 + a2`。

缺陷 1 使三维里奇张量整体错，缺陷 2 与 3 使四维侧标量与里奇张量错。三者叠加使第 762 至 804 号多轮读到的「3+1 侧与 4D 直接构造之差」成为伪影。

## 第 808 号轮总注（受三处装置级实现缺陷波及的脚本，2026-10-24 自验证脚本 README 迁入）

第 808 号轮定位到三处装置级实现缺陷（① 3D 侧 Christoffel 求导下标错位，标准式应为 $\partial_\sigma\Gamma^\lambda{}_{\mu\nu}$ 的下标序；② 4D 侧 Ricci 标量收缩式漏指标，正确式按逆度规全收缩；③ 4D 侧 $R_{\mu\nu}$ 的 a2 分项反号）。库内含这三处指纹的脚本约 40 个（核心 9 个：3plus1_rebuild_moving、g0i_adm、gij_adm_terms、gij_source_localization、gij_gconst_localization、gij_proportionality、moving_shift_3plus1、relations_itemwise，以及 g1b 系列约 22 个）。**这些脚本的历史读数一律视为待复核**，重跑前须先订正上述三处；第 808 号与第 812 号脚本内的 buggy 分支属有意保留，用作恒真检验，不在此列。

## 本目录收录的轮次

| 轮号 | 脚本 | 注记 | 处置 |
| --- | --- | --- | --- |
| 777 | `3plus1_rebuild_moving.py` | 库内登记的 3+1 关系式的独立检验与符号订正 | 读数作废，符号订正改读 |
| 780 | `ricci3d_spherical_check.py` | 三维里奇张量的 x 分量疑点的排除 | 读数作废 |
| 781 | `moving_shift_3plus1.py` | 动源档 d_0 项的正确形式与差额的归零核对 | 读数作废，「结构性信息缺失」诊断作废 |
| 784 | `relations_itemwise.py` | 三条 3+1 关系的逐条核对 | 读数作废 |
| 788 | `g0i_adm.py` | G_0i 侧的 ADM 关系式的正确形式 | 读数作废 |
| 792 | `gij_adm_terms.py` | G_ij 侧的完整 ADM 分解的逐项定位 | 读数作废 |
| 793 | `r3_compatibility.py` | R3 的数值相容性的闭合 | 核心结论已由第 794 号撤回，随本目录归档 |
| 794 | `gamma_forms.py` | 三种 gamma 形式的 R3 对照 | 读数作废 |
| 801 | `gij_source_localization.py` | G_ij 侧差额的来源定位 | 定量读数整轮撤回 |
| 803 | `gij_gconst_localization.py` | N 常数构型上残余差额的来源 | 定量读数整轮撤回 |
| 804 | `gij_proportionality.py` | 差额与 gamma 径向曲率严格正比 | 定量读数整轮撤回，比例约 2.4 是缺陷指纹 |

对应的通俗版注记一并收存于本目录，文件名带「通俗版」三字。

## 未归档的相关轮次

第 773、776 号（动源构型差额随 v 线性增长、差额不属任何单项）读数同样受缺陷波及，但其注记内的部分方法论结论（判据量须相对被解释的量来度量、细分十项的排除思路）仍成立，且第 776 号抓到的「重建式 d_0 项写错」指向与第 808 号缺陷 3 同源，故留作诊断线索，未移入本目录。

第 762、765、767、770 号读数取自另一套装置（一维径向算子），不含上述三处指纹，其结论（差额归零、不依赖球对称）仍成立，未归档。

**第 802 号已撤出本目录**（2026-10-24 作者裁定）。该轮脚本不含三处缺陷的任何指纹：既无 `def ricci_3d` 与 `def gam_christoffel`，也无 `D[(i,j,k)] = d1_keep` 与 `R = Ric00 + ...` 与 `a1 - a2`，其函数表为壁张力闭式（`_wall_energy`、`sigma_1d`、`sigma_continuous`、`sigma_two_cell_harmonic`、`sigma_two_cell_fourth`）、环的锚核弛豫（`ring_phase`、`anchor`、`solve_R`、`curve`）与写入布居（`split_step`、`delta_bar_read`），与 3+1 分解、Ricci 张量无交集。第 808 号注记的波及面原始清单（11 个含 `def ricci_3d` 或 `def gam_christoffel` 的脚本加 7 个含 4D 标量收缩式的脚本）**本不含 802**。原归因「与本线同源」失于笼统，现撤回。脚本与正式注记归位 `验证脚本/`，通俗版注记归位 `内部草稿/`。

## 未归档而仍含缺陷指纹的脚本

三个脚本仍留在 `验证脚本/` 且含三处指纹。
未归档：`device_convention_audit.py`（第 795 号，README 条目行为 2026-10-24 补登的 795b 行）、`p808_device_defects_and_convention.py`（第 808 号）与 `p812_adm_selfconsistency_and_shift_terms.py`（第 812 号）。后两者的 buggy 分支属有意保留，用作恒真检验。
第 812 号脚本的 `gam_christoffel` 第 200 行 docstring 明写 mode 取 fixed 或 buggy。
第 795 号那轮的读数（784 与 792 号装置同构）是逐行核对与逐位比较得到的。
它不依赖带缺陷的求值路径，故保留。

## 权威结论

订正后的装置上：静场档 3+1 侧与 4D 侧逐位相容（`G_ij` 侧残余 5.551e-17）；动源档三口径残余中 ADM lapse 档最小，shift 项随 gamma 梯度线性增长（对数斜率 1.0669 与 1.0412）。见第 812 号注记与通俗版。
