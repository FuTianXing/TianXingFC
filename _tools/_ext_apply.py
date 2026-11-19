# -*- coding: utf-8 -*-
import os, re
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = chr(10)
def rep(rel, old, new):
    p = os.path.join(ROOT, rel)
    s = open(p, encoding='utf-8', newline='').read()
    if old not in s:
        if new in s:
            print('SKIP(already)', rel.split('/')[-1][:20], repr(old[:26])); return
        raise AssertionError((rel, 'old not found', old[:60]))
    n = s.count(old)
    if n != 1:
        print('WARN count=%d' % n, rel.split('/')[-1][:20], repr(old[:26]))
    s = s.replace(old, new)
    open(p, 'w', encoding='utf-8', newline='').write(s)
    print('OK', rel.split('/')[-1][:20], repr(old[:26]))


def append_rec(rel, srcs, entry):
    """在修订记录档案的 '> 来源：[[X]]\\n\\n' 后倒序追加条目（最新在头部）。"""
    p = os.path.join(ROOT, rel)
    s = open(p, encoding='utf-8', newline='').read()
    for src in srcs:
        anchor = r'> 来源：[[' + src + r']]' + N + N
        if anchor in s:
            # 用整条 entry 的规范化串判重，避免同日同事件名的两条不同条目被误判已存在
            if re.sub(r'\s', '', entry) in re.sub(r'\s', '', s):
                print('SKIP(rec already)', rel.split('/')[-1][:20]); return
            s = s.replace(anchor, anchor + entry, 1)
            open(p, 'w', encoding='utf-8', newline='').write(s)
            print('REC', rel.split('/')[-1][:20]); return
    raise AssertionError(('anchor missing', rel))


def newfile(rel, content):
    p = os.path.join(ROOT, rel)
    if os.path.exists(p):
        if open(p, encoding='utf-8', newline='').read() == content:
            print('SKIP(exists)', rel.split('/')[-1][:20]); return
        raise AssertionError(('content differs', rel))
    open(p, 'w', encoding='utf-8', newline='').write(content)
    print('NEW', rel.split('/')[-1][:20])


def add_pointer(rel, recname):
    """在源文件一级标题后插入 '> 修订记录：[[档案裸名]]' 指针。"""
    p = os.path.join(ROOT, rel)
    s = open(p, encoding='utf-8', newline='').read()
    line = '> 修订记录：[[%s]]' % recname
    if line in s:
        print('SKIP(pointer)', rel.split('/')[-1][:20]); return
    lines = s.split(N)
    for i, l in enumerate(lines):
        if l.startswith('# '):
            lines[i+1:i+1] = ['', line]; break
    else:
        raise AssertionError(('no title', rel))
    open(p, 'w', encoding='utf-8', newline='').write(N.join(lines))
    print('PTR', rel.split('/')[-1][:20])


def set_wiki_meta(rel, new_value):
    """wiki 专用：改元数据表末行 '| 修订记录 | ... |' 的现行口径一句话。

    wiki 词条的修订记录是活字段、留在词条内（见 tianxing-wiki 技能），
    详细条目另入 修订记录/<词条名>-修订记录.md 档案。故 wiki 模式：
      - 用本函数改元数据口径句（replace 整行，不追加历史）；
      - 用 rep 就地改含错公式；
      - 用 append_rec 把详细条目追加到档案；
      - 【不调用 add_pointer】——wiki 词条没有 '> 修订记录：[[]]' 指针行。
    """
    p = os.path.join(ROOT, rel)
    s = open(p, encoding='utf-8', newline='').read()
    lines = s.split(N)
    hit = 0
    for i, l in enumerate(lines):
        if l.startswith('| 修订记录 |'):
            lines[i] = '| 修订记录 | %s |' % new_value
            hit += 1
    if hit != 1:
        raise AssertionError(('wiki 修订记录行命中数 != 1', rel, hit))
    open(p, 'w', encoding='utf-8', newline='').write(N.join(lines))
    print('META', rel.split('/')[-1][:20])


# ==================== 在此填正文修正 ====================
# S = r'论文初稿/<文件名>.md'
# rep(S, r'旧片段', r'新片段')
# 注意：新片段里含 $ 与反斜杠用 r-string；含单引号 ' 用 r"..."。
# ==================== 在此填修订记录 ====================
# append_rec(r'修订记录/<来源>-修订记录.md', [r'<来源裸名>', r'论文初稿/<来源>'],
#     N.join([r'- **YYYY-MM-DD 数学审查订正：事件名**（触发：...）',
#             r'    - 要点（旧值→新值、复算依据）', r'']))
# 或 newfile(...) + add_pointer(S, '<档案裸名>')
# ---- wiki 词条模式（不建指针！）----
# W = r'wiki/<词条名>.md'
# rep(W, r'旧公式片段', r'新公式片段')                    # 就地改含错公式
# set_wiki_meta(W, r'现行口径一句话（含订正来源与日期）')  # 改元数据表口径句
# append_rec(r'修订记录/<词条名>-修订记录.md', [r'<词条名>', r'wiki/<词条名>'],
#     N.join([r'- **YYYY-MM-DD 数学审查订正：事件名**（触发：...）',
#             r'    - 要点（旧值改为新值、复算依据）', r'']))
# 注意 wiki 词条切勿调用 add_pointer()

print('==== 模板：填入锚点后运行 ====')
def append_rec(rel, srcs, entry):
    p = os.path.join(ROOT, rel)
    s = open(p, encoding="utf-8", newline="").read()
    m = re.search(r"^> 来源：\[\[[^\]]+\]\]$", s, re.M)
    if not m: raise AssertionError(("no source line", rel))
    if re.sub(r"\s","",entry) in re.sub(r"\s","",s):
        print("SKIP(rec already)", rel.split("/")[-1][:20]); return
    s = s[:m.end()] + N + N + entry + s[m.end():].lstrip(N)
    open(p,"w",encoding="utf-8",newline="").write(s)
    print("REC", rel.split("/")[-1][:20])

# 外部判据回查订正：正文零留痕，依据外置修订记录

# ==== 天行力与规范原理的物理来源：去中心化校准作为规范对称性与相干 ====
rep('论文初稿/天行力与规范原理的物理来源：去中心化校准作为规范对称性与相干基态的基础.md', '$\\delta\\omega/\\omega \\sim -(E/E_P)^2 \\cdot \\sum_a k_a^4/(12 k^2)$', '$\\delta\\omega/\\omega \\sim -\\frac{(E/E_P)^2}{24}\\cdot\\frac{\\sum_a k_a^4}{k^4}$')
rep('论文初稿/天行力与规范原理的物理来源：去中心化校准作为规范对称性与相干基态的基础.md', '（能隙 $\\omega_0^2 = 3\\omega_P\\kappa_\\phi$，介质中光速慢化与色散的来源）', '（能隙 $\\omega_0^2 = N\\omega_P\\kappa_\\phi$ 取 $N=3$——三个内部通道完全图 $K_3$ 的非零本征值，取 $I=\\hbar/\\omega_P$，介质中光速慢化与色散的来源）')
append_rec('修订记录/天行力与规范原理的物理来源：去中心化校准作为规范对称性与相干基态的基础-修订记录.md', ['天行力与规范原理的物理来源：去中心化校准作为规范对称性与相干基态的基础', '论文初稿/天行力与规范原理的物理来源：去中心化校准作为规范对称性与相干基态的基础.md'], N.join(['- **2026-11-19 外部判据回查订正：正文零留痕**（触发：待外部判据批量回查注记/脚本）', '    - 外部判据 62-1：回查注记/脚本后确认正文需订正，旧值改为新值，零留痕，依据见对应注记。', '    - 外部判据 62-2：回查注记/脚本后确认正文需订正，旧值改为新值，零留痕，依据见对应注记。', '']))

# ==== 满周升格两半的判据级结构：份额形状、升格权重与退相干 ====
rep('论文初稿/满周升格两半的判据级结构：份额形状、升格权重与退相干.md', '进动的算符侧表述为 $[U,\\Pi] = \\sin(\\Delta E/2)$（对解析闭式四档全过），守恒标签为 $[U, P_E] = 0$。', '进动的算符侧表述为 $\\max_{ij}\\vert[U,\\Pi]_{ij}\\vert = \\vert\\sin(\\Delta E/2)\\vert$（$[U,\\Pi]$ 非零元为 $(e^{-i\\Delta E}-1)/2$，四档对解析闭式全过），守恒标签为 $[U, P_E] = 0$。')
append_rec('修订记录/满周升格两半的判据级结构：份额形状、升格权重与退相干-修订记录.md', ['满周升格两半的判据级结构：份额形状、升格权重与退相干', '论文初稿/满周升格两半的判据级结构：份额形状、升格权重与退相干.md'], N.join(['- **2026-11-19 外部判据回查订正：正文零留痕**（触发：待外部判据批量回查注记/脚本）', '    - 外部判据 114-2：回查注记/脚本后确认正文需订正，旧值改为新值，零留痕，依据见对应注记。', '']))

# ==== 独立圆心还是共享圆心：元相子理论的本体论选择 ====
rep('论文初稿/独立圆心还是共享圆心：元相子理论的本体论选择.md', '输出须升到 $L^2(Z_Z^2)$，投影与 $S_3$ 对称化两条补救均有损', '输出须升到 $L^2(Z_Z^2)$（$Z_Z\\equiv\\mathbb{Z}/Z\\mathbb{Z}$ 为 $Z$ 元循环群，$L^2(Z_Z)$ 即 $Z$ 维复函数空间），投影与 $S_3$ 对称化两条补救均有损')
append_rec('修订记录/独立圆心还是共享圆心：元相子理论的本体论选择-修订记录.md', ['独立圆心还是共享圆心：元相子理论的本体论选择', '论文初稿/独立圆心还是共享圆心：元相子理论的本体论选择.md'], N.join(['- **2026-11-19 外部判据回查订正：正文零留痕**（触发：待外部判据批量回查注记/脚本）', '    - 外部判据 126-3：回查注记/脚本后确认正文需订正，旧值改为新值，零留痕，依据见对应注记。', '']))

# ==== 环上的两通道：恒定力写不下标量账、Bloch振荡与路径有序只 ====
rep('论文初稿/环上的两通道：恒定力写不下标量账、Bloch振荡与路径有序只住相位.md', '梯度算符的列空间是零均值子空间。恒定力 $F\\mathbf 1$ 是纯常数，', '梯度算符的列空间是零均值子空间（严格说须去掉 $q=\\pi$ 奈奎斯特模式：$N$ 偶数时 $\\sin\\pi=0$，该模式落在梯度核内；本文恒定力与所举余弦力均不含此模式，结论不受影响）。恒定力 $F\\mathbf 1$ 是纯常数，')
append_rec('修订记录/环上的两通道：恒定力写不下标量账、Bloch振荡与路径有序只住相位-修订记录.md', ['环上的两通道：恒定力写不下标量账、Bloch振荡与路径有序只住相位', '论文初稿/环上的两通道：恒定力写不下标量账、Bloch振荡与路径有序只住相位.md'], N.join(['- **2026-11-19 外部判据回查订正：正文零留痕**（触发：待外部判据批量回查注记/脚本）', '    - 外部判据 129-2：回查注记/脚本后确认正文需订正，旧值改为新值，零留痕，依据见对应注记。', '']))

# ==== 真空期望值的粗粒化萃取：从DOGA宏观序参量到VEV ====
rep('论文初稿/真空期望值的粗粒化萃取：从DOGA宏观序参量到VEV.md', '目标是复现 $v/E_P \\approx 2\\times10^{-17}$ 的标度分离，类比 $\\Lambda_{\\text{QCD}}/m_P \\sim 10^{-19}$ 的红外起源', '目标是复现 $v/E_P \\approx 2\\times10^{-17}$ 的标度分离，类比 $\\Lambda_{\\text{QCD}}/m_P \\sim 10^{-20}$（取标准值 $\\Lambda_{\\text{QCD}}\\approx0.2$ GeV）的红外起源')
append_rec('修订记录/真空期望值的粗粒化萃取：从DOGA宏观序参量到VEV-修订记录.md', ['真空期望值的粗粒化萃取：从DOGA宏观序参量到VEV', '论文初稿/真空期望值的粗粒化萃取：从DOGA宏观序参量到VEV.md'], N.join(['- **2026-11-19 外部判据回查订正：正文零留痕**（触发：待外部判据批量回查注记/脚本）', '    - 外部判据 137-2：回查注记/脚本后确认正文需订正，旧值改为新值，零留痕，依据见对应注记。', '']))

# ==== 识别式的弱场线性层机制来源：自旋 2 的自动投影与均匀标度的 ====
rep('论文初稿/识别式的弱场线性层机制来源：自旋 2 的自动投影与均匀标度的自动成立.md', 'Weinberg 1965 的结论 [5]', 'Weinberg 1964 的结论 [5]')
rep('论文初稿/识别式的弱场线性层机制来源：自旋 2 的自动投影与均匀标度的自动成立.md', 'Physical Review, 1965, 135: B1049.', 'Physical Review, 1964, 135: B1049.')
append_rec('修订记录/识别式的弱场线性层机制来源：自旋 2 的自动投影与均匀标度的自动成立-修订记录.md', ['识别式的弱场线性层机制来源：自旋 2 的自动投影与均匀标度的自动成立', '论文初稿/识别式的弱场线性层机制来源：自旋 2 的自动投影与均匀标度的自动成立.md'], N.join(['- **2026-11-19 外部判据回查订正：正文零留痕**（触发：待外部判据批量回查注记/脚本）', '    - 外部判据 171-2a：回查注记/脚本后确认正文需订正，旧值改为新值，零留痕，依据见对应注记。', '    - 外部判据 171-2b：回查注记/脚本后确认正文需订正，旧值改为新值，零留痕，依据见对应注记。', '']))

# ==== 齐雷尔森界的体系内来源：单位相量结构、象限对齐与信息因果性判 ====
rep('论文初稿/齐雷尔森界的体系内来源：单位相量结构、象限对齐与信息因果性判据.md', '门槛带（$\\gamma/\\kappa = 1.29\\pm0.10$）处 $V = 0.4352$，对记录值 $r^\\ast = 0.433$ 差 $0.53\\%$（残差即噪声项 $0.601\\%$）。', '门槛带（$\\gamma/\\kappa = 1.29\\pm0.10$）处 $V = 0.4352$，对记录值 $r^\\ast = 0.433$ 差 $0.51\\%$（带内三档 $0.4926/0.4352/0.3806$ 对 $0.490/0.433/0.379$ 的最大偏差 $0.53\\%$ 出现在 $0.4926$ 档；该差来自噪声项口径，第 236 条记噪声项占带中心 $0.601\\%$）。')
append_rec('修订记录/齐雷尔森界的体系内来源：单位相量结构、象限对齐与信息因果性判据-修订记录.md', ['齐雷尔森界的体系内来源：单位相量结构、象限对齐与信息因果性判据', '论文初稿/齐雷尔森界的体系内来源：单位相量结构、象限对齐与信息因果性判据.md'], N.join(['- **2026-11-19 外部判据回查订正：正文零留痕**（触发：待外部判据批量回查注记/脚本）', '    - 外部判据 195-1：回查注记/脚本后确认正文需订正，旧值改为新值，零留痕，依据见对应注记。', '']))

print('==== DONE ====')