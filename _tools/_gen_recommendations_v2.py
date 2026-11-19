# -*- coding: utf-8 -*-
"""从审查后优化台账生成裁决推荐文档 v2：唯一推荐、正确 LaTeX、细分簇。"""
import os, json, re
from collections import Counter
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = chr(10)
R = json.load(open(os.path.join(ROOT, '_tools', '_rec_optimized.json'), encoding='utf-8'))
L0 = json.load(open(os.path.join(ROOT, '_tools', '_doubt_ledger.json'), encoding='utf-8'))
bk = {(x['paper'], x['item']): x for x in L0}

# 簇 -> 统一推荐原则（审查后重写）
CLUSTER_PRINCIPLE = {
 '$\\omega_P$ 与 $2\\pi$ 约定': '全库统一 $\\omega_P=2\\pi/t_P$、$E_P=h/t_P=2\\pi E_P^{(t)}$，不服膺局部约定；凡隐含 $1/t_P$ 处一律显式标注并换算，禁止跨约定直引数值。',
 '符号与量纲约定': '显式声明所取单位制；自然单位下数值巧合不构成同一常数，同符号兼具两种量纲必须分符号；几何半径取 $\\hbar$ 属象征对应，须声明"半径身份"且不与量纲等式混读。',
 '记号与下标成组': '统一记号（$A,B$ 不混 $a,b$；$\\tilde D$ 弃用）；积分上限与哑变量用不同符号；文献记号与本文记号对应处加注。',
 '规范场与群论口径': '严格数学口径优先：李群像、等距群按定义（$U^{\\otimes3}$ 像为 $U(2)/\\mathbb Z_2$；$\\mathbb{CP}^2$ 等距群为 $PU(3)$）；物理宽泛口径须改公设表述或注明"模态数对应"而非"群同构"；场角色分工：波矢由实轴方向场承载、联络由基准方向场承载。',
 '数值精度与取整': '显示值反算的微小差异标注为舍入/精度口径，不判数值错误；取整统一方向；机器精度量级读数申明为"归零"；能由公布读数唯一确定的比值直接改正（如 $3.975\\to3.95$）。',
 '物理口径与前提': '补缺前提声明：时间/系综平均、边界条件、噪声归一化、内外时间起点；涉两篇正稿的口径冲突须作者确认后同步留痕。',
 '术语与表述修正': '术语按标准定义对齐（对易子/反对易子、实部/模、维数/同构）；明显误标（能区、方向歧义）就地改述，不牵动已自洽的数值链。',
 '物理设定缺失': '设定缺失若能由篇内公式唯一确定则给出（如速率比 $4\\to16$、间距 $\\pi\\to\\pi/4$）；若涉及框架本体设定（如 $\\omega_0$ 与 $\\omega_P$ 关系）数学无法判定，明确列为作者裁决项。',
 '判据与定义归属': '判据编号/公式定义归属按注记正本纠正（如 $\\cos(\\pi/N)$ 归 J2）；原疑点基准误判的维持正文现状并注销疑点。',
 '数值口径定标': '二选一的口径按"与正文多处判据登记一致"选唯一值（如49倍、$\\gamma_d^{(0)}=1$、偏离50%），改动面最小者优先。',
}

rows = []
for k, v in R.items():
    p, i = map(int, k.split('-'))
    it = bk[(p, i)]
    m = re.search(r'\[\[([^\]]+)\]\]', it['ptitle'])
    fname = m.group(1) if m else it['ptitle']
    rows.append((p, i, fname, v['cluster'], v['rec'], v['basis'], v['grade']))
rows.sort()

def cell(s):
    """表格单元格：竖线转义、换行压空格。"""
    return s.replace('|', '\\|').replace(N, ' ')

L = []
L.append('# 裁决推荐：论文初稿存疑项最优裁决（67 条，审查优化版）')
L.append('')
L.append('日期：2026-11-19')
L.append('')
L.append('## 摘要')
L.append('')
L.append('本文件对数学审查中 67 条"涉及物理口径或框架前提、数学上无法判定"的存疑给出最优裁决推荐。本版经逐条复查原始复算依据、对照论文正文与工作区基准后优化：原 67 条中 40 条推荐可靠、23 条原为"二选一/须核定"的回避式推荐已收敛为唯一口径、4 条推荐方向有误已订正。唯一真正无法由数学给出单一推荐的是 188-1（$\\omega_0$ 本体设定），明确列为作者裁决项。推荐非裁决，采纳及正文回填须作者确认；本轮不改论文正文、不改理论总纲。')
L.append('')
L.append('**关键词**：裁决推荐；口径；数学审查；存疑处置；可靠性复查')
L.append('')
L.append('## 一、裁决原则')
L.append('')
L.append('依据优先级：理论总纲已裁决项 > 工作区内部一致性 > 主流物理约定 > 最小改动原则。凡涉及自然单位、规范约定、取整方向的，以"显式声明口径"为首选，避免改动已自洽的数值结论；凡属二选一的，按上述优先级取唯一值，不留退路。凡框架公设维持公设地位，不写成已证命题。凡数学确实无法判定者，明确标"作者裁决"并说明理由，不伪装成推荐。')
L.append('')
L.append('## 二、审查优化说明')
L.append('')
L.append('本版相对初版的实质订正：①169-1 初版推荐"改 $/c^4$"，复查证明 $E/c^2\\equiv\\rho$ 时 $GE/c^2=G\\rho$ 与 $\\nabla^2\\Phi$ 同为 $T^{-2}$、量纲自洽，改 $/c^4$ 反失配——订正为"维持正文现状、注销疑点"；②176-1 初版给的 $3.96$ 四舍五入错误，按公布读数 $4.35/1.10=3.9545$ 订正为 $3.95$；③86-3 初版"不判错"与本簇"等距群 $PU(3)$"口径自相矛盾，订正为严格口径 $PU(3)$；④23-1、64-3 原推荐方向笼统，落到具体口径。23 条二选一全部收敛为唯一值。')
L.append('')
L.append('## 三、分簇统一推荐')
L.append('')
clusters = Counter(r[3] for r in rows)
for cl in CLUSTER_PRINCIPLE:
    L.append('### %s（%d 条）' % (cl, clusters.get(cl, 0)))
    L.append('')
    L.append(CLUSTER_PRINCIPLE[cl])
    L.append('')

L.append('## 四、逐条推荐表')
L.append('')
L.append('| 篇-条 | 论文 | 唯一推荐口径 | 依据 | 簇 | 原等级 |')
L.append('|---|---|---|---|---|---|')
for p, i, fname, cl, rec, basis, grade in rows:
    L.append('| %d-%d | [[%s]] | %s | %s | %s | %s |' % (
        p, i, fname, cell(rec), cell(basis), cell(cl), grade))
L.append('')
L.append('## 五、下游改动面（采纳时）')
L.append('')
L.append('采纳任一推荐后须同步：①对应论文正文（就地改为推荐口径，正文零留痕）；②该篇修订记录追加处置条目；③存疑清单该条状态由"已给推荐"改为"已修正"；④若涉及跨篇约定（如 $\\omega_P$、场角色分工），按同源簇一次回扫全部命中篇目；⑤188-1 须先由作者定 $\\omega_0$ 设定方可回填。')
L.append('')
L.append('## 参考文献')
L.append('')
L.append('[1] `内部草稿/总结报告/存疑清单-2026-11-19论文初稿数学审查：疑点与理由.md`：67 条裁决项原始疑点与终态。')
L.append('')
L.append('[2] `_tools/_rec_optimized.json`：审查后优化推荐台账（含原可靠性等级）。')
L.append('')
L.append('[3] `理论总纲/`：已裁决口径基准。')
L.append('')

out = os.path.join(ROOT, '内部草稿', '裁决文件',
                   '裁决推荐-2026-11-19论文初稿存疑项口径最优裁决（67条·审查优化版）.md')
open(out, 'w', encoding='utf-8', newline='').write(N.join(L))
print('生成', out)
print('分簇', dict(clusters))
