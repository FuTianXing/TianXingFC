---
name: math-audit
description: 对论文与 wiki 词条做逐式数学审查，查实并修正可复现的数学错误（系数、量纲、符号、数值、标准结果引用、推导合法性），区分"框架内自洽"与"真错误"，存疑项落盘不删改。支持全库批量、指定多篇、指定单篇三种模式，走"审查—独立复算—幂等落盘—留痕—自查—分篇提交"闭环。Use whenever 用户提到 数学审查、查数学错误、逐篇审查、论文数学复核、批量审查论文、审查单篇数学、数学错误订正、验算公式、公式核对、检查词条公式 — even if 只说「查一下这篇的公式」「全部论文过一遍数学」或「这个 wiki 的公式对不对」。
---

# 论文数学审查技能（math-audit）

对论文与 wiki 词条做可复现的逐式数学审查，只改查实的数学错误，不动论纲与物理立场。核心纪律两条：**判定边界**（框架内自洽不算错）与**独立复算**（不采信审查代理的算术结论，主代理必须自己重算）。附属文件按需读：`references/判定边界与检查清单.md`、`references/数学错误模式库.md`、`references/修正留痕与存疑规范.md`。

**三种模式**（开局先定，决定是否建清单/进度表与汇总层级）：
- **全库批量**：对 `论文初稿/` 全部论文逐篇审，走完整流水线（清单→分批→逐篇进度→完整总结报告＋存疑清单）。
- **指定多篇**：清单只含点名的篇，走审查—复算—落盘闭环；建简化进度表，产出简报（总体结果＋修正清单＋提交号）＋存疑清单。
- **指定单篇**：跳过清单/分批/进度表，直接审查、复算、修正、提交；仍须把代理报告落盘、复算留痕、存疑落盘（简报可并入回复，不必单独成文）。

**三模式共同交付**：查实的错误修正并提交、存疑清单落盘带内链、复算记录留档。只有报告篇幅不同（完整报告/简报/回复），不能因为单篇就省掉存疑落盘与复算留痕。

**对象类型**（开局一并定，决定修订方式与自查脚本）：论文走正文就地留痕＋外置修订记录档案；wiki 词条走元数据口径句＋档案、**无指针行**。详见下方「wiki 模式」。

---

## 第一步：定范围与建清单

按模式确定待审文件，用脚本生成清单（编号、字数、文件名），作为分派与进度追踪的唯一账本。

```bash
# 全库（默认论文初稿/，输出 _tools/_math_audit_papers.txt）
python .agents/skills/math-audit/scripts/make_list.py --all
# 指定多篇/单篇（路径或文件名均可）；须显式 --out 成 papers.txt，否则默认写 selected.txt，
# 而 batch/progress 示例读的是 papers.txt，不指定会读错文件
python .agents/skills/math-audit/scripts/make_list.py --files "论文初稿/A.md" "论文初稿/B.md" --out _tools/_math_audit_papers.txt
```

批量模式生成清单后**用 `batch.py` 自动分组**：按字数装箱（默认单组上限 1.5 万字，与派单阈值一致），单篇超上限自动独占并警告（本工作区有 7 篇超 3 万字，手工切分曾致代理读不完被截断）。每组即一次派单输入：

```bash
python .agents/skills/math-audit/scripts/batch.py --list _tools/_math_audit_papers.txt --out _tools/_math_audit_batches.md
```

批量模式另建进度表：

```bash
python .agents/skills/math-audit/scripts/progress.py init --list _tools/_math_audit_papers.txt
```

进度表状态只有四值：`待审 / 已审-无错 / 已审-有错-已修正 / 已审-有错-待核`，「发现」栏写 `N条：简述` 或 `0错；M存疑`。

**清单冻结**：开审后不得重跑 `make_list.py --all`——编号按文件名排序，中途新论文入库会使后续编号整体位移，而进度表按号改行、批次/存疑清单按号追溯，将改错篇。新增论文走单独补号（取当前最大号+1）、手工追加到清单/进度表/批次，并在总结报告注明。

## 第二步：只读审查（派 agent）

每批 2–3 篇派一个 general-purpose 代理，**只读、不改文件、不运行 git**。提示词模板见 `references/判定边界与检查清单.md` 末尾，务必含三块：判定边界、检查清单、输出格式。

输出格式固定三段，只报问题、不罗列核对通过的式子：

```markdown
### <论文名>
**确认的数学错误**：每条 = 位置｜原文逐字引用｜错误类型｜完整推导｜可信度：高
**存疑项**：每条 = 位置｜原文｜疑点｜说明（为什么存疑）｜可信度：中/低
**结论**：确认 N 条、存疑 M 条；或"未发现数学错误"
```

代理返回的是**候选**，不是结论。批次不宜过大：单篇超 1.5 万字时一篇一组，避免代理中途截断；若代理报告"读完第一篇、准备读第二篇"就被截断，立即重派该组。

**报告必须落盘**：代理报告只在会话里返回会随上下文丢失，且 `doubts_extract.py` 只认磁盘上的 `output.txt`。每份报告原样写入批次目录：

```bash
# 批次目录约定：_tools/_audit_reports/<批次号>/output.txt
# 每批审查完立即用 Write 落盘该批代理报告，包含完整的三段式原文
```

多论文一批时，每篇的报告单独一个子目录（`.../<批次号>/<论文名>/output.txt`），确保 `doubts_extract.py --agents _tools/_audit_reports` 能递归抓到全部。

## 第三步：独立复算核实（不可跳过）

对每条「确认错误」主代理亲自复算，再读原文逐字核对引用。**复算不过的降级为存疑，不落盘修正**——并且必须把它从报告的"确认错误"栏**改写为存疑格式追加到"存疑项"栏**（位置｜原文｜疑点｜说明为何存疑＝复算不过的理由｜可信度），否则 `doubts_extract.py` 只认"疑点"字段，这类项会两头落空、会话结束即丢失。每批复算后同步落盘报告（见第二步）。复算手段：

- **代数**：手工化简或 `sympy`（系数、恒等式、因式分解）
- **数值**：`python` 直接算（`math`/`cmath`），核对数量级与有效数字
- **量纲**：把每个量拆回 $M,L,T$，逐项比对等式两端
- **极限退化**：代入边界值（$m\to0$、$T\to\infty$、$\omega\to0$）看是否回到已知结果
- **标准定理**：按定理原始前提逐条核对（如软引力子 Ward 条件是秩 1 而非秩 2）

可复用 `scripts/verify.py` 的 `close`（数值比对，量级声明传 `order=True`）、`dims`（量纲指数相加，分母因子传 `('M L^2 T^-1', -1)`）、`num`。**复算留痕用 `verify.set_log('_tools/_math_audit_verify.md')`**：审查脚本开头调一次，之后每条 close/dims/num 的输出既打印也自动追加到该文件（含文件头），无需手抄模板。它只做展示与比对，判错仍靠人工；会话中临时 `python -c` 算完不留档等于没复算。

**判定边界**（详版见 references）：只判真正的数学错误；不因框架与主流不同或推导非标准就判错；自建框架内自洽且代数合法的推导不算错；区分"物理立场分歧"与"数学错误"；不确定归存疑。

**已作废章节的特殊处理**：作者已裁决降级/作废的方案里若有可复现代数错误，只就地登记"该段代数有误（正确为 X）"+注明"该构造已作废、不复活"，**不改写作废式本身**（改正会让它看起来可用，违背裁决）。同篇属于现行骨架的部分照常实改。

## 第四步：幂等脚本落盘

所有正文修正写成幂等脚本放 `_tools/`，用模板 `scripts/fix_template.py`（含 `rep / append_rec / newfile / add_pointer / set_wiki_meta` 五函数，末者仅 wiki 用）。**含 LaTeX 与反斜杠一律用 Write/Edit 落脚本，禁 bash 内联**（命令通道会把 `\theta` 的 `\t` 变 TAB）。脚本须满足：断言锚点唯一、重复执行安全、`new in s` 跳过、失败打印实际字符。

锚点取短子串（避开末尾 `,$$`、`.$$` 差异），r-string 内含撇号用双引号包裹，跨行用 `chr(10)`。详见 `references/修正留痕与存疑规范.md`。

**脚本去留**：`_tools/` 下的一次性修正脚本按工作区纪律本应"文档不再点名引用即收尾删"；但若某轮审查要留完整审计证据链（如本工作区 195 篇审查把 19 个 fix 脚本与清单、进度表一并入库），则在总结报告注明后保留。两种都可，不要不明不白地堆积未跟踪脚本。冒烟测试造的临时文件必须删。

## 第五步：留痕、自查、提交

1. **正文就地留痕**：旧值保留并紧邻标 `YYYY-MM-DD 数学审查订正` 加新值出处，不静默替换。
2. **修订记录外置**：`修订记录/<来源文件名>-修订记录.md` 倒序追加条目（一级带日期事件名与触发条件，二级写要点）；源文件尾留 `> 修订记录：[[<档案裸名>]]` 指针。档案不存在则新建并补指针。
3. **机器自查**：用 `check_changed.py`（内含 check_discipline），它按 `git diff HEAD` 新增行号过滤存量命中，全文级命中如"缺必备节"保留。直接跑裸 `check_discipline.py` 仅供参照、**不据其存量命中改动**：

```bash
python .agents/skills/math-audit/scripts/check_changed.py "<改动文件>" --root <工作区根>
```
4. **更新进度**：每批复核落盘后逐篇登记状态，不要攒到最后（中途截断时靠进度表续审）：

```bash
python .agents/skills/math-audit/scripts/progress.py update \
  --progress _tools/_math_audit_progress.md --num 007 \
  --status 已审-有错-已修正 --finding '2条：系数/量纲；1存疑'
```
5. **分篇提交**：一篇正文连同其修订记录一次提交。

```bash
python .githooks/safe_commit.py check -- "<正文>" "<修订记录>"
python .githooks/safe_commit.py commit -m '<实际订正内容>' -- "<正文>" "<修订记录>"
```

跨文档改动每改完一份即提交该份，不攒批。HEAD 前移致 safe_commit 拒绝时：先 `git log -1` 核 HEAD 是否自己的提交，再查 `base.head..HEAD` 区间内该文件有无他人改动——有则停手报归属、不重试；无则重试一次。`git reset --soft` 前必须先核 HEAD，被前移则禁 reset、改 forward 留痕（详见 AGENTS.md「git 规范」）。

## 第六步：汇总（批量/指定多篇）

**先核对进度表已逐篇更新**（第五步第 4 项），再统计。全部审完后写总结报告到 `内部草稿/总结报告/`，头部日期精确到时分秒。**用 `references/总结报告模板.md` 的必备内容清单自检**——它固化了本工作区实测的报告结构（总体结果表、高发模式、标准结果引用、留痕纪律、存疑指向、结论），避免复用时漏掉交付物。单篇模式不写完整报告，但简报/回复也按模板四要素（结果、修正、存疑指向、提交号）交代。

```bash
python .agents/skills/math-audit/scripts/progress.py stat --progress _tools/_math_audit_progress.md
```

**存疑项必须落盘**：审查中登记的存疑若只留在代理报告里，会话结束即丢失。用 `scripts/doubts_extract.py` 从代理报告批量提取，按篇归档，每条保留「疑点/理由/可信度」，篇目标题一律带论文内链：

```bash
python .agents/skills/math-audit/scripts/doubts_extract.py \
  --agents <代理output.txt所在根> --progress _tools/_math_audit_progress.md \
  --out 内部草稿/总结报告/存疑清单-<日期>.md --date 'YYYY-MM-DD HH:MM:SS'
# 审 wiki 时加 --dir wiki
```

未匹配的条目会打印 WARN 提示（篇名未匹配/标题不在库），不静默丢弃。提取三个坑（本工作区实测）：按条目边界切分而非按"疑点"位置、只切全角 `｜`（半角 `|` 是 LaTeX 范数）、标题先剥 `.md`/路径/三位编号再匹配全库（篇名优先于编号，避免跨目录撞号错归）。清单的核心交付物是带 wikilink 的篇目标题，**生成后必跑死链检查**：

```bash
python .githooks/check_deadlinks.py --files '内部草稿/总结报告/存疑清单-<日期>.md'
```

详见 references。

---

## wiki 模式（审 wiki 词条时替换相应步骤）

wiki 词条与论文结构不同（`wiki/README.md` 八节模板：定义首句＋元数据表＋概述/定义/机制/通俗类比/例子/关系/参见/参考资料），数学审查有四处差异，其余步骤不变。

**一、建清单与独立进度表**。目录传 `wiki`，脚本自动跳过 5 万字的 `wiki/README.md` 索引。wiki 必须用**自己的**清单与进度表路径，不要复用论文的 `papers.txt`／`_math_audit_progress.md`——否则 batch 读错清单、doubts_extract 用论文编号映射词条名会全数未匹配：

```bash
python .agents/skills/math-audit/scripts/make_list.py --all --dir wiki --out _tools/_math_audit_wiki.txt
python .agents/skills/math-audit/scripts/batch.py --list _tools/_math_audit_wiki.txt --out _tools/_math_audit_wiki_batches.md
python .agents/skills/math-audit/scripts/progress.py init --list _tools/_math_audit_wiki.txt --progress _tools/_math_audit_wiki_progress.md
```

**二、判定加一条溯源一致性**。wiki 是"通俗解释，严谨形式见对应论文/注记"。发现数值可疑时先判断是 wiki 抄错还是源论文错：源论文错则回源论文改、wiki 跟着更新口径句，**不能只在词条里改**。查裁决状态的具体命令：`rg -n '<结论关键词>' 修订记录/ 理论总纲/ 内部草稿/裁决文件/ 2>/dev/null`，据此判断现行口径与是否作废。词条里的定案状态、判据号与正文结论若打架，归存疑并回查源文档，不擅自判定哪个对。

**回源改动的记账**：源论文若不属本次审查范围，按正常论文模式单独修正其正文＋修订记录并单独提交，提交说明注明"因 wiki 词条 X 溯源发现"；wiki 侧只更新口径句并记"依据源论文 Y 的订正"。两侧各算各的提交，进度表各记各的篇号，不要合并记账。

**三、修订方式不同**（关键，勿套用论文的指针流程）。wiki 的修订记录是元数据表末行「修订记录」活字段，**留在词条内、正文不堆条目**；详细条目才入 `修订记录/<词条名>-修订记录.md` 档案；词条**没有** `> 修订记录：[[...]]` 指针行。用 `fix_template.py` 的 wiki 模式：

```python
W = r'wiki/<词条名>.md'
rep(W, r'旧公式片段', r'新公式片段')                    # 就地改含错公式
set_wiki_meta(W, r'现行口径一句话（含订正日期与来源）')  # 改元数据表口径句
# 档案不存在时先 newfile 建档，再 append_rec：
newfile(r'修订记录/<词条名>-修订记录.md',
    N.join([r'# <词条名> 修订记录', r'', r'> 来源：[[<词条名>]]', r'', entry, r'']))
# 档案已存在则直接：
append_rec(r'修订记录/<词条名>-修订记录.md', [r'<词条名>', r'wiki/<词条名>'], entry)
# 切勿 add_pointer()——wiki 词条无此指针行
```

多数 wiki 词条没有修订档案（实测 214 个词条仅 15 个有），故 `newfile` 建档是常态而非例外。

**四、自查脚本组合**。数学/格式用 `check_changed.py`（只处理改动行，内含 check_discipline），结构用 wiki 专用检查器：

```bash
python .agents/skills/math-audit/scripts/check_changed.py "wiki/<词条>.md" --root <工作区根>
python .agents/skills/tianxing-wiki/scripts/wiki_check.py "wiki/<词条>.md"
```

注意 wiki 模板**没有**摘要/关键词/参考文献三节，`check_discipline.py` 报"缺必备节"全是误报，不改。`wiki_check.py` 命中则按 tianxing-wiki 技能处理（八节顺序、定义首句、元数据表完整性）。控制字符/死链由 safe_commit 三道扫描兜底，也可显式跑 `check_changed.py --tool control` 与 `check_deadlinks.py --files`。存疑清单传 `--dir wiki` 并用 wiki 进度表：

```bash
python .agents/skills/math-audit/scripts/doubts_extract.py \
  --agents _tools/_audit_reports --dir wiki \
  --progress _tools/_math_audit_wiki_progress.md \
  --out 内部草稿/总结报告/存疑清单-<日期>-wiki.md --date 'YYYY-MM-DD HH:MM:SS'
python .githooks/check_deadlinks.py --files '内部草稿/总结报告/存疑清单-<日期>-wiki.md'
```

**分工边界**：wiki 的结构、元数据、定义首句、README 索引归 `tianxing-wiki` 技能管；math-audit 只管数学复核。发现结构问题时报告给作者，不越界改。

---

## 收尾

按 `references/总结报告模板.md` 的自检清单逐项核对后再汇报：审查篇数、无错篇数、有错篇数、修正条数、提交号、存疑清单位置；每条错误须可回溯（进度表编号 → 修订记录档案 → 提交号三段齐全）。不自动 `git push`，仅在明示"推送"时执行。目标是否达成由运行时 verifier 判定，不自行标记完成。
