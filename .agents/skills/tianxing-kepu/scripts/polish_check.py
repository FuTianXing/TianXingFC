# -*- coding: utf-8 -*-
"""科普润色自检：铁律与内链分工的形式检查（气与理靠人工，本脚本只查形）。

用法（工作区根下运行）：
  python .agents/skills/tianxing-kepu/scripts/polish_check.py 科普文章/<篇名>.md ...
  python .agents/skills/tianxing-kepu/scripts/polish_check.py ... --root <工作区绝对路径>

检查项：
  1. $ 配对（排除代码块）        2. 段落超 300 字符（排除表/列表/引用/代码/标题）
  3. AI 腔关键词计数              4. 控制字符（TAB、孤立 CR、其他 \x00-\x08\x0b\x0c\x0e-\x1f）
  5. 表格行内 $...$ 裸竖线        6. wikilink 死链 + 正文链到 wiki 词条 + .py 误用
  7. 元数据缺项（日期/定位/修订记录指针）
退出码：有 [必须修] 返回 1，否则 0；[需判断] 需逐条人工处置，不导致失败。
"""
import os, re, sys

LINK_RE = re.compile(r'\[\[([^\]|\\]+)((?:\\?\|[^\]]*)?)\]\]')
CTRL_RE = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f]|\t|\r(?!\n)')
AI_WORDS = ['首先', '其次', '值得注意', '众所周知', '此外', '总而言之', '深刻', '极其']
DIR_NAMES = {'理论总纲', '验证脚本', '内部草稿', '科普文章', 'wiki', '理论攻坚',
             '评审报告', '冲突诊断', '可视化', '归档', 'images', '已废弃论文', '修订记录'}
PLACEHOLDERS = {'文件名', '注记', '名', '场', '<注记名>', 'xxx', '目标', '链接'}

def build_index():
    """从当前工作目录建全库文件名索引。调用前先 chdir 到工作区根。"""
    md_stems, html_stems, py_stems, wiki_stems = set(), set(), set(), set()
    for dirpath, dirnames, filenames in os.walk('.'):
        dirnames[:] = [d for d in dirnames if d not in ('.git', '.agents', '.githooks', 'node_modules')]
        for f in filenames:
            rel = os.path.relpath(os.path.join(dirpath, f), '.').replace('\\', '/')
            if rel.startswith('_tools/'):
                continue
            if f.endswith('.md'):
                md_stems.add(f[:-3])
                if rel.startswith('wiki/'):
                    wiki_stems.add(f[:-3])
            elif f.endswith('.html') and rel.startswith('可视化/'):
                html_stems.add(f[:-5])
            elif f.endswith('.py'):
                py_stems.add(f[:-3])
    return md_stems, html_stems, py_stems, wiki_stems

def resolve(target, md_stems, html_stems, py_stems):
    t = target.strip()
    base = t[:-3] if t.endswith('.md') else (t[:-5] if t.endswith('.html') else t)
    if base in py_stems:
        return 'py'
    for stems in (md_stems, html_stems):
        for cand in (base, base.split('/')[-1]):
            if cand in stems:
                return 'ok'
            for s in stems:
                if s.startswith(cand + '：'):
                    return 'ok'
    return 'dead'

def check_file(path, md_stems, html_stems, py_stems, wiki_stems):
    problems, warnings = [], []
    with open(path, encoding='utf-8') as fh:
        text = fh.read()
    lines = text.split('\n')
    # 1 控制字符
    for i, line in enumerate(lines, 1):
        for m in CTRL_RE.finditer(line):
            problems.append(f'L{i} 控制字符 {m.group(0)!r}')
    # 2 $ 配对：逐段排除代码块
    in_code = False
    for i, line in enumerate(lines, 1):
        if line.strip().startswith('```'):
            in_code = not in_code
            continue
        if in_code:
            continue
        if line.count('$') % 2:
            problems.append(f'L{i} $ 不配对')
    # 3 段落长度：按空行分块，跳过表/列表/引用/代码/标题
    in_code = False
    for block in re.split(r'\n\s*\n', text):
        if block.strip().startswith('```'):
            in_code = not in_code
        first = block.lstrip()
        if in_code or first.startswith(('#', '|', '-', '>', '```')):
            continue
        n = len(block.replace('\n', ''))
        if n > 300:
            warnings.append(f'段落 {n} 字符（>300）：{first[:40]}…')
    # 4 AI 腔
    for i, line in enumerate(lines, 1):
        for w in AI_WORDS:
            if w in line:
                warnings.append(f'L{i} AI腔词「{w}」')
    # 5 表格行内裸竖线（$...$ 内的 |）
    for i, line in enumerate(lines, 1):
        if not line.lstrip().startswith('|'):
            continue
        for seg in re.findall(r'\$[^$]*\$', line):
            if '|' in seg:
                problems.append(f'L{i} 表格行 $…$ 内裸竖线')
    # 6 wikilink
    in_code = False
    for i, line in enumerate(lines, 1):
        if line.strip().startswith('```'):
            in_code = not in_code
            continue
        if in_code:
            continue
        meta = line.lstrip().startswith(('> 修订记录', '- **日期', '- **定位', '- **配套'))
        for m in LINK_RE.finditer(line):
            t = m.group(1).strip()
            if t in DIR_NAMES or t in PLACEHOLDERS:
                continue
            r = resolve(t, md_stems, html_stems, py_stems)
            if r == 'dead':
                problems.append(f'L{i} 死链 [[{t}]]')
            elif r == 'py':
                problems.append(f'L{i} 脚本误用 [[{t}]]')
            elif not meta and t in wiki_stems:
                warnings.append(f'L{i} 正文链到 wiki 词条 [[{t}]]')
    # 7 元数据
    if '- **日期**：' not in text:
        warnings.append('元数据缺日期行')
    if '- **定位**：' not in text:
        warnings.append('元数据缺定位行')
    if not re.search(r'修订记录：\[\[', text):
        warnings.append('缺修订记录指针（> 修订记录：[[…-修订记录]]）')
    return problems, warnings

def main():
    args = [a for a in sys.argv[1:]]
    root = '.'
    if '--root' in args:
        i = args.index('--root')
        root = args[i + 1]
        del args[i:i + 2]
    os.chdir(root)
    md_stems, html_stems, py_stems, wiki_stems = build_index()
    bad = False
    total_p, total_w = 0, 0
    for path in args:
        path = path.replace('\\', '/')
        problems, warnings = check_file(path, md_stems, html_stems, py_stems, wiki_stems)
        print(f'== {path}')
        for p in problems:
            print(f'  [必须修] {p}')
        for w in warnings:
            print(f'  [需判断] {w}')
        total_p += len(problems)
        total_w += len(warnings)
        if problems:
            bad = True
    if len(args) > 1:
        print(f'== 汇总：{len(args)} 篇，[必须修] {total_p} 条，[需判断] {total_w} 条')
    sys.exit(1 if bad else 0)

if __name__ == '__main__':
    main()
