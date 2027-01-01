#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_deadlinks.py：提交前检查 wikilink 死链（第五道钩子）。

只查本次提交改动的新增行里出现的 wikilink，不追溯存量：
存量死链已在 2026-10-27 全库清理中收敛（96 处降至 4 处，余项为并行会话在途文件），
若追溯存量，任何一次提交都会被历史遗留阻塞，钩子反而促成 --no-verify。

判定口径（与 .agents/skills/wikilink-batch 的解析规则一致）：
  1. 目标按文件名解析（Obsidian 最短路径），[[甲/乙]] 与 [[乙]] 等价；
  2. 允许省略副标题：[[台阶面的拓扑]] 可达「台阶面的拓扑：三维元相子缺陷的结构…」；
  3. 允许 .md 与 .html 扩展名，可视化页必须带 .html；
  4. 目录指称（理论总纲、验证脚本等）与模板占位符（文件名、注记、<注记名>）不算死链；
  5. 脚本名（.py）不作 wikilink，应写反引号路径——这类报为「脚本误用」单独提示。
  6. 本地保留目录（LOCAL_ONLY_DIRS，现含 会话交接）内磁盘存在但不入库的文件不算死链——
     作者明示不入库，克隆视角断链属有意为之（2027-01-02 起）。

用法：
  python .githooks/check_deadlinks.py              # 查暂存区改动的新增行
  python .githooks/check_deadlinks.py --files F... # 查指定文件的全文（safe_commit 流程）
  python .githooks/check_deadlinks.py --all        # 查全库（人工巡检用，不进钩子）
  python .githooks/check_deadlinks.py --untracked  # 查「未入库却被引用」的文档（pre-push 用）
"""

import os
import re
import subprocess
import sys

REPO = subprocess.run(['git', 'rev-parse', '--show-toplevel'],
                      capture_output=True, text=True).stdout.strip()

# 目录指称：写目录名不算死链
DIR_NAMES = {'理论总纲', '验证脚本', '内部草稿', '科普文章', 'wiki', '理论攻坚',
             '评审报告', '冲突诊断', '可视化', '归档', 'images', '已废弃论文'}

# 文档模板占位符，非真链接
PLACEHOLDERS = {'文件名', '注记', '名', '场', '<注记名>', 'xxx', '目标', '链接'}

# 本地保留目录：作者明示不入库（2027-01-02，会话交接/ 与 reasonix.toml 排除）。
# 其内 .md/.html 磁盘存在而 git 索引无，引用不算死链；克隆视角断链属有意为之。
LOCAL_ONLY_DIRS = {'会话交接'}

# 扫描范围排除
EXCLUDE_PREFIX = ('归档/', '外部理论参考/', 'images/', 'tools/', '_tools/',
                  '.agents/', '.githooks/', '已废弃论文/')

# 解析 [[目标]]、[[目标|别名]]、[[目标\|别名]]；目标不含 ] | \
LINK_RE = re.compile(r'\[\[([^\]|\\]+)((?:\\?\|[^\]]*)?)\]\]')


def git_files():
    out = subprocess.run(['git', 'ls-files', '-z'],
                         capture_output=True, cwd=REPO).stdout
    return [p for p in out.decode('utf-8', 'replace').split('\0') if p]


def local_only_stems():
    """LOCAL_ONLY_DIRS 内 .md/.html 文件的 stem（磁盘存在，不入 git 索引）。"""
    stems = set()
    for d in LOCAL_ONLY_DIRS:
        for dirpath, dirnames, filenames in os.walk(os.path.join(REPO, d)):
            dirnames[:] = [x for x in dirnames if x != '.git']
            for fn in filenames:
                if fn.endswith('.md'):
                    stems.add(fn[:-3])
                elif fn.endswith('.html'):
                    stems.add(fn[:-5])
    return stems


def build_index():
    """返回 (md_stems, html_stems, py_stems)；md 索引并入本地保留目录。"""
    md, html, py = set(), set(), set()
    for f in git_files():
        base = os.path.basename(f)
        if f.endswith('.md'):
            md.add(base[:-3])
        elif f.endswith('.html'):
            html.add(base[:-5])
        elif f.endswith('.py'):
            py.add(base[:-3])
    md |= local_only_stems()
    return md, html, py


def classify(target, md_stems, html_stems, py_stems):
    """返回 None 表示可达，否则返回问题类型字符串。"""
    if not target or target in PLACEHOLDERS:
        return None
    cand = target[:-3] if target.endswith('.md') else target
    base = cand.split('/')[-1]
    if base in md_stems or base in html_stems:
        return None
    # 允许省略副标题
    for stem in md_stems:
        if stem.startswith(base + '：') or stem.startswith(base + '——'):
            return None
    if cand in DIR_NAMES or target.rstrip('/') in DIR_NAMES:
        return None
    # 含方括号/裸日期/带其他扩展名的路径指称，非文档链接
    if '[' in target or ']' in target:
        return None
    if re.match(r'^\d{4}-\d{2}-\d{2}$', target):
        return None
    if '.' in base and not base.endswith('.md'):
        return None
    if base.startswith('README'):
        return None
    # 脚本名误用 wikilink
    if base in py_stems:
        return '脚本误用'
    return '死链'


def scan_text(text, md_stems, html_stems, py_stems):
    """返回 [(行内序号, 目标, 类型)]。"""
    hits = []
    for lineno, line in enumerate(text.split('\n'), 1):
        if '[[' not in line:
            continue
        for m in LINK_RE.finditer(line):
            tgt = m.group(1).strip()
            kind = classify(tgt, md_stems, html_stems, py_stems)
            if kind:
                hits.append((lineno, tgt, kind))
    return hits


def staged_added_lines():
    """返回 {文件: [(行号, 行内容)]}，仅本次暂存的新增行。"""
    out = subprocess.run(
        ['git', '-c', 'core.quotepath=false', 'diff', '--cached',
         '--unified=0', '--no-color'],
        capture_output=True, cwd=REPO).stdout.decode('utf-8', 'replace')
    result = {}
    cur = None
    for line in out.split('\n'):
        if line.startswith('+++ b/'):
            cur = line[6:].strip()
            if cur.startswith('"') and cur.endswith('"'):
                cur = cur[1:-1]
            continue
        if line.startswith('+++ ') or line.startswith('--- '):
            continue
        if not line.startswith('+'):
            continue
        if cur is None or not cur.endswith('.md'):
            continue
        if cur.startswith(EXCLUDE_PREFIX):
            continue
        result.setdefault(cur, []).append(line[1:])
    return result


def check_untracked(md_stems, html_stems, strict=False):
    """查「磁盘上有、git 里没有」却被引用的文档。

    2026-10-27 实测案例：第 877 号判据设计文档在磁盘上存在且被 4 处文档引用，
    但从未 git add——本机一切正常，别人克隆仓库时那 4 处全是死链。
    基于 git ls-files 的检查天生看不见这类文件（它列的就是已跟踪文件），
    故单列一道：未跟踪的 .md 若被已跟踪文档引用，推送前提示。

    默认只警告不阻断（工作区存在在途新文档属正常）；--strict 才拒绝。
    """
    out = subprocess.run(['git', 'ls-files', '-o', '--exclude-standard', '-z'],
                         capture_output=True, cwd=REPO).stdout
    untracked = [p for p in out.decode('utf-8', 'replace').split('\0')
                 if p.endswith('.md') and not p.startswith(EXCLUDE_PREFIX)]
    if not untracked:
        print('[deadlinks] 无未跟踪 .md，跳过')
        return 0

    # 未跟踪文件的 stem 集合（供前缀解析）
    ut_stems = {os.path.basename(p)[:-3]: p for p in untracked}

    refs = {}          # 未跟踪文件 -> [(引用文件, 行号, 链接目标)]
    for f in git_files():
        if not f.endswith('.md') or f.startswith(EXCLUDE_PREFIX):
            continue
        try:
            text = open(os.path.join(REPO, f), encoding='utf-8').read()
        except (OSError, UnicodeDecodeError):
            continue
        for lineno, line in enumerate(text.split('\n'), 1):
            if '[[' not in line:
                continue
            for m in LINK_RE.finditer(line):
                tgt = m.group(1).strip()
                if not tgt:
                    continue
                cand = tgt[:-3] if tgt.endswith('.md') else tgt
                base = cand.split('/')[-1]
                hit = ut_stems.get(base)
                if hit is None:
                    for stem, path in ut_stems.items():
                        if stem.startswith(base + '：') or stem.startswith(base + '——'):
                            hit = path
                            break
                if hit:
                    refs.setdefault(hit, []).append((f, lineno, tgt))

    if not refs:
        print('[deadlinks] 未跟踪 .md 共 %d 份，均未被引用，跳过' % len(untracked))
        return 0

    n_refs = sum(len(v) for v in refs.values())
    print('[deadlinks] %d 份未跟踪文档被引用 %d 次——推送后他人克隆将是死链：'
          % (len(refs), n_refs))
    for path, items in sorted(refs.items()):
        print('  %s' % path)
        for f, lineno, tgt in items[:3]:
            print('      %s:%d  [[%s]]' % (f, lineno, tgt[:60]))
        if len(items) > 3:
            print('      …另 %d 处' % (len(items) - 3))
    print()
    print('处置：git add 入库，或把引用改为纯文本标注（待建）。')
    print('注意：工作区在途新文档属正常，故默认只警告不阻断。')
    return 1 if strict else 0


def main():
    argv = sys.argv[1:]
    md_stems, html_stems, py_stems = build_index()

    if '--files' in argv:
        i = argv.index('--files')
        files = [f for f in argv[i + 1:] if f.strip()]
        problems = []
        for f in files:
            if not f.endswith('.md') or f.startswith(EXCLUDE_PREFIX):
                continue
            path = os.path.join(REPO, f)
            try:
                text = open(path, encoding='utf-8').read()
            except (OSError, UnicodeDecodeError):
                continue
            for lineno, tgt, kind in scan_text(text, md_stems, html_stems, py_stems):
                problems.append((f, lineno, tgt, kind))
        if problems:
            print('[deadlinks] 待提交文件含 %d 处失效内链：' % len(problems))
            for f, lineno, tgt, kind in problems[:40]:
                print('  %s:%d  [%s] %s' % (f, lineno, kind, tgt[:70]))
            if len(problems) > 40:
                print('  …其余 %d 处省略' % (len(problems) - 40))
            print()
            print('处置：死链核对真实文件名后改正，确无对应文件者改纯文本加（待建）；')
            print('      脚本误用改写 `验证脚本/<名>.py` 反引号路径；可视化页补 .html。')
            return 1
        print('[deadlinks] 待提交文件无失效内链')
        return 0

    if '--all' in argv:
        files = [f for f in git_files()
                 if f.endswith('.md') and not f.startswith(EXCLUDE_PREFIX)]
        problems = []
        for f in files:
            try:
                text = open(os.path.join(REPO, f), encoding='utf-8').read()
            except (OSError, UnicodeDecodeError):
                continue
            for lineno, tgt, kind in scan_text(text, md_stems, html_stems, py_stems):
                problems.append((f, lineno, tgt, kind))
        if problems:
            print('[deadlinks] 全库扫描发现 %d 处：' % len(problems))
            for f, lineno, tgt, kind in problems[:40]:
                print('  %s:%d  [%s] %s' % (f, lineno, kind, tgt[:70]))
            if len(problems) > 40:
                print('  …其余 %d 处省略' % (len(problems) - 40))
            return 1
        print('[deadlinks] 全库扫描通过，无死链')
        return 0

    if '--untracked' in argv:
        return check_untracked(md_stems, html_stems, strict='--strict' in argv)

    added = staged_added_lines()
    problems = []
    for f, lines in added.items():
        for line in lines:
            if '[[' not in line:
                continue
            for lineno, tgt, kind in scan_text(line, md_stems, html_stems, py_stems):
                problems.append((f, tgt, kind))
    if problems:
        print('[deadlinks] 本次提交引入 %d 处失效内链：' % len(problems))
        for f, tgt, kind in problems:
            print('  [%s] %s' % (kind, tgt[:80]))
            print('       in %s' % f)
        print()
        print('处置：')
        print('  死链   —— 核对真实文件名后改正；确无对应文件者改纯文本加（待建）')
        print('  脚本误用 —— .py 不是文档，改写 `验证脚本/<名>.py` 反引号路径')
        print('  可视化页 —— 补 .html 扩展名')
        return 1

    print('[deadlinks] 本次提交无新增失效内链')
    return 0


if __name__ == '__main__':
    sys.exit(main())
