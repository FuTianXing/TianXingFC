#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""控制字符与 LaTeX 撕裂检查：默认扫暂存区，可选扫全库或指定文件，并可自动修复。

背景：用 Python 普通字符串字面量拼含反斜杠的 LaTeX 时，\\t \\v \\f \\b \\a \\n \\r \\x
会被解释成控制字符或换行，落盘后 \\theta 变成 TAB+heta、\\times 变成 TAB+imes，
\\nabla 被 \\n 撕成两行后行首只剩 abla。这类损坏不报错、肉眼难辨、渲染出错。

三类残迹：
  一、控制字符残迹：一行内出现控制字符，后跟字母（TAB+heta）——可自动修复；
  二、换行撕裂：命令被 \\n 或 \\r 吃掉前两字符，断口处余部落在下一行行首
      （abla、angle、ho、imes），且上一行 $ 计数为奇数——须人工并回；
  三、不可逆字节：\\xNN 与 \\0 产生任意字节——须人工核对。

用法：
  python .githooks/check_md_control.py                      # pre-commit：扫暂存区 .md
  python .githooks/check_md_control.py --files a.md b.md    # 扫指定文件（safe_commit 调用）
  python .githooks/check_md_control.py --dirty --fix --apply # 落盘后的固定收尾：扫工作区改动的 .md 并修复
  python .githooks/check_md_control.py --all                # 扫全部 tracked .md（pre-push / 巡检）
  python .githooks/check_md_control.py --all --fix          # 只报告可修复项，不落盘
  python .githooks/check_md_control.py --all --fix --apply   # 实际修复第一类残迹
退出码：0 通过；1 有残留。--fix 未给 --apply 时视同「只报告」，退出码仍为 1。

**为什么要 --dirty**：检查若靠临时写一段 Python 来做，那段 Python 本身要经命令通道写入，
于是「检查」反过来成了新的损坏源（2026-10-27 实测：修复一轮七处损坏所写的复扫脚本里，
又出现了同样的转义写法）。--dirty 把这件事收成一条不含任何文本字面量的命令。
"""
import re
import subprocess
import sys

HARD_FAIL = {0x09, 0x0B, 0x0C, 0x08, 0x07, 0x00, 0x1B, 0x0D}

# 第一类残迹的确定性逆变换：被吃掉的是反斜杠加一个字母
INVERSE = {
    0x09: b'\\t',
    0x0B: b'\\v',
    0x0C: b'\\f',
    0x08: b'\\b',
    0x07: b'\\a',
    0x0D: b'\\r',
}

# 第二类残迹：命令被吃掉前缀后留在行首的余部
REMNANTS = (
    'abla', 'angle', 'rangle', 'langle', 'ho', 'imes', 'heta', 'lpha',
    'pprox', 'rac{', 'egin{', 'ext{', 'eq ', 'eqno', 'ot ', 'mid', 'orm',
    'atural', 'u ', 'u_', 'u}', 'e ',
    # \r 开头的命令被吃成 CR 后，余部落在行首。2026-10-27 补：\rvert 曾
    # 整批漏检（既不在 HARD_FAIL 也不在本表），靠人工复扫才发现。
    'vert', 'ight',
)

# 第五类残迹：$...$ 内出现裸 LaTeX 命令名（反斜杠被整个吞掉，不留控制字符）。
# 典型来源是 \p \x \n 之外的情形：写入端把 \partial 写成 partial、\psi 写成 psi。
# 这类损坏无控制字符，前四类检查全部漏检（2026-10-26 实测：$partial_0$ 与
# $|psi|^2$ 在库内潜伏多轮，靠人工复扫才发现）。
# 词表只收长度>=3 的命令名：ne/le/ge 这类两字母与变量乘积（Q = ne）无法区分，
# 全库实测会造成误报，故剔除；le/ge 保留是因为其误报形态更罕见，仍纳入监控。
BARE_CMDS = (
    'partial', 'theta', 'lambda', 'nabla', 'kappa', 'omega', 'alpha', 'sigma',
    'gamma', 'delta', 'rho', 'phi', 'psi', 'sqrt', 'times', 'langle', 'rangle',
    'equiv', 'approx', 'vert', 'Vert', 'frac', 'hbar', 'cdot', 'infty',
    'sum', 'exp', 'sin', 'cos', 'tan', 'hat', 'bar', 'vec', 'left', 'right',
    'quad', 'qquad', 'pm', 'mp', 'le', 'ge', 'to', 'rightarrow', 'sim',
    'propto', 'int',
)
INLINE_MATH = re.compile(r'\$([^$\n]{1,400}?)\$')
# 以下四种是合法写法，先剥掉再查，否则误报率高到不可用（实测 99 处 -> 0 处）
ARG_SAFE = re.compile(r'\\(?:text|mathrm|mathbf|mathit|operatorname)\s*\{[^{}]*\}')
# 提取参数内容本身：\mathrm{theta} 会被 ARG_SAFE 整体剥掉，命令名因此逃检
ARG_CONTENT = re.compile(r'\\(?:text|mathrm|mathbf|mathit|operatorname)\s*\{([^{}]*)\}')
RM_SAFE = re.compile(r'\\rm\s+[A-Za-z]+')
ESC_NAME = re.compile(r'\\_[A-Za-z0-9]+')
PLACEHOLDER = re.compile(r'@@[A-Za-z]+')
BARE_RE = re.compile(r'(?<![\\A-Za-z])(' + '|'.join(BARE_CMDS) + r')(?![A-Za-z])')
BARE_CMD_SET = frozenset(BARE_CMDS)
# \mathrm{...} 内真正可疑的词：希腊字母与结构命令。函数名（exp/log/int/frac/
# tr/det/max/min/sup/inf）与正体缩写属合法用法，不列入，否则误报不可控。
RM_SUSPECT = frozenset((
    'theta', 'lambda', 'nabla', 'kappa', 'omega', 'alpha', 'sigma',
    'gamma', 'delta', 'rho', 'phi', 'psi', 'partial', 'sqrt', 'times',
    'langle', 'rangle', 'hbar', 'cdot', 'infty',
))

SKIP_DIRS = ('归档/', 'images/', '_tools/', '外部理论参考/', '.git/', '.zcode/')


def _git_names(args):
    """取文件名列表。必须用 -z：不加 -z 时 git 会给非 ASCII 路径加引号与八进制
    转义（"\\345\\206\\205..."），open() 打不开、scan() 静默返回空，中文名文件
    因此整批漏检。2026-10-26 查实：本钩子自建立起对所有中文名文件失效。"""
    out = subprocess.run(['git'] + args + ['-z'], capture_output=True)
    return [f for f in out.stdout.decode('utf-8', 'replace').split('\0') if f.strip()]


def staged_md():
    return [f for f in _git_names(
        ['diff', '--cached', '--name-only', '--diff-filter=ACM']) if f.endswith('.md')]


def tracked_md():
    files = []
    for f in _git_names(['ls-files', '*.md']):
        norm = f.replace('\\', '/')
        if any(norm.startswith(p) or ('/' + p) in ('/' + norm) for p in SKIP_DIRS):
            continue
        files.append(f)
    return files


def dirty_md():
    """工作区与 HEAD 有差异的 .md（含未跟踪），供落盘后一键自检。

    这是「写完就查」的入口：命令通道落盘之后跑
        python .githooks/check_md_control.py --dirty --fix --apply
    不必先想清楚改了哪些文件，也不必现写扫描代码——后者才是损坏能持续发生的
    根本原因（检查脚本本身要经命令通道写入，于是检查过程又引入新的损坏）。
    """
    files = []
    for f in _git_names(['diff', '--name-only']):
        if f.endswith('.md'):
            files.append(f)
    for f in _git_names(['ls-files', '--others', '--exclude-standard']):
        if f.endswith('.md'):
            files.append(f)
    seen = set()
    out = []
    for f in files:
        norm = f.replace('\\', '/')
        if norm in seen:
            continue
        if any(norm.startswith(p) or ('/' + p) in ('/' + norm) for p in SKIP_DIRS):
            continue
        seen.add(norm)
        out.append(f)
    return out


def scan(path):
    """返回第一类残迹：[(行号, 字节值, 偏移)]。

    0x0D 分两种：紧跟 0x0A 的是 CRLF 行尾（归 .gitattributes 与「换行符规范」，
    不归本脚本，跳过不报）；孤立的 0x0D 才是 "\\r" 被吃成回车后的残迹
    （\\rvert 之类），必须报。2026-10-27 补：此前 0x0D 完全不在检测面内，
    \\rvert 撕裂因此整批漏检。
    """
    try:
        data = open(path, 'rb').read()
    except OSError:
        return []
    hits = []
    line = 1
    for i, byte in enumerate(data):
        if byte == 0x0A:
            line += 1
            continue
        if byte in HARD_FAIL:
            if byte == 0x0D and i + 1 < len(data) and data[i + 1] == 0x0A:
                continue
            hits.append((line, byte, i))
    return hits


def scan_tears(path):
    """返回第二类残迹：[(行号, 行首余部)]，双条件交叉降误报。"""
    try:
        text = open(path, encoding='utf-8').read()
    except (OSError, UnicodeDecodeError):
        return []
    lines = text.split('\n')
    hits = []
    for idx in range(1, len(lines)):
        cur = lines[idx]
        prev = lines[idx - 1]
        if '`' in cur or cur.rstrip().endswith('……') or prev.rstrip().endswith('……'):
            continue
        head = cur.lstrip()
        token = next((r for r in REMNANTS if head.startswith(r)), None)
        if token is None:
            continue
        if prev.count('$') % 2 == 1:
            hits.append((idx + 1, token))
    return hits


SPLIT_MARKERS = ('）', '）。', '，', '、', '」', '』', ']]', '））')


def scan_splits(path):
    """返回第三类残迹：[(行号, 行首片段)]，段落被空行拆开、续接成分跑到下一段行首。

    判据：当前行非空、前一行为空行、当前行以续接符号开头。这类残部没有控制字符、
    没有 $ 计数异常，前两类都查不到，只有人工阅读才看得见（2026-11-11 立，源于
    语言总纲三段交付漂出列表与《时空的持续创生》定理一括号错位四处实测）。
    """
    try:
        text = open(path, encoding='utf-8').read()
    except (OSError, UnicodeDecodeError):
        return []
    lines = text.split('\n')
    hits = []
    for idx in range(1, len(lines)):
        cur = lines[idx]
        prev = lines[idx - 1]
        if not cur.strip() or prev.strip():
            continue
        head = cur.lstrip()
        if head.startswith(('|', '```', '    ')) or '`' in head[:20]:
            continue
        token = next((m for m in SPLIT_MARKERS if head.startswith(m)), None)
        if token:
            hits.append((idx + 1, token))
    return hits


def scan_bare(path):
    """返回第五类残迹：[(行号, 命令名, 片段)]，$...$ 内出现裸命令名。"""
    try:
        text = open(path, encoding='utf-8').read()
    except (OSError, UnicodeDecodeError):
        return []
    hits = []
    for idx, line in enumerate(text.split('\n'), 1):
        if '`' in line:
            continue
        for m in INLINE_MATH.finditer(line):
            raw = m.group(1)
            # 先查被排除规则遮住的位置：\mathrm{theta} 这类写法会让命令名整个逃检。
            # \mathrm{frac} 是作者风格（正体 frac 表小数部分），不算残部。
            for am in ARG_CONTENT.finditer(raw):
                v = am.group(1).strip()
                # \mathrm{} 里合法出现的是正体文字与函数名（frac/exp/int/log/tr 等），
                # 真正可疑的是希腊字母与结构命令（theta/partial/nabla/sqrt 写进去）
                if v in RM_SUSPECT:
                    hits.append((idx, v, raw[:60]))
                    break
            body = ARG_SAFE.sub('', raw)
            body = RM_SAFE.sub('', body)
            body = ESC_NAME.sub('', body)
            body = PLACEHOLDER.sub('', body)
            for mm in BARE_RE.finditer(body):
                if mm.start() > 0 and body[mm.start() - 1] == '_':
                    continue
                hits.append((idx, mm.group(1), body[:60]))
                break
    return hits


def repair(path):
    """把第一类残迹按确定性逆变换还原，返回修复处数。

    含 CRLF 的文件一律拒绝修复并返回 -1：那种文件的 0x0D 是行尾符而非被吃掉的
    "\\r"，按逆变换改成字面 "\\r" 会把整个文件毁掉。行尾符问题归 gitattributes
    与「换行符规范」处置，不归本脚本。
    """
    data = open(path, 'rb').read()
    if b'\r\n' in data:
        return -1
    out = bytearray()
    fixed = 0
    for byte in data:
        if byte in INVERSE:
            out.extend(INVERSE[byte])
            fixed += 1
        else:
            out.append(byte)
    if fixed:
        open(path, 'wb').write(bytes(out))
    return fixed


def report(bad, tears, fixed, applied, bare=None, splits=None):
    if not bad and not tears and not bare and not splits:
        return 0
    print('=' * 68)
    if bad:
        print('命中控制字符（多为反斜杠加 t/v/f/b/a 被误解释的产物）')
    print('=' * 68)
    for f, hits in bad:
        print('\n%s  (%d 处)' % (f, len(hits)))
        for line, byte, pos in hits[:8]:
            print('  行 %d  字节 0x%02X  (偏移 %d)' % (line, byte, pos))
        if len(hits) > 8:
            print('  ... 另有 %d 处' % (len(hits) - 8))
    if tears:
        print('\n疑似换行撕裂（行首余部 + 上一行 $ 计数为奇数，须人工并回）：')
        for f, hits in tears:
            print('  %s：%s' % (f, ', '.join('行 %d（%s）' % (ln, tok) for ln, tok in hits[:8])))
    if bare:
        print('\n$...$ 内出现裸命令名（反斜杠被整个吞掉，无控制字符，前四类查不到）：')
        for f, hits in bare:
            print('  %s  (%d 处)' % (f, len(hits)))
            for line, cmd, frag in hits[:8]:
                print('    行 %d  「%s」  片段：%s' % (line, cmd, frag))
            if len(hits) > 8:
                print('    ... 另有 %d 处' % (len(hits) - 8))
        print('  修法：补回反斜杠（partial -> \\partial）。')
    if splits:
        print('\n段落被空行拆开（续接成分跑到下一段行首，无控制字符，前五类都查不到，须人工并回）：')
        for f, hits in splits:
            print('  %s：%s' % (f, ', '.join('行 %d（%s）' % (ln, tok) for ln, tok in hits[:8])))
    if fixed:
        if applied:
            print('\n第一类残迹已修复 %d 处（TAB -> \\t 等确定性逆变换）。' % fixed)
        else:
            print('\n可自动修复 %d 处（第一类）；加 --apply 落盘。' % fixed)
    print('\n预防：含反斜杠的文本一律用 r-string，或改用 Edit/Write 工具落盘。')
    return 1


def main(argv):
    use_all = '--all' in argv
    use_dirty = '--dirty' in argv
    do_fix = '--fix' in argv
    apply = '--apply' in argv
    files = []
    if '--files' in argv:
        idx = argv.index('--files')
        files = [a for a in argv[idx + 1:] if not a.startswith('--')]
    elif use_all:
        files = tracked_md()
    elif use_dirty:
        files = dirty_md()
    else:
        files = staged_md()
    if not files:
        return 0
    bad, tears, fixed, bare, splits = [], [], 0, [], []
    for f in files:
        if not f.endswith('.md'):
            continue
        hits = scan(f)
        if hits:
            if do_fix:
                n = repair(f) if apply else len(hits)
                if n < 0:
                    print('  拒绝自动修复（含 CRLF 行尾）：%s' % f)
                    n = 0
                fixed += max(n, 0)
                hits = scan(f)
            if hits:
                bad.append((f, hits))
        # 撕裂扫描不再限于 --all：--files 与 --dirty 也要扫，
        # 否则指定文件模式下 \rvert 这类撕裂完全看不见。
        th = scan_tears(f)
        if th:
            tears.append((f, th))
        bh = scan_bare(f)
        if bh:
            bare.append((f, bh))
        sh = scan_splits(f)
        if sh:
            splits.append((f, sh))
    return report(bad, tears, fixed, apply, bare, splits)


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
