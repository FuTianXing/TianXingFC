# -*- coding: utf-8 -*-
"""幂等修正脚本模板。复制本文件到 _tools/_math_audit_fix_b<N>.py 后填锚点与新值。

实战纪律（本工作区多批验证）：
- 含 LaTeX/反斜杠一律用 Write/Edit 落盘，禁 bash 内联（命令通道会把 \\theta 的 \\t 变 TAB）。
- r-string 内含 ASCII 单引号（如 k'、V''）时改用双引号 r"..." 包裹，否则语法错。
- 跨行文本用 N = chr(10) 拼接，不在命令通道传换行。
- 锚点取短子串，避开公式末尾 ,$$ / .$$ 等易变字符；rep 会打印 count，>1 时人工确认。
- 幂等：old 不在而 new 在则 SKIP；两者都不在则断言失败。
"""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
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
            if entry.split(N)[0] in s:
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


# ==================== 在此填正文修正 ====================
# S = r'论文初稿/<文件名>.md'
# rep(S, r'旧片段', r'新片段')
# 注意：新片段里含 $ 与反斜杠用 r-string；含单引号 ' 用 r"..."。
# ==================== 在此填修订记录 ====================
# append_rec(r'修订记录/<来源>-修订记录.md', [r'<来源裸名>', r'论文初稿/<来源>'],
#     N.join([r'- **YYYY-MM-DD 数学审查订正：事件名**（触发：...）',
#             r'    - 要点（旧值→新值、复算依据）', r'']))
# 或 newfile(...) + add_pointer(S, '<档案裸名>')

print('==== 模板：填入锚点后运行 ====')
