# -*- coding: utf-8 -*-
"""从审查代理报告批量提取存疑项，按篇归档并带内链，生成存疑清单 Markdown。

本脚本固化了三个实战踩坑的修正：
1. 按条目边界（行首编号 / 字段列表项）切分，而非按"疑点"位置——否则下一条的"位置/原文"串进上一条。
2. 只切全角｜，半角 | 是 LaTeX 范数（\\vert / 绝对值），切开会破坏公式。
3. 标题归一化先剥 .md、剥路径、识别三位编号，再匹配全库论文（而非仅匹配记了存疑计数的篇）。

用法：
  python doubts_extract.py --agents <代理报告根> --out <输出.md>
  python doubts_extract.py --agents <根> --progress <进度表> --out <输出.md> --date 'YYYY-MM-DD HH:MM:SS'
  # 审 wiki（进度表缺失时用 wiki/ 枚举词条名，自动跳过 README.md）：
  python doubts_extract.py --agents <根> --dir wiki --out <输出.md>
"""
import os, re, glob, difflib, argparse, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))


def norm(s):
    s = re.sub(r'\.md$', '', s).replace('\\', '/').split('/')[-1]
    return re.sub(r'[\s\-—－:：（）()《》、,，。·_\u200b]', '', s).lower()


def fmt(block):
    """保留原始行结构，只切分全角｜、清孤立 ** 与孤立 -。"""
    out = []
    for raw in block.split(chr(10)):
        line = raw.strip()
        line = re.sub(r'^\-\s+', '', line)
        line = re.sub(r'^\d+[\.、]\s+', '', line)
        line = line.replace('\u00b7', '*')
        for u, tex in ((u'\u2192', r'$\to$'), (u'\u2260', r'$\ne$'),
                       (u'\u03b3', r'$\gamma$'), (u'\u03b8', r'$\theta$')):
            line = line.replace(u, tex)
        if not line or line == '-':
            continue
        for seg in re.split(r'\s*\uff5c\s*', line):
            seg = seg.strip().strip('*').strip()
            if seg:
                out.append(seg)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--agents', required=True, help='代理 output.txt 所在根目录')
    ap.add_argument('--progress', default=os.path.join('_tools', '_math_audit_progress.md'),
                    help='进度表，用于篇名->编号映射')
    ap.add_argument('--out', required=True, help='输出清单路径（相对工作区根）')
    ap.add_argument('--date', default='', help='头部日期（精确到时分秒）')
    ap.add_argument('--dir', default='论文初稿',
                    help='篇名目录（相对工作区根），进度表缺失时用它枚举；审 wiki 传 wiki')
    ap.add_argument('--force', action='store_true', help='允许覆盖已存在的输出清单（默认拒绝）')
    args = ap.parse_args()

    out_pre = args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out)
    if os.path.exists(out_pre) and not args.force:
        sys.exit('输出清单已存在：%s（加 --force 允许覆盖）' % args.out)

    # 全库论文名 -> 编号
    papers = {}
    prog = args.progress if os.path.isabs(args.progress) else os.path.join(ROOT, args.progress)
    if os.path.exists(prog):
        for line in open(prog, encoding='utf-8'):
            if line.startswith('| '):
                p = [x.strip() for x in line.split('|')]
                if len(p) >= 6 and p[1].isdigit():
                    papers[p[1]] = p[3].replace('.md', '')
    else:
        d = os.path.join(ROOT, args.dir)
        names = sorted(x for x in os.listdir(d) if x.endswith('.md') and x != 'README.md')
        for i, f in enumerate(names, 1):
            papers['%03d' % i] = f[:-3]
    nmap = {norm(f): n for n, f in papers.items()}

    FAKE = {'确认的数学错误', '存疑项', '结论', '摘要', '审查方法说明',
            '核查结论', '逐式审查结果', '数学审查结果'}

    def match_num(pname):
        if not pname or pname in FAKE:
            return None
        # 剥三位编号前缀；名字优先匹配（编号可能与另一目录的编号撞号，如 wiki 与论文），
        # 只有名字匹配不上时才用编号兜底，避免"001.康普顿波长"被错归到编号 001 的 FK链。
        mn = re.match(r'^(\d{3})(?:\s|$|[.、])\s*', pname)
        num_hint = mn.group(1) if mn else None
        name = pname[mn.end():] if mn else pname
        np = norm(name)
        if np in nmap:
            return nmap[np]
        best = difflib.get_close_matches(np, list(nmap), n=1, cutoff=0.68)
        if best:
            return nmap[best[0]]
        if num_hint and num_hint in papers:
            return num_hint
        return None

    BOUND = re.compile(r'(?m)^(?:\s*)(\d+[\.、]\s+|[-*]\s+(?=疑点|位置|原文|可信度|说明|为什么不确定))')
    # agents 路径绝对化：否则从非工作区 cwd 调用时 glob 相对 cwd 解析，静默产出空清单
    ag = args.agents if os.path.isabs(args.agents) else os.path.join(ROOT, args.agents)
    all_reports = glob.glob(os.path.join(ag, '**', 'output.txt'), recursive=True)
    files = [f for f in all_reports
             if ('确认的数学错误' in open(f, encoding='utf-8', errors='replace').read()
                 or '确认错误' in open(f, encoding='utf-8', errors='replace').read())]
    if not files:
        print('WARN 在 %s 找到 %d 份报告，但无一份含"确认的数学错误/确认错误"，'
              '提取 0 条——确认 --agents 指向本次审查的代理报告' % (ag, len(all_reports)))
    by_paper = {}
    unmatched = []
    for fp in files:
        t = open(fp, encoding='utf-8', errors='replace').read()
        if '疑点' not in t:
            continue
        # wiki 词条名短（2-8 字），论文名长；标题阈值随对象类型放宽
        min_len = 2 if args.dir == 'wiki' else 8
        heads = [(m.start(), re.sub(r'\.md$', '', m.group(1).strip().strip('*').strip()))
                 for m in re.finditer(r'^###\s+([^\n]{2,90})$', t, re.M)]
        heads = [(pos, h) for pos, h in heads if h not in FAKE and not h.startswith('第')
                 and '核对结果' not in h and '逐式' not in h and len(h) >= min_len]
        bounds = [m.start() for m in BOUND.finditer(t)]
        for k, s0 in enumerate(bounds):
            e0 = bounds[k+1] if k+1 < len(bounds) else len(t)
            cands = [(pos, h) for pos, h in heads if pos < s0]
            num = match_num(cands[-1][1]) if cands else None
            if not num:
                unmatched.append((os.path.basename(fp), cands[-1][1] if cands else '(无标题)'))
                continue
            block = t[s0:e0].strip()
            if '疑点' not in block:
                continue
            mc = re.search(r'(?m)^\s*(?:\*\*)?结论[：:\*]*', block)
            if mc:
                block = block[:mc.start()]
            block = re.sub(r'\n{3,}', chr(10)*2, block).strip()
            if len(block) > 2600:
                block = block[:2600] + '…（截断）'
            key = re.sub(r'\s', '', block)[:180]
            by_paper.setdefault(num, [])
            if any(re.sub(r'\s', '', b)[:180] == key for b in by_paper[num]):
                continue
            by_paper[num].append(block)

    L = ['# 论文数学审查存疑项清单', '']
    if args.date:
        L += ['日期：' + args.date, '']
    L += ['## 摘要', '',
          '本清单汇总数学审查中登记但未改动的存疑项，逐条保留位置、疑点与理由。存疑不等于错误：疑点依赖文中未给出的外部定义、口径、脚本内部精度或额外假设，无法在篇内独立复现，故不计入已修正错误，也不改动正文。', '',
          '**关键词**：数学审查；存疑项；疑点；可复算性', '',
          '## 一、逐篇存疑清单', '']
    for num in sorted(by_paper):
        L.append('### 第 %s 篇 [[%s]]（%d 条）' % (num, papers.get(num, '?'), len(by_paper[num])))
        L.append('')
        for j, txt in enumerate(by_paper[num], 1):
            L.append('- **条目 %d**' % j)
            for seg in fmt(txt):
                L.append('  - ' + seg)
        L.append('')
    # 必备节，避免 check_discipline 报"缺参考文献"
    L += ['## 参考文献', '',
          '[1] 数学审查总结报告（同批次）：审查方法与已修正错误清单。',
          '[2] `_tools/_math_audit_progress.md`：逐篇状态与存疑计数。', '']
    out = args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, 'w', encoding='utf-8', newline='').write(chr(10).join(L))
    print('提取 %d 篇 %d 条 -> %s' % (
        len(by_paper), sum(len(v) for v in by_paper.values()), args.out))
    if unmatched:
        print('WARN %d 条存疑因篇名未匹配被跳过（可检查 --dir 是否对应、标题是否在库）：' % len(unmatched))
        for rp, title in unmatched[:10]:
            print('  %s: %s' % (rp[:24], title[:40]))


if __name__ == '__main__':
    main()
