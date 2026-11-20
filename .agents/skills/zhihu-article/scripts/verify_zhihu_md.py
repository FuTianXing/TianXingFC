# -*- coding: utf-8 -*-
"""verify_zhihu_md.py —— 校验知乎转写结果的完整性。

用法: python verify_zhihu_md.py <article.html> <out.md>

四项检查：公式逐条对齐、$ 配对、格式残留、段落数对照。
退出码 0 表示全部通过，1 表示有未通过项。
"""
import html as htmllib
import re
import sys

from bs4 import BeautifulSoup


def norm(t):
    return re.sub(r'\s+', ' ', htmllib.unescape(t or '')).strip()


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(2)
    src, md_path = sys.argv[1], sys.argv[2]

    soup = BeautifulSoup(open(src, encoding='utf-8').read(), 'lxml')
    art = soup.find('article') or soup.body
    body = art.select_one('div.RichText') or art.select_one('span.RichText') or art

    html_tex = [norm(sp.get('data-tex')) for sp in body.select('.ztext-math')]
    html_tex = [t for t in html_tex if t]
    md = open(md_path, encoding='utf-8').read()
    flat = re.sub(r'\s+', ' ', md)

    ok = True

    # 1. 公式逐条对齐
    display_tex = [norm(m.group(1)) for m in re.finditer(r'\$\$(.+?)\$\$', md, re.S)]
    inline_src = re.sub(r'\$\$.+?\$\$', '', md, flags=re.S)
    inline_tex = [norm(m.group(1)) for m in re.finditer(r'\$([^$\n]+?)\$', inline_src)]
    md_tex = display_tex + inline_tex
    missing = [t for t in html_tex if t not in flat]
    print('公式: HTML %d 条 | MD %d 条（独立 %d / 行内 %d）' %
          (len(html_tex), len(md_tex), len(display_tex), len(inline_tex)))
    if missing:
        ok = False
        print('  [FAIL] 缺失 %d 条：' % len(missing))
        for t in missing[:5]:
            print('    ', t[:90])
    if len(html_tex) != len(md_tex):
        ok = False
        print('  [FAIL] 条数不等')

    # 2. $ 配对
    dollars = md.count('$')
    if dollars % 2:
        ok = False
        print('[FAIL] $ 计数为奇：%d' % dollars)
    else:
        print('定界符: $ 共 %d 个，配对正常' % dollars)

    # 3. 残留
    checks = [
        (r'<[a-zA-Z/][^>]*>', 'HTML 标签'),
        (r'&[a-z]+;', 'HTML 实体'),
        (r'[\u200b\u200c\u200d\ufeff]', '零宽字符'),
        (r'\n{3,}', '连续空行'),
        (r'\t', '制表符'),
        (r'zhida\.zhihu\.com', '知乎站内搜索链接'),
    ]
    residue = []
    for pat, label in checks:
        hits = re.findall(pat, md)
        if hits:
            ok = False
            residue.append('%s %d 处' % (label, len(hits)))
    print('残留: ' + ('无' if not residue else '；'.join(residue)))

    # 4. 段落数对照（独立公式块在 HTML 里独占 p，MD 侧计入后再比）
    html_p = len([p for p in body.find_all('p') if p.get_text(strip=True)])
    parts = md.split('\n\n')
    md_display = [p for p in parts if p.strip().startswith('$$')]
    md_paras = [p for p in parts
                if p.strip() and not p.startswith('$$') and not p.startswith('#')
                and not p.startswith('>') and not p.startswith('|')
                and not p.startswith('---') and p.strip() != '---']
    md_total = len(md_paras) + len(md_display)
    print('段落: HTML 非空 p %d | MD %d（文本 %d + 独立公式 %d）' %
          (html_p, md_total, len(md_paras), len(md_display)))
    if html_p and md_total < html_p * 0.9:
        print('  [WARN] MD 段落数明显偏少，逐段核对是否合并或丢失')

    print('结论: ' + ('通过' if ok else '未通过'))
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
