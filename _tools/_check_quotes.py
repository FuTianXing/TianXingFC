# -*- coding: utf-8 -*-
p = '_tools/_doubt_verdicts.py'
for i, l in enumerate(open(p, encoding='utf-8').read().splitlines(), 1):
    cnt = 0
    k = 0
    while k < len(l):
        if l[k] == chr(92):  # backslash
            k += 2; continue
        if l[k] == chr(39):  # single quote
            cnt += 1
        k += 1
    if cnt % 2 == 1:
        print(i, cnt, l[:100])
