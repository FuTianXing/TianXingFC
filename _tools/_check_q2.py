# -*- coding: utf-8 -*-
p='_tools/_wiki_fix_g36_50.py'
for i,l in enumerate(open(p,encoding='utf-8').read().splitlines(),1):
    cnt=0;k=0
    while k<len(l):
        if l[k]==chr(92): k+=2;continue
        if l[k]==chr(39): cnt+=1
        k+=1
    if cnt%2: print(i,cnt,l[:110])
