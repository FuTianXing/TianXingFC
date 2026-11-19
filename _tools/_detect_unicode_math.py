# -*- coding: utf-8 -*-
import re, sys
pat = re.compile('[ℏ∫∑∏√≈≠≤≥∞∂∇→←⇒⇔·×÷±°µΩÅαβγδθλμνπρστφχψωΓΔΣΦΨΩΠ]')
p = sys.argv[1]
for n, l in enumerate(open(p, encoding='utf-8').read().splitlines(), 1):
    hits = sorted(set(pat.findall(l)))
    if hits:
        print(n, [(c, hex(ord(c))) for c in hits])
