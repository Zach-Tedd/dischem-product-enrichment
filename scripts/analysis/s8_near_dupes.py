"""Near-duplicates: pairs with same brand + same pack size + identical name stem tokens (Jaccard = 1.0), i.e. names that differ only by
case/punctuation/size formatting. (a) In unlabelled: how often do such pairs share exact Weight/H/W/D? (b) How many test rows have such a twin?"""
import sys; sys.path.insert(0, __import__('os').path.dirname(__file__))
from common import *
from collections import defaultdict, Counter
u=prep(load(UNL)); t=prep(load(TEST))
key=lambda r:(r.bl,r.ps,' '.join(sorted(r.stem)))
g=defaultdict(list)
for j,r in enumerate(u.itertuples()):
    if r.ps: g[key(r)].append(j)
st=Counter()
for k,js in g.items():
    for a in js:
        for b in js:
            if a<b:
                st['pairs']+=1
                for x in ('weight','height','width','depth'):
                    if x in u['at'][a] and x in u['at'][b]:
                        st[x+'_both']+=1; st[x+'_eq']+= u['at'][a][x]==u['at'][b][x]
print('(a) unlabelled twin pairs:',dict(st))
n=0; ex=[]
for r in t.itertuples():
    if r.ps and g.get(key(r)):
        n+=1
        if len(ex)<8: ex.append((r._3[:60], u['Product Name'][g[key(r)][0]][:60]))
print('(b) test rows with an unlabelled twin:',n)
for e in ex: print('   ',e)
