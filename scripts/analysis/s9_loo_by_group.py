"""LOO (rule F6, nearest sibling) exact-hit rate for weight and height by category_group, unlabelled_data; plus the category_group mix of
test rows that would receive an F6 prediction. Explains LOO (0.58) vs test holdout (0/7) gap for weight."""
import sys; sys.path.insert(0, __import__('os').path.dirname(__file__))
from common import *
from collections import defaultdict, Counter
u=prep(load(UNL)); t=prep(load(TEST))
g=defaultdict(list)
for j,f in enumerate(u.f6):
    if f: g[f].append(j)
S=defaultdict(Counter)
for i in range(len(u)):
    f=u.f6[i]
    if not f: continue
    for x in ('weight','height'):
        c=[j for j in g[f] if j!=i and x in u['at'][j]]
        if c and x in u['at'][i]:
            j=max(c,key=lambda j:(jacc(u.stem[i],u.stem[j]),-abs(int(u.record_id[i])-int(u.record_id[j]))))
            S[u.category_group[i]][x+'_n']+=1; S[u.category_group[i]][x+'_eq']+=u['at'][i][x]==u['at'][j][x]
rows=sorted(S.items(),key=lambda kv:-kv[1]['weight_n'])
print(f"{'category_group':28s}{'w_n':>6s}{'w_acc':>7s}{'h_n':>6s}{'h_acc':>7s}")
for k,c in rows[:14]:
    print(f"{k[:28]:28s}{c['weight_n']:6d}{(c['weight_eq']/c['weight_n'] if c['weight_n'] else 0):7.2f}{c['height_n']:6d}{(c['height_eq']/c['height_n'] if c['height_n'] else 0):7.2f}")
tg=Counter(t.category_group[i] for i in range(len(t)) if t.f6[i] and any('height' in u['at'][j] or 'weight' in u['at'][j] for j in g.get(t.f6[i],[])))
print('\nTest rows with an F6 unlabelled sibling carrying weight/height, by category_group:',tg.most_common(10))
