"""Leave-one-out inside unlabelled_data: predict each row's spec atoms (Weight/Height/Width/Depth/Packaging Type/Recyclable/Certifications)
from its best sibling under several matching rules, and measure exact-match hit rates.
Candidate choice: among other rows sharing the rule key AND having the atom, pick max stem-token Jaccard, tie -> smallest |record_id diff|.
Metrics per rule x atom:
  n_pred  = rows (all 13,864 eligible queries) for which a sibling supplies the atom
  q_has   = of those, rows whose own spec has the atom
  exact   = of q_has, sibling value == own value (numbers normalised with %g, so '82'=='82.0')
  prec_all= exact / n_pred  (treats 'query has no value' as a false positive)
  recall  = exact / (#rows in unlabelled that have the atom)
"""
import sys, json; sys.path.insert(0, __import__('os').path.dirname(__file__))
from common import *
from collections import defaultdict
u=prep(load(UNL))
u=u.reset_index(drop=True)
RULES={
 'F6 same 6-digit family id (9-digit ids)': lambda r: r.f6 or None,
 'B+BMC+pack': lambda r: (r.bl,r.T_BMC,r.ps) if r.ps else None,
 'B+BMC+pack+VOLUME': lambda r: (r.bl,r.T_BMC,r.ps,r.vol) if (r.ps and r.vol) else None,
 'B+VOLUME': lambda r: (r.bl,r.vol) if r.vol else None,
 'B+BMC+VOLUME': lambda r: (r.bl,r.T_BMC,r.vol) if r.vol else None,
 'B+BMC+pack, stem J>=0.5': lambda r: (r.bl,r.T_BMC,r.ps) if r.ps else None,
 'F6 + same VOLUME': lambda r: (r.f6,r.vol) if (r.f6 and r.vol) else None,
}
tot={a:sum(a in d for d in u['at']) for a in ATOMS}
print('rows with atom in unlabelled:',tot)
res={}
for rn,kf in RULES.items():
    groups=defaultdict(list)
    keys=[kf(r) for r in u.itertuples()]
    for i,k in enumerate(keys):
        if k is not None: groups[k].append(i)
    stats={a:[0,0,0] for a in ATOMS}; all3=[0,0,0]; anysib=0
    for i,k in enumerate(keys):
        if k is None: continue
        sibs=[j for j in groups[k] if j!=i]
        if rn.endswith('J>=0.5'): sibs=[j for j in sibs if jacc(u.stem[i],u.stem[j])>=0.5]
        if not sibs: continue
        anysib+=1
        def best(cands):
            return max(cands,key=lambda j:(jacc(u.stem[i],u.stem[j]),-abs(int(u.record_id[i])-int(u.record_id[j]))))
        own=u['at'][i]
        for a in ATOMS:
            c=[j for j in sibs if a in u['at'][j]]
            if not c: continue
            j=best(c); v=u['at'][j][a]
            s=stats[a]; s[0]+=1
            if a in own:
                s[1]+=1; s[2]+= (own[a]==v)
        c=[j for j in sibs if all(x in u['at'][j] for x in ('height','width','depth'))]
        if c:
            j=best(c); all3[0]+=1
            if all(x in own for x in ('height','width','depth')):
                all3[1]+=1; all3[2]+= all(own[x]==u['at'][j][x] for x in ('height','width','depth'))
    res[rn]=(anysib,stats,all3)
    print('\n##',rn,'| queries with >=1 sibling:',anysib)
    print(f"{'atom':16s}{'n_pred':>8s}{'q_has':>8s}{'exact':>8s}{'acc|has':>9s}{'prec_all':>9s}{'recall':>8s}")
    for a,(n,h,e) in stats.items():
        print(f"{a:16s}{n:8d}{h:8d}{e:8d}{(e/h if h else 0):9.3f}{(e/n if n else 0):9.3f}{(e/tot[a] if tot[a] else 0):8.3f}")
    n,h,e=all3
    print(f"{'H,W,D all equal':16s}{n:8d}{h:8d}{e:8d}{(e/h if h else 0):9.3f}{(e/n if n else 0):9.3f}")
json.dump({k:[v[0],v[1],v[2]] for k,v in res.items()},open('results/analysis/loo_results.json','w'),indent=1)
