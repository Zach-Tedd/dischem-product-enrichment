"""Apply sibling rules to the 1,157 test rows.
Source pool = unlabelled rows (all spec atoms) + other test rows (visible, non-[MASKED] atoms only).
Per test row and atom, status: visible (own value shown -> used as HOLDOUT validation), masked (key present, value [MASKED] -> reference surely has a value),
spec_nokey (spec table shown but key absent -> reference very likely has no spec value), nospec (no spec table at all).
Counts candidate predictions per status and the exact-match rate on the visible holdout."""
import sys, json; sys.path.insert(0, __import__('os').path.dirname(__file__))
from common import *
from collections import defaultdict, Counter
u=prep(load(UNL)); t=prep(load(TEST))
u['src']='unl'; t['src']='test'
pool=pd.concat([u,t],ignore_index=True)
sub=pd.read_csv(SUB,dtype=str,keep_default_na=False).set_index('article_id')
RULES={
 'F6': lambda r: r.f6 or None,
 'F6+VOL': lambda r: (r.f6,r.vol) if (r.f6 and r.vol) else None,
 'B+BMC+pack+VOL': lambda r: (r.bl,r.T_BMC,r.ps,r.vol) if (r.ps and r.vol) else None,
 'B+BMC+pack': lambda r: (r.bl,r.T_BMC,r.ps) if r.ps else None,
 'B+BMC+pack,J>=.5': lambda r: (r.bl,r.T_BMC,r.ps) if r.ps else None,
}
KEY={'weight':'Weight','height':'Height','width':'Width','depth':'Depth','packaging_type':'Packaging Type','recyclable':'Recyclable Packaging','certifications':'Certifications'}
def status(spec,a):
    k=KEY[a]
    if not spec: return 'nospec'
    if k not in spec: return 'spec_nokey'
    return 'masked' if spec[k]=='[MASKED]' else 'visible'
def sub_has(rid,a):
    try: v=sub.at[rid, {'weight':'weight','height':'dimensions','width':'dimensions','depth':'dimensions'}.get(a,'product_specifications')]
    except KeyError: return False
    try:o=json.loads(v)
    except: return False
    if a=='weight': return bool(str(o.get('value','')).strip())
    if a in('height','width','depth'): return bool(str(o.get(a,'')).strip())
    if a=='packaging_type': return bool(o.get('packaging_type'))
    oth=[x for x in o.get('other',[]) if isinstance(x,dict)]
    if a=='recyclable': return any('recycl' in x.get('attribute','').lower() for x in oth)
    if a=='certifications': return any('certif' in x.get('attribute','').lower() for x in oth)
out={}
for rn,kf in RULES.items():
    groups=defaultdict(list)
    pk=[kf(r) for r in pool.itertuples()]
    for i,k in enumerate(pk):
        if k is not None: groups[k].append(i)
    off=len(u)
    C=Counter(); V=Counter(); rows_any=set(); rows_unl=set(); rows_test=set()
    for ti in range(len(t)):
        i=off+ti; k=pk[i]
        if k is None: continue
        sibs=[j for j in groups[k] if j!=i]
        if rn.endswith('J>=.5'): sibs=[j for j in sibs if jacc(pool.stem[i],pool.stem[j])>=0.5]
        if not sibs: continue
        rows_any.add(ti)
        if any(j<off for j in sibs): rows_unl.add(ti)
        if any(j>=off for j in sibs): rows_test.add(ti)
        spec=t.spec[ti]; rid=t.record_id[ti]
        for a in KEY:
            c=[j for j in sibs if a in pool['at'][j]]
            if not c: continue
            j=max(c,key=lambda j:(jacc(pool.stem[i],pool.stem[j]),-abs(int(pool.record_id[i])-int(pool.record_id[j]))))
            st=status(spec,a)
            C[(a,st)]+=1
            if st in('masked','nospec') and not sub_has(rid,a): C[(a,st+'_subempty')]+=1
            if st=='visible':
                V[(a,'n')]+=1; V[(a,'hit')]+= (t['at'][ti][a]==pool['at'][j][a])
    print('\n##',rn,'| test rows with >=1 sibling: any',len(rows_any),' in unlabelled',len(rows_unl),' in test',len(rows_test))
    print(f"{'atom':15s}{'visible':>8s}{'hit':>6s}{'rate':>7s}{'masked':>8s}{'m_subE':>8s}{'nospec':>8s}{'n_subE':>8s}{'spec_nokey':>11s}")
    for a in KEY:
        n=V[(a,'n')];h=V[(a,'hit')]
        print(f"{a:15s}{n:8d}{h:6d}{(h/n if n else 0):7.2f}{C[(a,'masked')]:8d}{C[(a,'masked_subempty')]:8d}{C[(a,'nospec')]:8d}{C[(a,'nospec_subempty')]:8d}{C[(a,'spec_nokey')]:11d}")
    out[rn]={'rows_any':len(rows_any),'rows_unl':len(rows_unl),'rows_test':len(rows_test),'C':{f'{a}|{s}':v for (a,s),v in C.items()},'V':{f'{a}|{s}':v for (a,s),v in V.items()}}
json.dump(out,open('results/analysis/test_apply.json','w'),indent=1)
# test status totals
tot=Counter((a,status(s,a)) for s in t.spec for a in KEY)
print('\nTest status totals:',{f'{a}|{s}':v for (a,s),v in sorted(tot.items())})
print('test 9-digit ids:',(t.f6!='').sum(),' unl 9-digit ids:',(u.f6!='').sum(), ' test pack parsed:',(t.ps!='').sum())
