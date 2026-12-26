"""Show the test holdout cases (visible own value) for weight/dims under rule F6 and B+BMC+pack, own vs sibling values;
and compare current submission packaging_type with sibling packaging_type on masked/nospec rows."""
import sys, json; sys.path.insert(0, __import__('os').path.dirname(__file__))
from common import *
from collections import defaultdict, Counter
u=prep(load(UNL)); t=prep(load(TEST))
pool=pd.concat([u,t],ignore_index=True); off=len(u)
sub=pd.read_csv(SUB,dtype=str,keep_default_na=False).set_index('article_id')
def run(name,kf,J=0):
    groups=defaultdict(list); pk=[kf(r) for r in pool.itertuples()]
    for i,k in enumerate(pk):
        if k is not None: groups[k].append(i)
    print('\n###',name)
    pt=Counter()
    for ti in range(len(t)):
        i=off+ti; k=pk[i]
        if k is None: continue
        sibs=[j for j in groups[k] if j!=i and jacc(pool.stem[i],pool.stem[j])>=J]
        own=t['at'][ti]
        c=[j for j in sibs if 'weight' in pool['at'][j] or 'height' in pool['at'][j]]
        if c and ('weight' in own or 'height' in own):
            j=max(c,key=lambda j:(jacc(pool.stem[i],pool.stem[j]),-abs(int(pool.record_id[i])-int(pool.record_id[j]))))
            g=lambda d:'/'.join(d.get(x,'-') for x in ('weight','height','width','depth'))
            print(f"  {t['Product Name'][ti][:55]:55s} own {g(own):22s} sib {g(pool['at'][j]):22s} {pool['Product Name'][j][:45]}")
        # packaging type vs submission
        c=[j for j in sibs if 'packaging_type' in pool['at'][j]]
        if c and 'packaging_type' not in own:
            j=max(c,key=lambda j:(jacc(pool.stem[i],pool.stem[j]),-abs(int(pool.record_id[i])-int(pool.record_id[j]))))
            try: sp=(json.loads(sub.at[t.record_id[ti],'product_specifications']).get('packaging_type') or '').lower().strip()
            except: sp=''
            sv=pool['at'][j]['packaging_type']
            pt['agree' if sp==sv else ('sub_empty' if not sp else 'differ')]+=1
            if sp and sp!=sv and pt['differ']<=8: print('    PKG differ: sub=',sp,' sib=',sv,'|',t['Product Name'][ti][:60])
    print('  packaging_type sub vs sibling (rows without visible own value):',dict(pt))
run('F6',lambda r: r.f6 or None)
run('B+BMC+pack',lambda r: (r.bl,r.T_BMC,r.ps) if r.ps else None)
