"""(a) Storage / ingredients via siblings: extract the 'Storage:' sentence and 'Ingredients:' block from Product Description
   (regex below). LOO in unlabelled: nearest sibling (F6, then B+BMC+pack) exact-equal rate (lower-cased, whitespace-collapsed).
   Test: rows with no own storage/ingredient text but a sibling (unlabelled or test) that has one, and the current submission empty.
(b) Template simulation: apply F6 -> B+BMC+pack best-sibling (pool = unlabelled) to the 14 template rows and score weight/dims atoms vs answers."""
import sys, json; sys.path.insert(0, __import__('os').path.dirname(__file__))
from common import *
from collections import defaultdict, Counter
STO=re.compile(r'Storage:\s*(.+?)(?:\n|$)',re.I); ING=re.compile(r'Ingredients?:\s*(.+?)(?:\n\n|$)',re.I|re.S)
def grab(rx,txt):
    m=rx.search(txt or ''); return re.sub(r'\s+',' ',m.group(1).strip().lower()) if m else ''
u=prep(load(UNL)); t=prep(load(TEST)); ti=prep(load(TIN)); to=pd.read_csv(TOUT,dtype=str,keep_default_na=False)
for df in (u,t,ti):
    df['sto']=df['Product Description'].map(lambda x:grab(STO,x)); df['ing']=df['Product Description'].map(lambda x:grab(ING,x))
print('unlabelled rows with Storage: line',(u.sto!='').sum(),' Ingredients: block',(u.ing!='').sum(), '| test',(t.sto!='').sum(),(t.ing!='').sum())
print('top storage lines (unl):',Counter(u.sto[u.sto!='']).most_common(4))
pool=pd.concat([u,t],ignore_index=True); off=len(u)
rules=[('F6',lambda r:r.f6 or None),('BBP',lambda r:(r.bl,r.T_BMC,r.ps) if r.ps else None)]
G={}
for rn,kf in rules:
    g=defaultdict(list); pk=[kf(r) for r in pool.itertuples()]
    for i,k in enumerate(pk):
        if k is not None: g[k].append(i)
    G[rn]=(g,pk)
def best_sib(i,field):
    for rn,_ in rules:
        g,pk=G[rn]; k=pk[i]
        if k is None: continue
        c=[j for j in g[k] if j!=i and pool[field][j]]
        if c: return rn,max(c,key=lambda j:(jacc(pool.stem[i],pool.stem[j]),-abs(int(pool.record_id[i])-int(pool.record_id[j]))))
    return None,None
for field in ['sto','ing']:
    st=Counter()
    for i in range(off):
        rn,j=best_sib(i,field)
        if j is None or j>=off: continue
        st[(rn,'pred')]+=1
        if pool[field][i]: st[(rn,'has')]+=1; st[(rn,'eq')]+= pool[field][i]==pool[field][j]
    print(f'(a) LOO {field}:',{f'{a}|{b}':v for (a,b),v in sorted(st.items())})
sub=pd.read_csv(SUB,dtype=str,keep_default_na=False).set_index('article_id')
for field,col in [('sto','storage_instructions'),('ing','ingredient_information')]:
    n=Counter()
    for ti_ in range(len(t)):
        i=off+ti_
        if pool[field][i]: continue
        dnp=json.loads(t.do_not_predict_fields[ti_] or '[]')
        if col in dnp: continue
        rn,j=best_sib(i,field)
        if j is None: continue
        try: empty=not json.loads(sub.at[t.record_id[ti_],col])
        except: empty=True
        n[(rn,'sub_empty' if empty else 'sub_filled')]+=1
    print(f'(a) test rows w/o own {field} text, sibling has it:',{f'{a}|{b}':v for (a,b),v in sorted(n.items())})
# (b) template simulation (pool = unlabelled only)
print('\n(b) template simulation, best sibling F6 -> BBP, pool=unlabelled')
ug={rn:defaultdict(list) for rn,_ in rules}
for rn,kf in rules:
    for j,r in enumerate(u.itertuples()):
        k=kf(r)
        if k is not None: ug[rn][k].append(j)
tp=fp=fn=0
for i,r in enumerate(ti.itertuples()):
    a=to.iloc[i]; ans={}
    if a.weight: ans['weight']=norm_num(json.loads(a.weight)['value'])
    if a.dimensions:
        d=json.loads(a.dimensions); ans.update({ax:norm_num(d[ax]) for ax in('height','width','depth') if d.get(ax)})
    pred={}; src=''
    for rn,kf in rules:
        k=kf(r)
        if k is None: continue
        c=[j for j in ug[rn][k] if any(x in u['at'][j] for x in ('weight','height','width','depth'))]
        if c:
            j=max(c,key=lambda j:(jacc(r.stem,u.stem[j]),-abs(int(r.record_id)-int(u.record_id[j]))))
            pred={x:u['at'][j][x] for x in ('weight','height','width','depth') if x in u['at'][j]}; src=f'{rn}:{u.record_id[j]}'; break
    vis={x:v for x,v in r.at.items() if x in ('weight','height','width','depth')}
    newp={x:v for x,v in pred.items() if x not in vis}   # only atoms we would ADD (not already visible)
    ttp=sum(1 for x,v in newp.items() if ans.get(x)==v); tfp=len(newp)-ttp
    tp+=ttp; fp+=tfp
    if newp: print(f'  {r.record_id} {r._3[:40]:40s} src={src:18s} pred={newp} ans={ans}  TP={ttp} FP={tfp}')
print(f'  template totals for ADDED weight/dim atoms: TP={tp} FP={fp}')
