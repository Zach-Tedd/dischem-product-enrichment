"""(1) Template answer fill rates vs current submission fill rates (fields allowed by do_not_predict_fields).
(2) Packaging type: current submission accuracy vs sibling accuracy on test rows whose Packaging Type is visible (holdout).
(3) Expected pooled-F1 change for weight / dimensions from sibling filling, under low/high reference-size scenarios
    and LOO-calibrated vs test-holdout-calibrated accuracy. Overall score change = dF1/10 (overall = mean of 10 fields)."""
import sys, json; sys.path.insert(0, __import__('os').path.dirname(__file__))
from common import *
from collections import defaultdict
FIELDS=['ingredient_information','storage_instructions','variant_attributes','product_specifications','weight','dimensions','nutritional_information']
def nonempty(f,v):
    if not str(v).strip(): return False
    try:o=json.loads(v)
    except: return True
    if f=='weight': return bool(str(o.get('value','')).strip())
    if f=='dimensions': return any(str(o.get(k,'')).strip() for k in ('height','width','depth'))
    if f=='product_specifications': return any([o.get('pack_size',{}).get('value'),o.get('application_area'),o.get('packaging_type'),o.get('packaging_material'),o.get('other')])
    if isinstance(o,dict): return any(bool(x) for x in o.values())
    return bool(o)
ti=load(TIN); to=pd.read_csv(TOUT,dtype=str,keep_default_na=False); t=prep(load(TEST))
sub=pd.read_csv(SUB,dtype=str,keep_default_na=False).set_index('article_id').loc[t.record_id].reset_index()
print('(1) fill rates among rows where field is allowed')
print(f"{'field':24s}{'template':>14s}{'submission':>16s}")
for f in FIELDS+['_packaging_type']:
    ff=f.strip('_') if f.startswith('_') else f
    col='product_specifications' if f=='_packaging_type' else f
    def ne(v):
        if f=='_packaging_type':
            try: return bool(json.loads(v).get('packaging_type'))
            except: return False
        return nonempty(f,v)
    tal=[i for i in range(len(ti)) if col not in json.loads(ti.do_not_predict_fields[i] or '[]')]
    sal=[i for i in range(len(t)) if col not in json.loads(t.do_not_predict_fields[i] or '[]')]
    a=sum(ne(to[col][i]) for i in tal); b=sum(ne(sub[col][i]) for i in sal)
    print(f"{ff:24s}{a:4d}/{len(tal):3d}={a/len(tal):.2f}{b:6d}/{len(sal):4d}={b/len(sal):.2f}")
# (2) packaging type holdout: submission vs sibling (F6, then B+BMC+pack)
u=prep(load(UNL)); pool=pd.concat([u,t],ignore_index=True); off=len(u)
for rn,kf in {'F6':lambda r: r.f6 or None,'B+BMC+pack':lambda r:(r.bl,r.T_BMC,r.ps) if r.ps else None}.items():
    g=defaultdict(list); pk=[kf(r) for r in pool.itertuples()]
    for i,k in enumerate(pk):
        if k is not None: g[k].append(i)
    n=sh=bh=0; nall=shall=0
    for ti_ in range(len(t)):
        own=t['at'][ti_]
        if 'packaging_type' not in own: continue
        try: sp=(json.loads(sub.product_specifications[ti_]).get('packaging_type') or '').lower().strip()
        except: sp=''
        nall+=1; shall+= (sp==own['packaging_type'])
        i=off+ti_; k=pk[i]
        if k is None: continue
        c=[j for j in g[k] if j!=i and 'packaging_type' in pool['at'][j]]
        if not c: continue
        j=max(c,key=lambda j:(jacc(pool.stem[i],pool.stem[j]),-abs(int(pool.record_id[i])-int(pool.record_id[j]))))
        n+=1; sh+=(sp==own['packaging_type']); bh+=(pool['at'][j]['packaging_type']==own['packaging_type'])
    print(f'(2) {rn}: visible-packaging rows with sibling n={n}: submission exact={sh}, sibling exact={bh};  submission exact on all {nall} visible rows={shall}')
# (3) scenarios
TA=json.load(open('results/analysis/test_apply.json')); LOO=json.load(open('results/analysis/loo_results.json'))
LOOKEY={'F6':'F6 same 6-digit family id (9-digit ids)','B+BMC+pack':'B+BMC+pack'}
def f1(tp,fp,n): return 2*tp/(2*tp+fp+(n-tp))
R_DROP=(1157*5972/13864-193)/(1157*5972/13864)  # share of test rows that originally had a spec table but show none
print(f'\n(3) estimated share of original test spec tables dropped from input: {R_DROP:.3f}')
for rn in ['F6','B+BMC+pack']:
    C=TA[rn]['C']; V=TA[rn]['V']; st=LOO[LOOKEY[rn]][1]
    for fld,atoms in [('weight',['weight']),('dimensions',['height','width','depth'])]:
        add_m=sum(C.get(f'{a}|masked_subempty',0) for a in atoms); add_n=sum(C.get(f'{a}|nospec_subempty',0) for a in atoms)
        acc_loo=sum(st[a][2] for a in atoms)/sum(st[a][1] for a in atoms)
        phas=sum(st[a][1] for a in atoms)/sum(st[a][0] for a in atoms)
        p_nospec_has=phas*R_DROP/(phas*R_DROP+(1-phas))
        hv=sum(V.get(f'{a}|n',0) for a in atoms); hh=sum(V.get(f'{a}|hit',0) for a in atoms)
        acc_hold=hh/hv if hv else 0
        print(f'\n  [{rn}] {fld}: adds masked={add_m} nospec={add_n} | acc|has LOO={acc_loo:.3f} holdout={hh}/{hv}={acc_hold:.3f} | P(has|sib) LOO={phas:.3f} -> P(ref has|nospec)={p_nospec_has:.3f}')
        # baselines: (N_ref atoms, TP0, FP0)
        if fld=='weight':
            scen={'low N=280 rows':(280,50+250*0.3,250*0.7),'mid N=450':(450,50+250*0.5,250*0.5),'high N=741 (template 9/14)':(741,50+250*0.6,250*0.4)}
        else:
            scen={'low N=836 axes':(836,165+77*0.5,77*0.5),'mid N=1300':(1300,165+77*0.5,77*0.5),'high N=1900 (template 8/14)':(1900,165+77*0.6,77*0.4)}
        for acc_name,acc in [('LOO',acc_loo),('holdout',acc_hold)]:
            dtp=add_m*acc+add_n*p_nospec_has*acc; dfp=add_m+add_n-dtp
            for sn,(N,tp0,fp0) in scen.items():
                a0=f1(tp0,fp0,N); a1=f1(tp0+dtp,fp0+dfp,N)
                print(f'    acc={acc_name:7s} dTP={dtp:5.1f} dFP={dfp:5.1f} | {sn:28s} F1 {a0:.3f}->{a1:.3f}  dF1={a1-a0:+.4f}  overall {+(a1-a0)/10:+.4f}')
