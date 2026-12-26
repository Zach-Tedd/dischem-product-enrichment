"""For each of the 14 template rows: where does each non-empty answer value for weight / dimension axes / storage / packaging_type come from?
  TEXT  = value string found in the record's own Product Name / Short / Long Description (case-insensitive; numbers matched as whole tokens)
  SPEC  = value visible (not [MASKED]) in the record's own Specifications table
  NONE  = in neither (hidden: masked cell, dropped table, images, or catalogue data not supplied)
and whether a sibling in unlabelled_data (same T_BRAND + same T_BMC) carries exactly that value (spec atom or text for storage), and via which rule
(F6 = same 6-digit family id; BBP = same brand+BMC+pack size from name; BB = same brand+BMC only)."""
import sys, json; sys.path.insert(0, __import__('os').path.dirname(__file__))
from common import *
u=prep(load(UNL)); ti=prep(load(TIN)); to=pd.read_csv(TOUT,dtype=str,keep_default_na=False)
def intext(val, r):
    txt=' '.join([r['Product Name'],r['Short Description'],r['Product Description']]).lower()
    v=str(val).lower().strip()
    if re.fullmatch(r'[\d.,]+',v):
        return re.search(r'(?<![\d.,])'+re.escape(v)+r'(?![\d]|[.,]\d)',txt) is not None
    return v in txt
rows=[]
for i,r in ti.iterrows():
    a=to.iloc[i]; vals=[]
    if a.weight:
        w=json.loads(a.weight); vals.append(('weight','weight',w['value']))
    if a.dimensions:
        d=json.loads(a.dimensions)
        for ax in ('height','width','depth'):
            if d.get(ax): vals.append(('dims',ax,d[ax]))
    if a.storage_instructions:
        for s in json.loads(a.storage_instructions): vals.append(('storage','storage',s))
    if a.product_specifications:
        p=json.loads(a.product_specifications)
        if p.get('packaging_type'): vals.append(('pkg','packaging_type',p['packaging_type']))
    sib_bb=u[(u.bl==r.bl)&(u.T_BMC==r.T_BMC)]
    for fld,atom,v in vals:
        vis=r['at'].get(atom)
        nv=norm_num(v) if atom!='packaging_type' and atom!='storage' else str(v).lower().strip()
        src='SPEC' if (vis is not None and vis==nv) else ('TEXT' if intext(v,r) else 'NONE')
        # sibling check
        hits=[]
        for _,s in sib_bb.iterrows():
            if atom=='storage':
                ok=str(v).lower().strip(' .') in (s['Product Description']+' '+s['Short Description']).lower()
            else:
                ok=s['at'].get(atom)==nv
            if ok:
                rule='F6' if (r.f6 and s.f6==r.f6) else ('BBP' if (r.ps and s.ps==r.ps) else 'BB')
                hits.append(f"{s.record_id}:{rule}")
        rows.append((r.record_id,r['Product Name'][:38],atom,str(v)[:40],src,len(sib_bb),';'.join(hits[:4])))
df=pd.DataFrame(rows,columns=['id','name','atom','answer','source','n_BB_sibs','sibling exact hits (id:rule)'])
pd.set_option('display.width',250); pd.set_option('display.max_colwidth',60)
print(df.to_string(index=False))
print('\nSource counts by atom group:'); df['grp']=df.atom.map(lambda x:'dims' if x in('height','width','depth') else x)
print(pd.crosstab(df.grp,df.source))
print('\nAtoms with >=1 sibling exact hit:'); print(df.assign(hit=df['sibling exact hits (id:rule)']!='').groupby('grp').hit.agg(['sum','count']))
df.to_csv('results/analysis/template_sources.csv',index=False)
