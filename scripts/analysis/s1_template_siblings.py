"""For each template row: list unlabelled rows with same T_BRAND (+ same T_BMC), and show their spec Weight/H/W/D/Packaging Type, to see whether any sibling carries the template's answer values."""
import sys, json; sys.path.insert(0, __import__('os').path.dirname(__file__))
from common import *
u=load(UNL); ti=load(TIN); to=pd.read_csv(TOUT,dtype=str,keep_default_na=False)
KEYS=['Pack Size','Weight','Height','Width','Depth','Packaging Type','Recyclable Packaging','Certifications']
for i,r in ti.iterrows():
    a=to.iloc[i]
    print('='*100); print(r.record_id, r['Product Name'],'|',r.T_BRAND,'|',r.T_BMC,'| VOL',r.VOLUME,r.T_WEIGHT_UNIT)
    print('  ANS weight',a.weight,'dims',a.dimensions)
    try: print('  ANS pkg', json.loads(a.product_specifications).get('packaging_type'), [o for o in json.loads(a.product_specifications).get('other',[])])
    except Exception as e: pass
    sib=u[(u.T_BRAND.str.lower()==r.T_BRAND.lower())]
    sb=sib[sib.T_BMC==r.T_BMC]
    print('  same brand:',len(sib),' same brand+BMC:',len(sb),' with spec W/H:',sum(('Weight' in d) for d in sb.spec))
    for _,s in sb.head(12).iterrows():
        print('    ',s.record_id, s['Product Name'][:70],'| VOL',s.VOLUME,'|',{k:s.spec.get(k) for k in KEYS if k in s.spec})
