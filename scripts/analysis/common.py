import pandas as pd, re, json, html, os
os.makedirs('results/analysis', exist_ok=True)
D='data/'
TEST=D+'Test_Masked.csv'; UNL=D+'unlabelled_data.csv'
TIN=D+'template_input.csv'; TOUT=D+'template.csv'
SUB='results/submission_v15a.csv'
CELL=re.compile(r'<tr>\s*<td>(.*?)</td>\s*<td>(.*?)</td>\s*</tr>', re.S|re.I)
def parse_spec(s):
    if not isinstance(s,str): return {}
    out={}
    for k,v in CELL.findall(s):
        k=html.unescape(re.sub('<.*?>','',k)).strip(); v=html.unescape(re.sub('<.*?>','',v)).strip()
        out[k]=v
    return out
def load(p):
    df=pd.read_csv(p, dtype=str, keep_default_na=False)
    df['spec']=df['Specifications'].map(parse_spec) if 'Specifications' in df else [{}]*len(df)
    return df
def norm_num(v):
    v=str(v).strip().replace(',','.')
    try:
        f=float(v); return ('%g'%f)
    except: return v.lower()

UNITMAP={'ml':'ml','millilitre':'ml','milliliter':'ml','l':'l','litre':'l','liter':'l','g':'g','gr':'g','gram':'g','grams':'g','kg':'kg','mg':'mg',
         's':'s','pack':'pk','pk':'pk','capsules':'cap','caps':'cap','tablets':'tab','tabs':'tab','cm':'cm','mm':'mm','m':'m','oz':'oz','pieces':'pc','piece':'pc'}
PS=re.compile(r'(?:(\d+)\s*[x×]\s*)?(\d+(?:[.,]\d+)?)\s*(ml|millilitre|milliliter|l|litre|liter|kg|mg|g|gr|grams?|s|pack|pk|capsules|caps|tablets|tabs|cm|mm|oz|pieces?)\b', re.I)
def pack_from_name(n):
    m=PS.findall(str(n))
    if not m: return ''
    mult,num,unit=m[-1]
    num=num.replace(',','.')
    try: num='%g'%float(num)
    except: pass
    return (mult+'x' if mult else '')+num+UNITMAP.get(unit.lower(),unit.lower())
STOP=set('the and with for of in & a to'.split())
def stem_tokens(n, brand=''):
    s=PS.sub(' ',str(n).lower())
    toks=set(re.findall(r'[a-z0-9]+',s))
    bt=set(re.findall(r'[a-z0-9]+',str(brand).lower()))
    return toks-STOP-bt
def jacc(a,b):
    return len(a&b)/len(a|b) if (a|b) else 0.0
def fam6(rid):
    rid=str(rid)
    return rid[:6] if len(rid)==9 else ''
ATOMS={'weight':'Weight','height':'Height','width':'Width','depth':'Depth','packaging_type':'Packaging Type','recyclable':'Recyclable Packaging','certifications':'Certifications'}
def atoms(spec):
    out={}
    for a,k in ATOMS.items():
        v=spec.get(k,'')
        if v and v!='[MASKED]':
            out[a]=norm_num(v) if a in('weight','height','width','depth') else ', '.join(sorted(x.strip().lower() for x in v.split(',')))
    return out
def prep(df):
    df=df.copy()
    df['bl']=df.T_BRAND.str.lower().str.strip()
    df['ps']=df['Product Name'].map(pack_from_name)
    df['stem']=[stem_tokens(n,b) for n,b in zip(df['Product Name'],df.T_BRAND)]
    df['f6']=df.record_id.map(fam6)
    df['vol']=[(v+'|'+u) if v else '' for v,u in zip(df.VOLUME,df.T_VOLUME_UNIT)]
    df['at']=df.spec.map(atoms)
    return df
