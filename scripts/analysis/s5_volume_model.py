"""(a) Does VOLUME relate to H x W x D?  On unlabelled rows with numeric H,W,D and VOLUME, compute ratio = VOLUME_in_dm3 / (H*W*D/1e6) (H,W,D read as mm).
(b) Does T_WEIGHT_UNIT relate to the spec Weight value?
(c) Can a model trained on unlabelled spec tables hit exact values?  HistGradientBoosting on (brand, BMC, dept, pack number+unit, VOLUME) -> Height/Weight,
    rounded to integer, 5-fold CV exact-hit rate; and a classifier for Packaging Type (accuracy)."""
import sys, json, numpy as np; sys.path.insert(0, __import__('os').path.dirname(__file__))
from common import *
from collections import Counter
u=prep(load(UNL))
TO_DM3={'Cubic decimeter':1,'Cubic centimeter':1e-3,'Cubic meter':1e3,'Hectoliter':100,'Cubic inch':0.0163871}
def f(x):
    try: return float(str(x).replace(',','.'))
    except: return None
rows=[]
for r in u.itertuples():
    a=r.at
    if all(k in a for k in('height','width','depth')) and r.VOLUME and r.T_VOLUME_UNIT in TO_DM3:
        h,w,d,v=f(a['height']),f(a['width']),f(a['depth']),f(r.VOLUME)
        if None in (h,w,d,v) or h*w*d==0: continue
        rows.append((r.T_VOLUME_UNIT, v*TO_DM3[r.T_VOLUME_UNIT]/(h*w*d/1e6), v))
print('(a) rows with H,W,D and VOLUME:',len(rows))
for unit in ['Cubic decimeter','Cubic centimeter','Hectoliter','Cubic meter']:
    rr=np.array([x[1] for x in rows if x[0]==unit])
    if len(rr)==0: continue
    print(f'  {unit:17s} n={len(rr):5d} median ratio={np.median(rr):.3f}  within1%={np.mean(abs(rr-1)<=.01):.3f} within5%={np.mean(abs(rr-1)<=.05):.3f} within20%={np.mean(abs(rr-1)<=.2):.3f}')
allr=np.array([x[1] for x in rows])
print(f'  ALL n={len(allr)} within1%={np.mean(abs(allr-1)<=.01):.3f} within5%={np.mean(abs(allr-1)<=.05):.3f}  within20%={np.mean(abs(allr-1)<=.2):.3f}  median={np.median(allr):.3f}')
# check unit-mislabel: Cubic decimeter rows whose ratio ~1000 (i.e. VOLUME actually in cm3)
rd=np.array([x[1] for x in rows if x[0]=='Cubic decimeter'])
print('  dm3 rows with ratio in [900,1100] (VOLUME really cm3):',int(np.sum((rd>900)&(rd<1100))))
# exact: VOLUME == round(H*W*D/1e6,3)?
ex=0;n=0
for r in u.itertuples():
    a=r.at
    if all(k in a for k in('height','width','depth')) and r.VOLUME and r.T_VOLUME_UNIT=='Cubic decimeter':
        h,w,d,v=f(a['height']),f(a['width']),f(a['depth']),f(r.VOLUME)
        if None in (h,w,d,v): continue
        n+=1; ex+= abs(round(h*w*d/1e6,3)-v)<1e-9
print(f'  dm3 rows where VOLUME == round(H*W*D/1e6,3) exactly: {ex}/{n}')
print('(b) spec Weight median by T_WEIGHT_UNIT:')
for wu in ['Kilogram','Gram']:
    vals=[f(r.at['weight']) for r in u.itertuples() if 'weight' in r.at and r.T_WEIGHT_UNIT==wu and f(r.at['weight']) is not None]
    print(f'  {wu}: n={len(vals)} median={np.median(vals):.1f}  share<5 (would be kg-scale)={np.mean(np.array(vals)<5):.3f}')
# (c) model
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.model_selection import KFold
def packnum(ps):
    m=re.match(r'(?:(\d+)x)?([\d.]+)([a-z]+)',ps or '')
    if not m: return np.nan,''
    return float(m.group(2))*(float(m.group(1)) if m.group(1) else 1), m.group(3)
pn=u.ps.map(packnum)
X=pd.DataFrame({'brand':u.bl.astype('category').cat.codes,'bmc':u.T_BMC.astype('category').cat.codes,'dept':u.T_DEPARTMENT.astype('category').cat.codes,
  'cat':u.T_CATEGORY.astype('category').cat.codes,'pnum':pn.map(lambda x:x[0]),'punit':pn.map(lambda x:x[1]).astype('category').cat.codes,
  'vol':[ (f(v) or np.nan)*TO_DM3.get(un,np.nan) if v else np.nan for v,un in zip(u.VOLUME,u.T_VOLUME_UNIT)]})
catmask=[False,False,(X.dept.nunique()<=255),False,False,True,False]  # high-cardinality brand/BMC/category used as ordinal codes
kf=KFold(5,shuffle=True,random_state=0)
for atom in ['weight','height','width','depth']:
    idx=np.array([i for i,a in enumerate(u['at']) if atom in a and f(a[atom]) is not None])
    y=np.array([f(u['at'][i][atom]) for i in idx]); Xs=X.iloc[idx].values
    hit=0; hit2=0
    for tr,te in kf.split(Xs):
        m=HistGradientBoostingRegressor(categorical_features=catmask,random_state=0,max_iter=300).fit(Xs[tr],np.log1p(y[tr]))
        p=np.expm1(m.predict(Xs[te]))
        hit+=np.sum(np.round(p)==np.round(y[te])); hit2+=np.sum(abs(p-y[te])<=0.02*y[te])
    print(f'(c) GBM {atom}: n={len(y)} exact-integer hit={hit/len(y):.3f}  within 2%={hit2/len(y):.3f}')
idx=np.array([i for i,a in enumerate(u['at']) if 'packaging_type' in a]); y=np.array([u['at'][i]['packaging_type'] for i in idx]); Xs=X.iloc[idx].values
acc=0
for tr,te in kf.split(Xs):
    m=HistGradientBoostingClassifier(categorical_features=catmask,random_state=0,max_iter=200).fit(Xs[tr],y[tr])
    acc+=np.sum(m.predict(Xs[te])==y[te])
print(f'(c) GBM packaging_type: n={len(y)} accuracy={acc/len(y):.3f}  majority-class baseline={Counter(y).most_common(1)[0][1]/len(y):.3f} ({Counter(y).most_common(1)[0][0]})')
