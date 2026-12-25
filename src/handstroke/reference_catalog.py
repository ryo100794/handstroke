"""Opt-in multi-source reference catalogue and open-set review.

Reference images describe observed shape; they never supply reconstructed ink
or writing order. Domain selection must be supplied by the caller as metadata.
"""
import numpy as np
from .historical_reference import HistoricalReference,describe,VERSIONS

def merge_banks(*banks):
    if not banks:raise ValueError('at least one bank required')
    seen=set();features=[];labels=[];ids=[]
    for bank in banks:
        for i,key in enumerate(bank.ids):
            key=str(key)
            if key in seen:raise ValueError('overlapping reference ids: '+key)
            seen.add(key);ids.append(key);labels.append(str(bank.labels[i]))
            features.append({k:v[i] for k,v in bank.data.items()})
    return HistoricalReference(features,labels,ids)

def subset(bank,predicate):
    indices=[i for i,x in enumerate(bank.ids) if predicate(str(x))]
    if not indices:return None
    return HistoricalReference([{k:v[i]for k,v in bank.data.items()}for i in indices],bank.labels[indices],bank.ids[indices])

def page_id(ref):
    # Every distinct reference page should precede the first slash.
    return str(ref).split('/',1)[0]

class EvidenceBank:
    """Same hybrid distance as HistoricalReference, with page support counts.
    Distinct-page support is diagnostic; the original nearest-shape ranking
    is preserved and duplicate samples on one page cannot inflate support.
    """
    def __init__(self,bank,order='nearest'):
        if order!='nearest':raise ValueError('only validated nearest order is available')
        self.bank=bank;self.labels=bank.labels;self.ids=bank.ids;self.data=bank.data;self.order=order
        self.pages=np.asarray([page_id(x)for x in self.ids])
    def query(self,mask,mode='hybrid',k=5,exclude_prefix=None):
        if mode not in VERSIONS:raise ValueError('bad mode')
        if not 1<=k<=50:raise ValueError('bad candidate limit')
        q=describe(mask)
        if q is None:return []
        dist=[];ds=[]
        for key in ('iso','aff'):
            ch=.5*(self.data[key+'_dt']@q[key+'_sk']+self.data[key+'_sk']@q[key+'_dt'])
            ras=np.clip(1-self.data[key+'_ink']@q[key+'_ink'],0,2)
            dr=.5*np.abs(self.data[key+'_dir']-q[key+'_dir']).sum(1)
            ar=np.minimum(np.abs(self.data['aspect']-q['aspect']),2)/2
            if mode=='raster':score=ras+.08*ar
            elif mode=='geometry':score=4*ch+.45*dr+.07*ar
            else:score=.40*ras+2.4*ch+.24*dr+.06*ar
            dist.append(score);ds.append((ras,ch,dr,ar))
        choose=dist[1]+.035<dist[0];score=np.minimum(dist[0],dist[1]+.035)
        order=np.argsort(score,kind='stable');by={}
        for i in order:
            if exclude_prefix and str(self.ids[i]).startswith(exclude_prefix):continue
            c=str(self.labels[i])
            pages=by.setdefault(c,{})
            pages.setdefault(str(self.pages[i]),int(i))
        out=[]
        for c,refs in by.items():
            v=list(refs.values());i=v[0];d=float(score[i]);second=float(score[v[1]])if len(v)>1 else None
            rank=d
            j=int(choose[i]);vals=ds[j]
            out.append(dict(char=c,distance=rank,nearest_distance=d,reference_id=str(self.ids[i]),normalization='affine'if j else'isotropic',raster=float(vals[0][i]),skeleton_chamfer=float(vals[1][i]),axis_position=float(vals[2][i]),aspect=float(vals[3][i]),supporting_pages=sum(float(score[t])<=d+.10 for t in v),second_page_distance=second))
        return sorted(out,key=lambda x:x['distance'])[:k]

def accept(candidates,gate):
    if len(candidates)<2:return False
    a,b=candidates[:2]
    return (a['nearest_distance']<=gate['max_distance'] and
            b['distance']-a['distance']>=gate['min_margin'] and
            a['supporting_pages']>=gate['min_pages'])

def evaluate_gate(records,gate):
    accepted=[r for r in records if accept(r['candidates'],gate)]
    correct=sum(r['rank']==1 for r in accepted)
    unknown=[r for r in records if r['unknown']]
    false=sum(r['unknown']for r in accepted)
    return dict(n=len(records),accepted=len(accepted),correct=correct,
        precision=correct/max(1,len(accepted)),coverage=len(accepted)/max(1,len(records)),
        unknown=len(unknown),unknown_accepted=false,unknown_false_accept_rate=false/max(1,len(unknown)))

def calibrate_open_set(records,precision=.85,max_unknown_false_accept=.10,min_accepted=20):
    """Development annotations only. Fail closed when no gate meets target."""
    rr=[r for r in records if len(r['candidates'])>=2]
    if not rr:return dict(max_distance=-1.,min_margin=1.,min_pages=1,eligible=False)
    d=np.array([r['candidates'][0]['nearest_distance']for r in rr])
    g=np.array([r['candidates'][1]['distance']-r['candidates'][0]['distance'] for r in rr])
    support=np.array([r['candidates'][0]['supporting_pages']for r in rr])
    hit=np.array([r['rank']==1 for r in rr]);unknown=np.array([r['unknown']for r in rr]);nu=sum(r['unknown']for r in records)
    best=None
    for a in np.unique(np.quantile(d,np.linspace(.10,1,19))):
        for b in np.unique(np.r_[0,np.quantile(g,np.linspace(.1,.9,17))]):
            for c in (1,2):
                ok=(d<=a)&(g>=b)&(support>=c);n=int(ok.sum());h=int((ok&hit).sum());u=int((ok&unknown).sum())
                if n>=min_accepted and h/n>=precision and u/max(1,nu)<=max_unknown_false_accept:
                    score=n,h,-u,-a,b,c
                    if best is None or score>best[0]:best=score,dict(max_distance=float(a),min_margin=float(b),min_pages=c,eligible=True)
    return best[1]if best else dict(max_distance=-1.,min_margin=1.,min_pages=1,eligible=False)

def main():
    import argparse,json,hashlib
    from pathlib import Path
    p=argparse.ArgumentParser(description='Merge independent, explicitly labelled shape reference collections.')
    p.add_argument('output');p.add_argument('banks',nargs='+');a=p.parse_args()
    out=merge_banks(*(HistoricalReference.from_npz(x)for x in a.banks));out.save(a.output)
    print(json.dumps(dict(samples=len(out.labels),classes=len(set(out.labels)),inputs=[dict(path=x,sha256=hashlib.sha256(Path(x).read_bytes()).hexdigest())for x in a.banks],sha256=hashlib.sha256(Path(a.output).read_bytes()).hexdigest()),indent=2))
if __name__=='__main__':main()

def validated_gate(config,bank_sha256,order):
    if config.get('reference_bank_sha256')!=bank_sha256 or config.get('order')!=order or config.get('context')!='explicit_roi':
        raise ValueError('catalogue calibration does not match supplied bank/order/context')
    g=config['gate'];d=float(g['max_distance']);m=float(g['min_margin']);p=int(g['min_pages'])
    if not np.isfinite(d) or not np.isfinite(m) or not -1<=d<=2 or not 0<=m<=2 or p not in (1,2):
        raise ValueError('invalid open-set gate')
    return dict(max_distance=d,min_margin=m,min_pages=p,eligible=bool(g.get('eligible',False))) if g.get('eligible') else dict(max_distance=-1.,min_margin=1.,min_pages=1,eligible=False)
