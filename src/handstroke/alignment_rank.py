"""Bounded multiple-correspondence support reranking, recognition-only.

Observed graph edges are rendered without invented joins. Candidate reference
skeletons are compared by asymmetric missing/extra support after bounded
global and invertible piecewise anisotropic geometry hypotheses. No dictionary
stroke order or source output path is modified.
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import minimize
from PIL import Image,ImageDraw
from .jpstroke import graph,thin
from .glyph_budget import WorkBudget
S=48;CENTER=(S-1)/2;R=20.
FEATURE_NAMES=('legacy_rank','relation_rank','relation_distance','rigid_missing','rigid_extra','global_missing','global_extra','warped_missing','warped_extra','absolute_missing','absolute_extra','mass_error','regional_error','warp_penalty')

def observed_skeleton(mask):
    sk=thin(np.pad(np.asarray(mask,bool),1));p,row,col,_,_=graph(sk)
    if not len(p):raise ValueError("empty glyph skeleton")
    lo=p.min(0);hi=p.max(0);span=max(float((hi-lo).max()),1.)
    q=(p-(hi+lo)/2)*39/span+CENTER
    im=Image.new('L',(S,S));d=ImageDraw.Draw(im)
    pts=[tuple(x)for x in np.rint(q).astype(int)]
    for v in pts:d.point(v,fill=255)
    # Every line is an observed graph edge, never across a missing gap.
    for i,j in zip(row,col):
        if i<j:d.line([pts[i],pts[j]],fill=255,width=1)
    return np.asarray(im)>0

def support(mask):
    m=np.asarray(mask,bool);YX=np.argwhere(m);P=YX[:,::-1].astype(float)-CENTER
    return P,ndi.distance_transform_edt(~m)
def tables():
    return np.array([(sx,sy,tx,ty,0.,0.)for sx in (.84,1.,1.16) for sy in (.84,1.,1.16)for tx in (-2.,0.,2.)for ty in (-2.,0.,2.)],dtype=float)
GLOBAL=tables()
IDENTITY=np.array([[1.,1.,0.,0.,0.,0.]])

def forward(P,T):
    # Piecewise monotonic relative component stretch. Central split shifts
    # within +/-3 px, slopes remain positive on both sides.
    p=P[None,:,:];w=T[:,None,4:6];p=p+w*(1-np.abs(p)/R)
    return p*T[:,None,:2]+T[:,None,2:4]
def inverse(Q,T):
    p=(Q[None,:,:]-T[:,None,2:4])/T[:,None,:2];w=T[:,None,4:6]
    return np.where(p<=w,(p-w)/(1+w/R),(p-w)/(1-w/R))

def lookup(dt,P):
    X=P[...,0]+CENTER;Y=P[...,1]+CENTER
    return ndi.map_coordinates(dt,np.stack([Y,X]),order=1,mode='constant',cval=12.)
def costs(q,qd,r,rd,T):
    # Ref->observed is expected support missing in the image; observed->ref
    # is extra ink unexplained by the candidate. Both absolute and relative
    # penalties are retained to avoid giving complex templates cheap extras.
    dmiss=lookup(qd,forward(r,T));dextra=lookup(rd,inverse(q,T))
    dm=np.minimum(dmiss/7.,1.);de=np.minimum(dextra/7.,1.)
    miss=dm.mean(1);extra=de.mean(1)
    ma=dm.sum(1)/39.;ea=de.sum(1)/39.
    reg=.6*np.mean(abs(np.log(T[:,:2])),axis=1)+.05*np.linalg.norm(T[:,2:4],axis=1)+.08*np.linalg.norm(T[:,4:6],axis=1)
    mass=np.clip(abs(np.log((len(r)+1)/(len(q)+1)))-.15,0,1)
    v=.46*(miss+extra)/2+.38*(ma+ea)/max(1.,(len(q)+len(r))/78)+.08*mass+.08*reg
    return v,miss,extra,ma,ea,reg

def region_error(q,r):
    # Relative component positions: disjoint fixed 3x3 zones with absolute
    # support count, rather than individually normalizing each component.
    def bins(p):
        k=np.clip(np.floor((p+21)/14).astype(int),0,2)
        return np.bincount(k[:,1]*3+k[:,0],minlength=9).astype(float)
    a=bins(q);b=bins(r);return float(np.abs(a-b).sum()/max(1.,a.sum()+b.sum()))

def compare(q,qd,r,rd):
    if not len(q)or not len(r):raise ValueError('empty support')
    rigid=costs(q,qd,r,rd,IDENTITY)
    globally=costs(q,qd,r,rd,GLOBAL);ii=np.argsort(globally[0],kind='stable')[:4];j=ii[0]
    W=[]
    for i in ii:
        for wx in (-3.,0.,3.):
            for wy in (-3.,0.,3.):
                t=GLOBAL[i].copy();t[4:]=[wx,wy];W.append(t)
    W=np.asarray(W);w=costs(q,qd,r,rd,W);k=int(np.argmin(w[0]));T=W[k]
    return dict(rigid_missing=float(rigid[1][0]),rigid_extra=float(rigid[2][0]),global_missing=float(globally[1][j]),global_extra=float(globally[2][j]),warped_missing=float(w[1][k]),warped_extra=float(w[2][k]),absolute_missing=float(w[3][k]),absolute_extra=float(w[4][k]),mass_error=float(np.clip(abs(np.log((len(r)+1)/(len(q)+1)))-.15,0,1)),regional_error=region_error(q,forward(r,T[None])[0]),warp_penalty=float(w[5][k]),alignment_distance=float(w[0][k]),transform=T.tolist(),global_transform=GLOBAL[j].tolist())

class AlignmentRanker:
    def __init__(self,ink,relation):
        self.ink=ink;self.relation=relation;self.lookup={c:i for i,c in enumerate(ink.chars)}
        self.cache={}
    def get(self,c):
        i=self.lookup[c]
        if i not in self.cache:self.cache[i]=support(self.ink.masks[i,0])
        return self.cache[i]
    def candidates(self,mask,old):
        rr,coarse,union,counters=self.relation.query(mask,old,k=150,structured=True)
        q,qd=support(observed_skeleton(mask));budget=WorkBudget();lr={z['char']:i+1 for i,z in enumerate(old.get('candidates',[]))};out=[]
        for i,z in enumerate(rr):
            c=z['char'];r,rd=self.get(c);budget.tick('alignment_hypotheses','geometry_pair_cells',117*(len(q)+len(r)));s=compare(q,qd,r,rd)
            row=dict(char=c,legacy_rank=float(np.log(lr.get(c,151))/np.log(151)),relation_rank=float(np.log(i+1)/np.log(151)),relation_distance=z['total'],**s)
            row['legacy_rank_number']=lr.get(c);row['relation_rank_number']=i+1
            out.append(row)
        return out,union,{**counters,**{'alignment_cells':budget.counters.get('geometry_pair_cells',0)}}

def vector(row):return np.array([row[k]for k in FEATURE_NAMES],float)
def fit(groups,l2=.18):
    # Relative ranking training on known development labels only. Each glyph
    # contributes equally, regardless of candidate-pool length.
    xx=[];weights=[]
    for row in groups:
        c=row['label'];v=row['candidates'];pos=next((z for z in v if z['char']==c),None)
        if pos is None or len(v)<2:continue
        neg=[vector(z)-vector(pos)for z in v if z['char']!=c]
        xx.extend(neg);weights.extend([1/len(neg)]*len(neg))
    X=np.asarray(xx);w=np.asarray(weights)
    if not len(X):raise ValueError('no labelled development candidates')
    scale=np.maximum(np.std(X,axis=0),.05);X=X/scale;w/=w.sum()
    def f(beta):
        s=X@beta;val=float(w@np.logaddexp(0,-s)+l2*(beta@beta)/2)
        grad=-(X.T@(w/(1+np.exp(np.clip(s,-60,60)))))+l2*beta
        return val,grad
    r=minimize(f,np.full(X.shape[1],.1),jac=True,method='L-BFGS-B',bounds=[(0,8)]*X.shape[1])
    return dict(weights=r.x.tolist(),scale=scale.tolist(),features=list(FEATURE_NAMES),l2=l2,success=bool(r.success),training_groups=len(groups),positive_groups=sum(any(z['char']==r['label']for z in r['candidates'])for r in groups))
def rank(rows,model):
    beta=np.asarray(model['weights']);scale=np.asarray(model['scale'])
    return sorted([dict(z,learned_score=float(vector(z)@(beta/scale)))for z in rows],key=lambda z:(z['learned_score'],z['char']))

def main():
    import argparse,json
    from pathlib import Path
    from .jpstroke import read_mask,bounding
    from .vector_match import Index
    from .combined_compare import CombinedIndex
    from .retrace_hypotheses import RetraceIndex
    from .segmentation import VectorScoreAdapter
    from .stroke import InkIndex
    from .relation_index import RelationIndex
    from .glyph_budget import GlyphReview,mask_evidence
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('image');p.add_argument('output',type=Path);p.add_argument('--index-dir',type=Path,required=True);p.add_argument('--model',type=Path,required=True);a=p.parse_args()
    _,raw,_=read_mask(a.image,polarity='dark-ink',min_area=1);_,m,_=read_mask(a.image,polarity='dark-ink');b=bounding(m,(0,0,m.shape[1],m.shape[0]))
    if b is None:raise ValueError('empty source')
    x,y,X,Y=b;z=m[y:Y,x:X];I=a.index_dir;idx=Index.build(I/'kanjivg.zip',I/'vector_index.npz');old=VectorScoreAdapter(RetraceIndex(CombinedIndex(idx,I/'aspect_features.npz'))).query(z)
    model=json.load(open(a.model));assert model['features']==list(FEATURE_NAMES)
    R=AlignmentRanker(InkIndex(I/'kanjivg.zip',idx.chars,I/'ink_index.npz'),RelationIndex(idx))
    try:
        cs,union,counts=R.candidates(z,old);rr=rank(cs,model);status='review'
    except GlyphReview as e:rr=[];union=0;counts=e.details;status='review_budget'
    out=dict(status=status,recognition_confirmed=False,legacy=old.get('candidates',[])[:10],ranking=rr[:10],union=union,work_counters=counts,source=mask_evidence(raw),working=mask_evidence(m),uncertain=mask_evidence(raw&~m),source_graph_modified=False,ordered_reconstruction_modified=False,box=b)
    a.output.write_text(json.dumps(out,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
