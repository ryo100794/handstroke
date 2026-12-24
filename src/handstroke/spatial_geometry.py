"""Order-independent shape scoring for the experimental geometry reranker.

Input rows [start_x,start_y,dx,dy,arc_length,group].  Group IDs and row order
are intentionally ignored.  All distances use the existing isotropic
normalization (long side=1), never rotate/skew the glyph to fit a character.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linear_sum_assignment

# Fixed before evaluation.  Alternative weights provide a sensitivity check;
# neither profile is silently enabled for production.
PROFILES={
    'legacy': (.75,.25,0.,0.),
    'geometry': (.50,.20,.22,.08),
    'geometry_strong': (.35,.15,.35,.15),
    'geometry_coalesced': (.50,.20,.22,.08),
    'geometry_isolated': (.45,.20,.22,.08),
}
DOT_CHORD=.035
MASS_FLOOR=.045

@dataclass(frozen=True)
class Shape:
    center: np.ndarray
    start: np.ndarray
    end: np.ndarray
    chord: np.ndarray
    length: np.ndarray
    axis: np.ndarray
    mass: np.ndarray
    delta: np.ndarray
    logratio: np.ndarray
    crossing: np.ndarray
    contact: np.ndarray

def cross(a,b):
    return a[...,0]*b[...,1]-a[...,1]*b[...,0]

def prepare(v):
    v=np.asarray(v,dtype=np.float64)
    a=v[:,:2];u=v[:,2:4];b=a+u
    center=(a+b)/2;L=np.linalg.norm(u,axis=1)
    axis=u/np.maximum(L[:,None],1.e-12)
    length=np.maximum(v[:,4],L)
    mass=np.maximum(length,MASS_FLOOR);mass/=mass.sum()
    # Signed relative displacement is invariant to ordering but not rotation.
    delta=center[:,None,:]-center[None,:,:]
    ln=np.log(np.maximum(length,MASS_FLOOR))
    logratio=ln[:,None]-ln[None,:]
    # Closest distance between endpoints and segments.  This gives soft
    # T-junction/endpoint connectivity; true interior crossings use the
    # line intersection parameter separately.
    def endpoint_distance(p):
        diff=p[:,None,:]-a[None,:,:]
        t=np.clip(np.sum(diff*u[None,:,:],axis=2)/np.maximum(L[None,:]**2,1e-12),0,1)
        return np.linalg.norm(diff-t[...,None]*u[None,:,:],axis=2)
    d=np.minimum(endpoint_distance(a),endpoint_distance(b));d=np.minimum(d,d.T)
    denom=cross(u[:,None,:],u[None,:,:])
    safe=np.where(abs(denom)>1e-12,denom,1.)
    shift=a[None,:,:]-a[:,None,:]
    t=cross(shift,u[None,:,:])/safe;s=cross(shift,u[:,None,:])/safe
    # Continuous interior-cross probability: approaches zero at endpoints.
    inside=np.clip(np.minimum(np.minimum(t,1-t),np.minimum(s,1-s))/.12,0,1)
    axial=np.abs(cross(axis[:,None,:],axis[None,:,:]))
    crossing=np.where(abs(denom)>1e-12,inside*axial,0.)
    contact=np.exp(-d/.07)
    np.fill_diagonal(crossing,0);np.fill_diagonal(contact,0)
    return Shape(center,a,b,L,length,axis,mass,delta,logratio,crossing,contact)

def local_matrix(a,b):
    # Axial error: sin(theta)=abs(cross(unit axes)); 0° and 180° equivalent.
    # Use the shorter chord as common physical support.  A dot has no stable
    # axis, and is scored by location and length instead.
    center=np.linalg.norm(a.center[:,None]-b.center[None],axis=2)
    chord=np.minimum(a.chord[:,None],b.chord[None])
    reliability=np.clip((chord-DOT_CHORD)/DOT_CHORD,0,1)
    angle=chord*np.abs(cross(a.axis[:,None],b.axis[None]))*reliability
    length=np.abs(a.length[:,None]-b.length[None])
    # Clip to stabilize outliers; matching mass prevents long line errors
    # being drowned by a large number of tiny fragments.
    matrix=.55*np.minimum(center/.35,1.)+.30*np.minimum(angle/.30,1.)+.15*np.minimum(length/.35,1.)
    return matrix,center,angle,length

def compare(a,b):
    m,n=len(a.center),len(b.center)
    matrix,center,angle,length=local_matrix(a,b)
    w=(a.mass[:,None]+b.mass[None])/2
    cost=np.full((m+n,m+n),100.,dtype=np.float64)
    cost[:m,:n]=matrix*w
    cost[np.arange(m),n+np.arange(m)]=.40*a.mass
    cost[m+np.arange(n),np.arange(n)]=.40*b.mass
    cost[m:,n:]=0.
    rr,cc=linear_sum_assignment(cost)
    keep=(rr<m)&(cc<n); i,j=rr[keep],cc[keep]
    loc=float(cost[rr,cc].sum())
    # Relative geometry is only evaluated on matched vectors. Unmatched
    # relationships are charged softly based on unmatched mass, instead of
    # dividing by very few pairs and rewarding a single lucky match.
    missing=max(0.,1.-float(w[i,j].sum()))
    if len(i)<2:return loc,float(missing*.4)
    ix=np.triu_indices(len(i),1)
    def paired(arr,k):return arr[k[ix[0]],k[ix[1]]]
    rel_pos=np.minimum(np.linalg.norm(paired(a.delta,i)-paired(b.delta,j),axis=1)/.40,1.)
    rel_len=np.minimum(np.abs(paired(a.logratio,i)-paired(b.logratio,j))/1.5,1.)
    rel_cross=np.abs(paired(a.crossing,i)-paired(b.crossing,j))
    rel_contact=np.abs(paired(a.contact,i)-paired(b.contact,j))
    weights=w[i,j]
    # A short dot is kept positionally salient by the positive mass floor.
    pw=np.sqrt(weights[ix[0]]*weights[ix[1]])
    r=.55*rel_pos+.20*rel_len+.15*rel_cross+.10*rel_contact
    rel=float((1-missing)*(pw@r/max(float(pw.sum()),1.e-12))+.4*missing)
    return loc,rel

def coalesce(v):
    """Recognition-only fusion of near-collinear touching support segments.

    Does not join physical paths, infer pen lifts, or change stored vectors.
    Canonicalize endpoint ordering first.  Merge only a small-angle pair
    with close common supporting line and overlapping/nearby projections.
    The merged axis is fitted to endpoints.  Dots remain separate.
    """
    p=np.asarray(v,dtype=np.float64).copy()
    if len(p)<2:return p
    # Use the lexical endpoint normalisation independent of nominal start.
    end=p[:,:2]+p[:,2:4]
    rev=(end[:,0]<p[:,0])|((end[:,0]==p[:,0])&(end[:,1]<p[:,1]))
    p[rev,:2]=end[rev];p[rev,2:4]*=-1
    p=p[np.lexsort((p[:,3],p[:,2],p[:,1],p[:,0]))]
    p[:,5]=0
    while len(p)>1:
        a=p[:,:2];u=p[:,2:4];b=a+u;L=np.linalg.norm(u,axis=1)
        axis=u/np.maximum(L[:,None],1e-12); mid=(a+b)*.5
        sep=mid[:,None,:]-mid[None,:,:]
        angle=np.abs(cross(axis[:,None,:],axis[None,:,:]))
        off=np.maximum(np.abs(cross(axis[:,None,:],sep)),np.abs(cross(axis[None,:,:],sep)))
        closest=np.min(np.stack([np.linalg.norm(x[:,None]-y[None,:],axis=2) for x in (a,b) for y in (a,b)]),axis=0)
        good=np.triu((angle<=np.sin(np.deg2rad(12)))&(off<=.025)&(closest<=.055)&(L[:,None]>=DOT_CHORD)&(L[None,:]>=DOT_CHORD),1)
        if not good.any():break
        c=np.where(good,closest+off+.10*angle,np.inf)
        i,j=np.unravel_index(c.argmin(),c.shape)
        pts=np.stack((a[i],b[i],a[j],b[j]))
        # Farthest endpoints define the physical span, avoid summing overlap.
        d=np.sum((pts[:,None]-pts[None,:])**2,axis=2)
        k,l=np.unravel_index(d.argmax(),d.shape)
        A,B=sorted((tuple(pts[k]),tuple(pts[l])))
        A=np.array(A);B=np.array(B);length=np.linalg.norm(B-A)
        p[i]=[*A,*(B-A),length,0.]
        p=np.delete(p,j,axis=0)
        p=p[np.lexsort((p[:,3],p[:,2],p[:,1],p[:,0]))]
    return p

def isolated_penalty(a,b):
    """Independent positional evidence for small, separated marks.

    Evaluate a small mark against all opposing supports, not its Hungarian
    partner.  A short detached stroke is discriminative even if its ink mass
    is low; no direction is assumed when its chord length is tiny.
    """
    def directed(A,B):
        # Convert contact affinity back to endpoint-to-line proximity; an
        # interior crossing also means zero separation.  Diagonal excluded.
        gap=-.07*np.log(np.maximum(A.contact,1.e-12))
        gap=np.where(np.eye(len(A.center),dtype=bool),1.,gap)
        gap=np.where(A.crossing>.01,0.,gap)
        isolation=np.clip((gap.min(axis=1)-.025)/.055,0.,1.)
        small=np.clip((.30-A.length)/.15,0.,1.)
        strength=isolation*small
        delta=A.center[:,None,:]-B.start[None,:,:]
        vec=B.end-B.start
        t=np.clip(np.sum(delta*vec[None,:,:],axis=2)/np.maximum(B.chord[None,:]**2,1.e-12),0,1)
        distance=np.linalg.norm(delta-t[...,None]*vec[None,:,:],axis=2).min(axis=1)
        # Maximum prevents many tiny speckles dominating a single meaningful
        # mark, and matched/overlapping support does not incur a penalty.
        return float(np.max(strength*np.clip(distance/.15,0.,1.)))
    return (directed(a,b)+directed(b,a))*.5
