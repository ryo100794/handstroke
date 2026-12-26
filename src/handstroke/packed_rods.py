"""Packed independent hair rods: collision-free tapered rest shape and global constraint solve.

Experimental normalized geometry and force proxies, not real material parameters.
No source ink or dictionary path edits.
"""
import numpy as np
from scipy.sparse import coo_matrix
from .discrete_hairs import capsule_contacts, unit, deposit
from .brush_physics import mask_read,pack

def packed_initial(frame,hairs,N,radius,margin=1.15):
    roots=np.array([z["anchor_xy"]+[frame["shaft_base_height_px"]] for z in frame["hairs"]])
    center=np.array(frame["root_px"])
    t=np.linspace(0,1,N)
    # Use actual distinct anchoring offsets; taper is constrained by finite diameter.
    # Preserve individual tip height (long outer/short inner). Never rest rods at a shared apex.
    for taper in np.linspace(.035,1.,81):
        xy=center[None,None,:]+(roots[:,:2]-center)[:,None,:]*(1-(1-taper)*t[None,:,None])
        tip=np.array([h["tip_gap_px"]+frame["shaft_height_px"] for h in hairs])
        z=roots[:,2,None]+(tip[:,None]-roots[:,2,None])*t
        P=np.concatenate([xy,z[:,:,None]],axis=2)
        if capsule_contacts(P,radius*margin) is None:return P,float(taper)
    raise ValueError("finite-radius initial packing infeasible at supplied root anchors")

def constraints(P,rest,radius):
    H,N,_=P.shape;F=P.reshape(-1,3)
    ids=[];vals=[];rows=[];errors=[];kinds=[]
    def add(indices,coefs,error,kind):
        j=len(errors);errors.append(error);kinds.append(kind)
        for i,v in zip(indices,coefs):
            if i%N==0:continue
            rows.extend([j]*3);ids.extend([3*i,3*i+1,3*i+2]);vals.extend(v)
    for i in range(H):
        for j in range(N-1):
            a=i*N+j;b=a+1;v=F[b]-F[a];L=np.linalg.norm(v);u=v/max(L,1e-10)
            add([a,b],[-u,u],rest[i,j]-L,0)
    for i in range(H):
        for j in range(1,N):
            a=i*N+j
            if F[a,2]<radius:add([a],[[0,0,1]],radius-F[a,2],1)
    C=capsule_contacts(P,radius)
    if C is not None:
        ii,jj,s,t,n,p=C
        for a,b,x,y,u,d in zip(ii,jj,s,t,n,p):
            i=a//(N-1)*N+a%(N-1);j=b//(N-1)*N+b%(N-1)
            add([i,i+1,j,j+1],[(1-x)*u,x*u,-(1-y)*u,-y*u],d,2)
    J=coo_matrix((vals,(rows,ids)),shape=(len(errors),F.size)).tocsr()
    return J,np.array(errors),np.array(kinds)

def linear_correction(J,b,kinds,iterations=45):
    # Dual projected FISTA. A single correction handles conflicting normal contacts
    # and length equalities simultaneously. Roots were excluded from Jacobian.
    A=(J@J.T).tocsr();L=max(float(np.abs(A).sum(1).max()),1e-10)
    x=np.zeros(len(b));y=x.copy();t=1.
    for _ in range(iterations):
        nxt=y+(b-A@y)/L
        nxt[kinds>0]=np.maximum(nxt[kinds>0],0.)
        tt=(1+np.sqrt(1+4*t*t))/2;y=nxt+(t-1)/tt*(nxt-x);x=nxt;t=tt
    return np.asarray(J.T@x),x

def project(P,rest,radius,sweeps=8,inner=45,tol=1e-4):
    # Nonlinear relinearization after each simultaneous dual solve.
    reaction=0
    for i in range(sweeps):
        J,b,k=constraints(P,rest,radius)
        if not len(b) or np.max(np.abs(b))<tol:break
        delta,l=linear_correction(J,b,k,inner)
        P+=delta.reshape(P.shape)*.95
        reaction+=float(l[k==1].sum())*.95
    C=capsule_contacts(P,radius);length=np.linalg.norm(np.diff(P,axis=1),axis=2)
    return P,dict(max_capsule_penetration=0. if C is None else float(C[-1].max()),remaining_capsule_contacts=0 if C is None else len(C[0]),max_segment_relative_error=float(np.max(np.abs(length-rest)/rest)),plane_violation=float(max(0,radius-P[:,1:,2].min())),reaction_projection=reaction)

def step(P,V,roots,dt,rest,radius,mu=.4,sweeps=8,inner=45,guide=None,guide_gain=0.,bend_k=0.4,adaptive=False):
    B=P.copy();P=P+V*dt;P[:,1:,2]-=.08*dt*dt;P[:,0]=roots
    # Weak relative curvature dynamics; no attachment to prescribed tip positions.
    # Only internal neighbor forces, scaled by dt squared.
    P[:,1:-1]+=min(.15,bend_k*dt*dt)*(P[:,:-2]+P[:,2:]-2*P[:,1:-1])
    if guide is not None and guide_gain>0:
        # Optional individually shaped prior, not a measured force. Disclose bias.
        P[:,1:]+=guide_gain*(guide[:,1:]-P[:,1:])
    P,q=project(P,rest,radius,sweeps,inner)
    # Paper friction from near-paper node displacement, capped by normal correction
    # proxy; hair contact friction remains experimental using final pair normals.
    close=P[:,1:,2]<=radius+1e-4
    disp=P[:,1:,:2]-B[:,1:,:2];speed=np.linalg.norm(disp,axis=-1)
    cap=.35*q['reaction_projection']/max(1,int(close.sum()))
    P[:,1:,:2]-=unit(disp)*np.minimum(speed,cap)[:,:,None]*close[:,:,None]
    from .discrete_hairs import collide
    W=np.ones(P.shape[:2]);W[:,0]=0
    if mu>0:collide(P,B,W,radius,mu,True)
    P,r=project(P,rest,radius,max(2,sweeps//2),inner)
    if adaptive and r['max_capsule_penetration']>radius*.1:
        P,z=project(P,rest,radius,24,inner)
        z['reaction_projection']+=r['reaction_projection'];r=z
    r['reaction_projection']+=q['reaction_projection'];r['reaction']=r['reaction_projection']/dt**2
    V=(P-B)/dt*.62;V[:,0]=0
    return P,V,r

def simulate(obj,limit=None,mu=.4,sweeps=8,inner=45,dt=.04,radius_ratio=.009,feedback=True,force_trials=0,guide_gain=0.,bend_k=.4,guide_packing=.12,adaptive=False):
    f=obj['strokes'][0]['fragments'][0];F=f['frames'];h=f['hairs'];scale=max(np.linalg.norm(x['anchor_xy'])for x in h);radius=scale*radius_ratio
    P,taper=packed_initial(F[0],h,6,radius);initial=P.copy();rest=np.linalg.norm(np.diff(P,axis=1),axis=2);V=np.zeros_like(P)
    source=mask_read(obj['source']);origin=np.array(obj['origin_px']);acc=np.zeros_like(source);frames=[];target=None;last_reaction=0.;last_height=F[0]['shaft_base_height_px']
    for i,q in enumerate(F[:limit]):
        height=q['shaft_base_height_px']
        if feedback and q['phase']=='pull' and target is not None:
            height=float(np.clip(last_height+.04*scale*np.clip((last_reaction-target)/max(target,1e-9),-1,1),.6*scale,8*scale))
        baseP=P.copy();baseV=V.copy()
        def trial(height):
            P=baseP.copy();V=baseV.copy()
            from .discrete_hairs import reference_nodes
            guide=reference_nodes(q,6,height,h,guide_packing*scale) if guide_gain else None
            roots=np.array([z['anchor_xy']+[height]for z in q['hairs']]);start=P[:,0].copy();n=max(1,int(np.ceil(q['dt']/dt)));stats=[]
            for j in range(n):
                rt=start+(roots-start)*(j+1)/n
                # Vertical descent in air: quasi-static elastic free geometry translates
                # with shaft. No fictitious inertial bend before touching paper.
                if q['phase'] in ('vertical_descent','touch_pinned') and np.min(P[:,:,2])>radius:
                    delta=rt-P[:,0];Q=P+delta[:,None,:]
                    if np.min(Q[:,:,2])>=radius:
                        P=Q;V[:]=0
                        s=dict(max_capsule_penetration=0.,remaining_capsule_contacts=0,max_segment_relative_error=float(np.max(np.abs(np.linalg.norm(np.diff(P,axis=1),axis=2)-rest)/rest)),plane_violation=0.,reaction=0.)
                    else:
                        P,V,s=step(Q,V,rt,q['dt']/n,rest,radius,mu,sweeps,inner,guide,guide_gain,bend_k,adaptive)
                else:
                    P,V,s=step(P,V,rt,q['dt']/n,rest,radius,mu,sweeps,inner,guide,guide_gain,bend_k,adaptive)
                stats.append(s)
            reaction=float(np.mean([x['reaction']for x in stats]))
            return P,V,stats,reaction
        candidates=[(height,trial(height))]
        if force_trials and q['phase']=='pull' and target is not None and target>0:
            # Bounded candidate actuator heights; trials are not rendered or applied.
            # The entire chosen trajectory is simulated from the same prior physical state.
            for trial_index in range(force_trials):
                best=min(candidates,key=lambda a:abs(a[1][-1]-target))
                if abs(best[1][-1]-target)<.1*target:break
                lo=[a for a in candidates if a[1][-1]>=target];hi=[a for a in candidates if a[1][-1]<target]
                if lo and hi:
                    u=min(lo,key=lambda a:abs(a[1][-1]-target))[0];v=min(hi,key=lambda a:abs(a[1][-1]-target))[0];h2=(u+v)*.5
                else:
                    h2=best[0]+(.22*scale*(trial_index+1))*(1 if best[1][-1]>target else -1)
                h2=float(np.clip(h2,max(.5*scale,last_height-.7*scale),last_height+.7*scale))
                if min(abs(h2-a[0]) for a in candidates)<1e-5:break
                candidates.append((h2,trial(h2)))
        height,(P,V,stats,reaction)=min(candidates,key=lambda a:abs(a[1][-1]-target) if target is not None and q['phase']=='pull' else 0)
        last_reaction=reaction;last_height=height
        if q['phase']=='diagonal_compression':target=reaction
        a=deposit(source.shape,P,radius,origin);acc|=a
        row=dict(phase=q['phase'],elapsed=q['elapsed'],root_px=q['root_px'],root_height=height,shaft_yaw_rad=q['shaft_yaw_rad'],positions=P.tolist(),normal_reaction_proxy=reaction,target_reaction_proxy=target,force_error=None if q['phase']!='pull'or target is None else reaction-target,ink_pixels=int(a.sum()),height_trials=[(float(hh),float(qq[-1])) for hh,qq in candidates])
        for k in ('max_capsule_penetration','remaining_capsule_contacts','max_segment_relative_error','plane_violation'):row[k]=max(x[k]for x in stats)
        print(i,row['phase'],row['max_capsule_penetration'],row['max_segment_relative_error'],reaction,flush=True);frames.append(row)
    return dict(model='packed_rods_global_projection',initial_taper=taper,initial_positions=initial.tolist(),initial_collision_free=capsule_contacts(initial,radius) is None,radius_px=radius,hairs=len(h),nodes_per_hair=6,mu_hair=mu,guide_gain=guide_gain,bend_k=bend_k,guide_packing=guide_packing,adaptive=adaptive,rest_lengths=rest.tolist(),rings=[x['ring']for x in h],frames=frames,source=obj['source'],origin_px=obj['origin_px'],predicted=pack(acc),observed_graph_modified=False,historical_motion_observed=False)
def main():
    import argparse,json,time
    p=argparse.ArgumentParser();p.add_argument('input');p.add_argument('output');p.add_argument('--limit',type=int);p.add_argument('--sweeps',type=int,default=8);p.add_argument('--inner',type=int,default=45);p.add_argument('--dt',type=float,default=.04);p.add_argument('--mu',type=float,default=.4);p.add_argument('--force-trials',type=int,default=0);p.add_argument('--guide-gain',type=float,default=0.);p.add_argument('--bend-k',type=float,default=.4);p.add_argument('--guide-packing',type=float,default=.12);p.add_argument('--adaptive',action='store_true');a=p.parse_args();t=time.monotonic();r=simulate(json.load(open(a.input)),a.limit,a.mu,a.sweeps,a.inner,a.dt,force_trials=a.force_trials,guide_gain=a.guide_gain,bend_k=a.bend_k,guide_packing=a.guide_packing,adaptive=a.adaptive);r['seconds']=time.monotonic()-t;json.dump(r,open(a.output,'w'))
if __name__=='__main__':main()
