"""Discrete hair rods, capsule nonpenetration and Coulomb friction.

Every hair has independent nodes/velocity, root attachment, segment
length and bend constraints. Hair-hair contacts are pairwise segment
capsules; sliding is limited by normal correction, not a common bundle
shape. Position-based reduced physical model, uncalibrated units.
"""
import argparse,json,time,math
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from .brush_physics import mask_read,pack

def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-10)
def segments(P):
 return P[:,:-1].reshape(-1,3),P[:,1:].reshape(-1,3)
def capsule_contacts(P,radius):
 A,B=segments(P);U=B-A;n=P.shape[1]-1
 pairs=cKDTree((A+B)*.5).query_pairs(float(np.linalg.norm(U,axis=1).max()+2*radius),output_type="ndarray")
 if not len(pairs):return None
 i,j=pairs.T;ok=i//n!=j//n;i=i[ok];j=j[ok]
 if not len(i):return None
 u=U[i];v=U[j];w=A[i]-A[j];aa=np.sum(u*u,1);bb=np.sum(u*v,1);cc=np.sum(v*v,1);dd=np.sum(u*w,1);ee=np.sum(v*w,1);den=aa*cc-bb*bb
 s=np.clip((bb*ee-cc*dd)/np.maximum(den,1e-12),0,1);t=np.clip((bb*s+ee)/np.maximum(cc,1e-12),0,1);s=np.clip((bb*t-dd)/np.maximum(aa,1e-12),0,1);t=np.clip((bb*s+ee)/np.maximum(cc,1e-12),0,1)
 d=A[i]+s[:,None]*u-A[j]-t[:,None]*v;dist=np.linalg.norm(d,axis=1);ok=dist<2*radius
 if not ok.any():return None
 i,j,s,t,d,dist=[z[ok]for z in [i,j,s,t,d,dist]]
 # Deterministic fallback normal if coincident.
 norm=d/np.maximum(dist[:,None],1e-10);z=dist<1e-10
 if z.any():norm[z]=unit(np.cross(U[i[z]],np.array([0.,1.,.137]))+np.array([1e-8,0,0]))
 return i,j,s,t,norm,2*radius-dist
def collide(P,previous,W,radius,mu,matching=False):
 r=capsule_contacts(P,radius)
 if r is None:return 0,0.,0.,0,[]
 i,j,s,t,norm,pen=r;n=P.shape[1]-1;N=P.shape[1]
 ids=np.stack([i//n*N+i%n,i//n*N+i%n+1,j//n*N+j%n,j//n*N+j%n+1],1)
 if matching:
  used=set();selected=[]
  for ii in np.argsort(-pen,kind="stable"):
   nodes=set(ids[ii].tolist())
   if used.isdisjoint(nodes):selected.append(ii);used.update(nodes)
  selected=np.asarray(selected,dtype=int);i,j,s,t,norm,pen,ids=[z[selected]for z in [i,j,s,t,norm,pen,ids]]
 coeff=np.stack([1-s,s,-(1-t),-t],1);w=W.reshape(-1)[ids];den=np.sum(w*coeff**2,axis=1)
 current=P.reshape(-1,3);before=previous.reshape(-1,3)
 rel=np.sum(coeff[:,:,None]*(current[ids]-before[ids]),axis=1);tan=rel-np.sum(rel*norm,1)[:,None]*norm;speed=np.linalg.norm(tan,axis=1)
 # PBD Coulomb bound: tangent correction <= mu*normal correction.
 correction=np.minimum(speed,mu*pen);fr=-unit(tan)*correction[:,None];delta=norm*pen[:,None]+fr
 d=delta[:,None,:]*(w*coeff/np.maximum(den[:,None],1e-10))[:,:,None]
 flat=np.zeros_like(current);hits=np.zeros(len(flat))
 np.add.at(flat,ids.ravel(),d.reshape(-1,3));np.add.at(hits,ids.ravel(),(w>0).ravel())
 current+=(1. if matching else .8)*flat/np.maximum(1,hits[:,None])
 return len(i),float(pen.max()),float(np.sum(speed-correction)),int(np.sum(speed<=mu*pen)),[[int(a//n),int(b//n)]for a,b in zip(i[:20],j[:20])]

def constrain_pairs(P,W,rest,offset,stiff):
 N=P.shape[1]
 for j in range(N-offset):
  a,b=P[:,j],P[:,j+offset];v=b-a;l=np.linalg.norm(v,axis=1);d=(l-rest[:,j])[:,None]*unit(v)*stiff;wa=W[:,j];wb=W[:,j+offset];den=np.maximum(wa+wb,1e-9)
  a+=d*(wa/den)[:,None];b-=d*(wb/den)[:,None]
def paper(P,prev,W,radius,mu,dt):
 z=P[:,:,2];pen=np.maximum(0,radius-z)*W;P[:,:,2]+=pen
 d=P[:,:,:2]-prev[:,:,:2];l=np.linalg.norm(d,axis=2);corr=np.minimum(l,mu*pen)
 P[:,:,:2]-=unit(d)*corr[:,:,None]
 return float(pen.sum()/max(dt**2,1e-9))

def initial_geometry(frame,hairs,N):
 # Real model's root positions and individual free-tip fan, separate rods.
 root=np.array([z["anchor_xy"]+[frame["shaft_base_height_px"]]for z in frame["hairs"]],float)
 P=[];scale=max(np.linalg.norm(z["anchor_xy"])for z in hairs)
 for a,z,h in zip(root,frame["hairs"],hairs):
  radial=np.asarray(h["radial"]);tip=np.array(h["free_tip_xy"])+np.asarray(frame["root_px"])+radial*.08*scale*(h["ring"]/4)
  zz=max(0.,h["tip_gap_px"])+frame["shaft_height_px"]
  t=np.linspace(0,1,N);xy=a[:2]+(tip-a[:2])*(2*t[:,None]-t[:,None]**2);Z=a[2]+(zz-a[2])*t
  P.append(np.c_[xy,Z])
 return np.asarray(P),scale

def deposit(shape,P,radius,origin,ss=6):
 # The whole rod does not print: only segment portions whose endpoints
 # enter the narrow paper-contact slab are eligible.
 h,w=shape;out=np.zeros((h*ss,w*ss),bool);slab=radius*1.4
 for H in P:
  for a,b in zip(H[:-1],H[1:]):
   a=a.copy();b=b.copy()
   if a[2]>slab and b[2]>slab:continue
   if a[2]>slab:a=a+(b-a)*(a[2]-slab)/max(a[2]-b[2],1e-10)
   if b[2]>slab:b=b+(a-b)*(b[2]-slab)/max(b[2]-a[2],1e-10)
   a=a[:2]-origin;b=b[:2]-origin;v=b-a;rr=radius*1.65
   x0=max(0,int((min(a[0],b[0])-rr+.5)*ss));x1=min(w*ss,int(math.ceil((max(a[0],b[0])+rr+.5)*ss)))
   y0=max(0,int((min(a[1],b[1])-rr+.5)*ss));y1=min(h*ss,int(math.ceil((max(a[1],b[1])+rr+.5)*ss)))
   if x1<=x0 or y1<=y0:continue
   X,Y=np.meshgrid((np.arange(x0,x1)+.5)/ss-.5,(np.arange(y0,y1)+.5)/ss-.5);q=np.stack([X,Y],-1)-a;t=np.clip(np.sum(q*v,axis=-1)/max(v@v,1e-10),0,1)
   out[y0:y1,x0:x1]|=np.sum((q-t[...,None]*v)**2,axis=-1)<=rr*rr
 return out.reshape(h,ss,w,ss).mean((1,3))>=.08

def reference_nodes(q,N,height,hairs=None,packing=0.):
 out=[]
 for iy,z in enumerate(q["hairs"]):
  C=np.asarray(z["curve_xyz"],float)[::-1];C[:,2]+=q["shaft_height_px"]
  arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C,axis=0),axis=1))];t=np.linspace(0,arc[-1],N);R=np.stack([np.interp(t,arc,C[:,j])for j in range(3)],1)
  R[:,2]+=(height-q["shaft_base_height_px"])*np.linspace(1,0,N)
  if hairs is not None and packing>0:
   h=hairs[iy];R[:,:2]+=np.linspace(0,1,N)[:,None]*np.asarray(h["radial"])*packing*(h["ring"]/4)
  out.append(R)
 return np.asarray(out)

def advance(P,V,roots,dt,W,rest,bend,radius,mu,iterations=6,reference=None,tether=0.,matching=False,locked_offsets=None):
 before=P.copy();P=P+V*dt;P[:,:,2]-=.08*dt*dt;P[:,0]=roots;reaction=0.;contacts=0;slide=0.;sticks=0;example=[]
 for k in range(iterations):
  if reference is not None and tether>0:
   P[:,1:]+=tether*(reference[:,1:]-P[:,1:])*np.array([.4,.4,1.]) if matching else tether*(reference[:,1:]-P[:,1:])
  constrain_pairs(P,W,rest,1,.98)
  constrain_pairs(P,W,bend,2,.12)
  P[:,0]=roots
  reaction+=paper(P,before,W,radius,.35,dt)
  ct,pen,sl,st,ex=collide(P,before,W,radius,mu,matching);contacts+=ct;slide+=sl;sticks+=st;example=ex
  if matching and locked_offsets is None:
   for _ in range(2):
    ct,pen,sl,st,ex=collide(P,before,W,radius,mu,True);contacts+=ct;slide+=sl;sticks+=st;example=ex
  if locked_offsets is not None:
   # Deliberately artificial no-relative-slip control: retain the same
   # cross-section shape at each arclength layer. Do not call it material.
   for j in range(1,P.shape[1]):
    c=P[:,j].mean(0);c[2]+=max(0.,radius-(c[2]+locked_offsets[:,j,2]).min());P[:,j]=c+locked_offsets[:,j]
  P[:,0]=roots
 # Last paper projection prevents plane penetration by contact correction.
 reaction+=paper(P,before,W,radius,.35,dt);P[:,0]=roots
 r=capsule_contacts(P,radius);res=0 if r is None else float(r[-1].max());p95=0 if r is None else float(np.percentile(r[-1],95));remaining=0 if r is None else len(r[0])
 length=np.linalg.norm(np.diff(P,axis=1),axis=2)
 v=(P-before)/dt*.62;v[:,0]=0
 return P,v,dict(reaction=reaction,contacts=contacts,tangent_slide=slide,stick_contacts=sticks,max_capsule_penetration=res,p95_capsule_penetration=p95,remaining_capsule_contacts=remaining,max_segment_relative_error=float(np.max(np.abs(length-rest)/np.maximum(rest,1e-9))),plane_violation=float(max(0,radius-P[:,1:,2].min())),contact_pairs=example)

def simulate(obj,mu=.4,nodes=6,iterations=6,feedback=True,limit=None,tether=0.,substeps=2,radius_ratio=.014,matching=False,fixed_dt=None,packing=0.,locked_control=False):
 src=mask_read(obj["source"]);origin=np.asarray(obj["origin_px"]);frag=obj["strokes"][0]["fragments"][0];F=frag["frames"];hairs=frag["hairs"];P,scale=initial_geometry(F[0],hairs,nodes);V=np.zeros_like(P);rest=np.linalg.norm(np.diff(P,axis=1),axis=2);bend=np.linalg.norm(P[:,2:]-P[:,:-2],axis=2);W=np.ones(P.shape[:2]);W[:,0]=0;radius=radius_ratio*scale
 locked=P-P.mean(axis=0,keepdims=True) if locked_control else None
 acc=np.zeros_like(src);frames=[];target=None;previous_reaction=0.;last_height=F[0]["shaft_base_height_px"];start=time.monotonic()
 for i,q in enumerate(F[:limit]):
  # Use actual XY/Yaw root schedule. First press as given. During pull,
  # feedback corrects height based on this model's previous normal reaction.
  height=q["shaft_base_height_px"]
  if feedback and q["phase"]=="pull" and target is not None:
   height=float(np.clip(last_height+.06*scale*np.clip((previous_reaction-target)/max(target,1e-8),-1,1),.6*scale,8*scale))
  roots=np.array([z["anchor_xy"]+[height]for z in q["hairs"]]);steps=max(substeps,math.ceil(q["dt"]/fixed_dt)) if fixed_dt else substeps;dt=max(.012,q["dt"]/steps);ref=reference_nodes(q,nodes,height,hairs,packing*scale)if tether>0 else None
  # Root anchor moves once per physical substep. No tip target/reset.
  startroot=P[:,0].copy();stats=[]
  if locked is not None:
   a=q["shaft_yaw_rad"];R=np.array([[math.cos(a),math.sin(a),0],[-math.sin(a),math.cos(a),0],[0,0,1]]);offsets=locked@R.T
  else:offsets=None
  for sub in range(1,steps+1):
   P,V,s=advance(P,V,startroot+(roots-startroot)*sub/steps,dt,W,rest,bend,radius,mu,iterations,ref,tether,matching,offsets);stats.append(s)
  reaction=float(np.mean([s["reaction"]for s in stats]));previous_reaction=reaction;last_height=height
  if q["phase"]=="diagonal_compression":target=reaction
  a=deposit(src.shape,P,radius,origin);acc|=a
  frames.append(dict(phase=q["phase"],elapsed=q["elapsed"],root_px=q["root_px"],root_height=height,shaft_yaw_rad=q["shaft_yaw_rad"],positions=P.tolist(),normal_reaction_proxy=reaction,target_reaction_proxy=target,force_error=None if q["phase"]!="pull"or target is None else reaction-target,contact_count=sum(s["contacts"]for s in stats),relative_slip_px=sum(s["tangent_slide"]for s in stats),stick_contacts=sum(s["stick_contacts"]for s in stats),max_capsule_penetration=max(s["max_capsule_penetration"]for s in stats),p95_capsule_penetration=max(s["p95_capsule_penetration"]for s in stats),remaining_capsule_contacts=stats[-1]["remaining_capsule_contacts"],max_segment_relative_error=max(s["max_segment_relative_error"]for s in stats),plane_violation=max(s["plane_violation"]for s in stats),contact_pairs=stats[-1]["contact_pairs"],ink_pixels=int(a.sum())))
 return dict(model="discrete_individual_hair_rod_PBD",mu_hair=mu,nodes_per_hair=nodes,hairs=len(hairs),iterations=iterations,substeps=substeps,tether=tether,matching=matching,fixed_dt=fixed_dt,packing=packing,locked_control=locked_control,radius_px=radius,feedback=feedback,rest_lengths=rest.tolist(),rings=[h["ring"]for h in hairs],frames=frames,source=obj["source"],origin_px=obj["origin_px"],predicted=pack(acc),observed_graph_modified=False,historical_motion_observed=False,seconds=time.monotonic()-start,units="pixels/normalized simulation; PBD reaction proxy not force calibration")
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument("json",type=Path);p.add_argument("out",type=Path);p.add_argument("--mu",type=float,default=.4);p.add_argument("--iterations",type=int,default=6);p.add_argument("--nodes",type=int,default=6);p.add_argument("--limit",type=int);p.add_argument("--tether",type=float,default=0.);p.add_argument("--substeps",type=int,default=2);p.add_argument("--radius-ratio",type=float,default=.014);p.add_argument("--matching",action="store_true");p.add_argument("--fixed-dt",type=float);p.add_argument("--packing",type=float,default=0.);p.add_argument("--locked-control",action="store_true");a=p.parse_args();r=json.loads(a.json.read_text());q=simulate(r,a.mu,a.nodes,a.iterations,limit=a.limit,tether=a.tether,substeps=a.substeps,radius_ratio=a.radius_ratio,matching=a.matching,fixed_dt=a.fixed_dt,packing=a.packing,locked_control=a.locked_control);a.out.write_text(json.dumps(q));F=q["frames"];print('mu',a.mu,'frames',len(F),'sec',q['seconds'],'contact',sum(z['contact_count']for z in F),'slip',sum(z['relative_slip_px']for z in F),'max pen',max(z['max_capsule_penetration']for z in F),'length err',max(z['max_segment_relative_error']for z in F),'plane',max(z['plane_violation']for z in F),'pixels',mask_read(q['predicted']).sum())
if __name__=="__main__":main()
