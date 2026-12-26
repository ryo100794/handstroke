"""Length-constrained side-contact brush entry, with actual 3D curve coordinates.

Pin sharp endpoint; lower vertical shaft while translating toward
observed down-right boundary. Each hair has a paper segment and a free
quadratic-bezier span tangent to paper. Length is conserved as an upper
bound; free curve is a reduced geometric contact model, not FEM.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
from .brush_physics import step,mask_read,pack,metrics
from .bristle_bundle import bundle
from .entry_geometry import entry_geometry,updated_path
from .twisted_brush import hair_step as twist_step
from .directional_brush import coverage_hi

T=np.linspace(0,1,21)
def arc(d,h,l):
 # From contact termination to root, horizontal tangent at contact.
 a=l;control=l+.42*(d-l);x=(1-T)**2*a+2*(1-T)*T*control+T*T*d;z=T*T*h
 return float(np.hypot(np.diff(x),np.diff(z)).sum()),x,z

def laid_span(d,h,L):
 """Largest paper segment whose free curved span fits the free length."""
 if d<1e-9 or L<=0:return 0.
 if arc(d,h,0.)[0]>L:return 0.
 if d+h<=L:return d
 lo,hi=0.,d
 for _ in range(24):
  m=(lo+hi)*.5
  if m+arc(d,h,m)[0]<=L:lo=m
  else:hi=m
 return lo

def curve_3d(tip,anchor,h,L,gap=0.):
 tip=np.asarray(tip);anchor=np.asarray(anchor);dv=anchor-tip;d=float(np.linalg.norm(dv));u=dv/max(d,1e-9)
 l=laid_span(d,h,L);fn,x,z=arc(d,h,l);end=tip+l*u
 P=[[*tip,0.], [*end,0.]]+[[*(tip+u*a),float(b)]for a,b in zip(x[1:],z[1:])]
 # Contact body lies on z=0; remaining curve is above paper.
 return end,l,fn,np.asarray(P).tolist(),l+fn

def coherent_curve(tip,anchor,root,h,L,cohesion):
 tip=np.asarray(tip);anchor=np.asarray(anchor);root=np.asarray(root)
 a=anchor-tip;b=root-tip;d=float(np.linalg.norm(a));dr=float(np.linalg.norm(b))
 u=(1-cohesion)*a/max(d,1e-9)+cohesion*b/max(dr,1e-9);u=u/max(np.linalg.norm(u),1e-9)
 def free(l):
  start=tip+l*u;control=start+.42*np.linalg.norm(anchor-start)*u
  P=(1-T[:,None])**2*start+2*(1-T[:,None])*T[:,None]*control+T[:,None]**2*anchor
  z=T*T*h;C=np.c_[P,z];length=float(np.linalg.norm(np.diff(C,axis=0),axis=1).sum());return length,C
 lo,hi=0.,max(0.,min(dr,(1-cohesion)*d+cohesion*dr))
 if free(0)[0]<=L:
  for _ in range(24):
   m=(lo+hi)*.5
   if m+free(m)[0]<=L:lo=m
   else:hi=m
 length,C=free(lo);end=tip+lo*u;return end,lo,length,[[*tip,0.],[*end,0.]]+C[1:].tolist(),lo+length

def make_path(points,geo,H0,Lmax,deep_factor=1.):
 scale=geo["scale"];P=updated_path(points,geo,1.05)
 if geo["status"]!="observed_geometry_candidate":return P
 a=np.asarray(geo["tip_start_px"]);b=np.asarray(geo["press_root_target_px"]);d=float(np.linalg.norm(b-a))
 # Deep lowering needed to fit bent side along actual apex→boundary.
 # h_target ~= L-d, then a small curvature margin. Not a measured force.
 target=max(.6*scale,Lmax-d-.15*scale);compression=max(.9*scale,(H0-target)*deep_factor)
 for q in P:
  if q["phase"]=="diagonal_compression":
   t=float(np.linalg.norm(np.asarray(q["root_px"])-a)/max(d,1e-8))
   q["compression_px"]=(.045*scale)+(compression-.045*scale)*t**.72
  elif q["phase"]=="transition_to_guide":
   # Keep prior XY route. Release through the initial transition.
   t=float(np.linalg.norm(np.asarray(q["root_px"])-b)/max(np.linalg.norm(np.asarray(geo["guide_start_px"])-b),1e-8))
   q["compression_px"]=compression*(1-t)+.8*scale*t
 return P

def laid_step(H,root,prev,compression,dt,scale,H0,cohesion=0.):
 root=np.asarray(root,float);res=[];h=max(.2*scale,H0-compression)
 for z,q in zip(H,prev):
  anchor=root+np.asarray(z["anchor_xy"]);e=max(0.,compression-z["tip_gap_px"]);target=root+np.asarray(z["free_tip_xy"])
  tip,N,regime=step(target,q,e,dt=dt,k=z["k"],c=z["c"],kn=3.,mus=.45,muk=.26)
  if N>0:
   ce,l,free,curve,total=(coherent_curve(tip,anchor,root,h,z["free_length_px"],cohesion)if cohesion>0 else curve_3d(tip,anchor,h,z["free_length_px"]))
  else:
   # Air geometry is explicitly not ink. Gap from paper is retained.
   tip_z=max(0.,z["tip_gap_px"]-compression);ce=tip;l=0.;free=float(np.linalg.norm(np.r_[anchor-tip,h-tip_z]));total=free
   curve=[[float(tip[0]),float(tip[1]),tip_z],[float(anchor[0]),float(anchor[1]),h]]
  # A small fixed hair-side radius with a tapered sharp endpoint; line
  # width primarily comes from the fan of actual laid hair segments.
  rad=(.19-.035*cohesion)*scale if N>0 else 0.;tr=.055*scale+.055*math.sqrt(min(e,scale)*scale) if N>0 else 0.
  res.append(dict(ring=z["ring"],anchor_xy=anchor.tolist(),tip_xy=tip.tolist(),contact_end_xy=np.asarray(ce).tolist(),normal_load=N,regime=regime,tip_height_px=max(0.,z["tip_gap_px"]-compression),contact_radius_px=rad,tip_radius_px=tr,contact_length_px=l,free_arc_length_px=free,total_curve_length_px=total,free_length_px=z["free_length_px"],length_bound_exceeded=bool(total>z["free_length_px"]+1e-5),curve_xyz=curve,bend_px=float(np.linalg.norm(target-tip))))
 return res

def simulate(src,points,origin,deep_factor=1.,yaw_deg=8.,cohesion=0.):
 geo=entry_geometry(src,points,origin);scale=geo["scale"];H=bundle(scale);Lmax=max(z["free_length_px"]for z in H);H0=math.sqrt(Lmax**2-scale**2)*.98
 P=make_path(points,geo,H0,Lmax,deep_factor);pp=np.asarray([q["root_px"]for q in P if q["phase"]=="pull"]);ds=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pp,axis=0),axis=1))];n=0;den=max(float(ds[-1]),1e-9)
 prev=np.array(P[0]["root_px"])+np.asarray([z["free_tip_xy"]for z in H]);acc=np.zeros_like(src);frames=[];first=None;last=None;elapsed=0.;prev_yaw=0.
 for q in P:
  isentry=q["phase"]in {"touch_pinned","diagonal_compression","transition_to_guide"} and geo["status"]=="observed_geometry_candidate"
  yaw=math.radians(yaw_deg)*math.sin(math.pi*float(ds[n]/den))if q["phase"]=="pull"else 0.
  if q["phase"]=="pull":n+=1
  hair=laid_step(H,q["root_px"],prev,q["compression_px"],q["dt"],scale,H0,cohesion)if isentry else twist_step(H,q["root_px"],prev,q["compression_px"],q["dt"],scale,yaw,prev_yaw,.8)
  prev_yaw=yaw;prev=np.asarray([z["tip_xy"]for z in hair]);root=np.asarray(q["root_px"]);speed=0 if last is None else float(np.linalg.norm(root-last)/q["dt"]);last=root;elapsed+=q["dt"]
  outer=[z for z in hair if z["ring"]==4];tip=np.mean([z["tip_xy"]for z in outer],0)
  if q["phase"]=="touch_pinned":first=tip.copy()
  f={**q,"elapsed":elapsed,"shaft_yaw_rad":yaw,"shaft_base_height_px":max(.2*scale,H0-q["compression_px"])+q["shaft_height_px"],"hairs":hair,"outer_tip_mean_px":tip.tolist(),"outer_tip_distance_from_touch_px":None if first is None else float(np.linalg.norm(tip-first)),"root_speed_px_per_t":speed,"outer_stick_count":sum(z["regime"]=="stick"for z in outer),"contact_count":sum(z["normal_load"]>0 for z in hair),"total_normal_load":sum(z["normal_load"]for z in hair),"instantaneous_tip_radius_px":max(z["tip_radius_px"]for z in hair),"outer_median_laid_length_px":float(np.median([z["contact_length_px"]for z in outer])),"outer_max_laid_length_px":max(z["contact_length_px"]for z in outer),"length_exceed_count":sum(z.get("length_bound_exceeded",False)for z in hair),"measured_force":None,"measured_time":None}
  a=coverage_hi(src.shape,f,origin);acc|=a.reshape(src.shape[0],6,src.shape[1],6).mean((1,3))>=.25;f["instantaneous_contact_area_px2"]=float(a.sum()/36);frames.append(f)
 return frames,acc,H,geo

def review(c,stroke=5,deep_factor=1.,yaw_deg=8.,cohesion=0.):
 src=mask_read(c["source"]);origin=np.asarray(c["origin_px"]);old=next(m for m in c["models"]if m["model"]=="lag");total=np.zeros_like(src);strokes=[]
 for s in old["strokes"]:
  if stroke is not None and s["stroke_index"]!=stroke:continue
  fs=[]
  for f in s["fragments"]:
   pts=f.get("points",[])
   if not f.get("simulated")or not pts:continue
   frames,m,h,g=simulate(src,pts,origin,deep_factor,yaw_deg,cohesion);total|=m;fs.append(dict(fragment_index=f["fragment_index"],hairs=h,frames=frames,prediction=pack(m),observed_points=[z["position_px"]for z in pts],entry_geometry=g,gap_contact_unknown=True))
  strokes.append(dict(stroke_index=s["stroke_index"],fragments=fs))
 return dict(character=c["character"],origin_px=c["origin_px"],source=c["source"],strokes=strokes,predicted=pack(total),model="length_constrained_side_contact",deep_factor=deep_factor,yaw_deg=yaw_deg,cohesion=cohesion,stroke_scope=stroke,fit_metrics=metrics(src,total)if stroke is None else None,observed_graph_modified=False,historical_motion_observed=False,units="pixels and uncalibrated relative force/time")
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument("json",type=Path);p.add_argument("out",type=Path);p.add_argument("--stroke",type=int,default=5);p.add_argument("--deep-factor",type=float,default=1.);p.add_argument("--cohesion",type=float,default=0.);a=p.parse_args();r=json.loads(a.json.read_text());q=review(r.get("contact",r),a.stroke,a.deep_factor,cohesion=a.cohesion);a.out.write_text(json.dumps(q,ensure_ascii=False));print(q["character"],q["stroke_scope"],q["deep_factor"])
if __name__=="__main__":main()
