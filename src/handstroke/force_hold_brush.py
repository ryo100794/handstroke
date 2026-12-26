"""Force-held horizontal pull: vertical axis, retained tip state, length constraints.

Normal force law includes a reduced geometric shortening correction due
to prior lateral bend. Total contact force is inverted per step. No
measured absolute material law; the force values are relative units.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
from .brush_physics import step,mask_read,pack,metrics
from .bristle_bundle import bundle
from .entry_geometry import entry_geometry
from .laid_brush import make_path,coherent_curve
from .twisted_brush import rotate
from .directional_brush import coverage_hi

def hold_path(points,geo,H0,Lmax,guide_aligned=False):
 p=make_path(points,geo,H0,Lmax,1.);out=[]
 shift=np.asarray(geo["press_root_target_px"])-np.asarray(geo["guide_start_px"])if geo["status"]=="observed_geometry_candidate"else np.zeros(2)
 arc=0.;last_guide=None;active_shift=shift.copy();tangent=np.asarray(geo.get("tangent",[1.,0.]))
 for q in p:
  if q["phase"]=="transition_to_guide":continue
  z=dict(q)
  if q["phase"] not in {"vertical_descent","touch_pinned","diagonal_compression"}:
   # Same displacement sequence as observed guide, but root starts from
   # completed press (no artificial upward jump or contact reset).
   if guide_aligned and q["phase"]=="pull":
    g=np.asarray(q["root_px"]);arc+=0 if last_guide is None else float(np.linalg.norm(g-last_guide));last_guide=g
    # Gradual guidance of the body midpoint, no jump/reset; let the root
    # lead the guide as the side-contact segment sweeps behind it.
    alpha=1-math.exp(-arc/max(.1,2.5*geo["scale"]));active_shift=(1-alpha)*shift+alpha*geo["scale"]*tangent
   z["root_px"]=(np.asarray(q["root_px"])+(active_shift if guide_aligned else shift)).tolist()
  out.append(z)
 return out

def effective_gaps(H,root,prior,yaw):
 root=np.asarray(root,float);R=rotate(yaw)
 return np.asarray([h["tip_gap_px"]+.40*float(np.linalg.norm(root+R@np.asarray(h["free_tip_xy"])-q)**2)/(2*h["free_length_px"])for h,q in zip(H,prior)])
def force_for(compression,gaps):return float(3*np.maximum(0.,compression-gaps).sum())
def solve_compression(target,gaps):
 lo=0.;hi=max(1.,float(gaps.max())+target/3+1)
 for _ in range(48):
  mid=(lo+hi)*.5
  if force_for(mid,gaps)<target:lo=mid
  else:hi=mid
 return (lo+hi)*.5

def held_step(H,root,prior,compression,dt,scale,H0,yaw):
 root=np.asarray(root,float);R=rotate(yaw);gaps=effective_gaps(H,root,prior,yaw);height=max(.2*scale,H0-compression);out=[]
 for z,prev,g in zip(H,prior,gaps):
  anchor=root+R@np.asarray(z["anchor_xy"]);e=max(0.,compression-g);shear=.8*(R-np.eye(2))@(root-prev);target=root+R@np.asarray(z["free_tip_xy"])+shear
  tip,N,regime=step(target,prev,e,dt=dt,k=z["k"],c=z["c"],kn=3.,mus=.45,muk=.26)
  length_clip=False
  if N>0:
   ce,l,free,curve,total=coherent_curve(tip,anchor,root,height,z["free_length_px"],.8)
   # An elastic approximation cannot stretch an inextensible hair.
   # If static force projection gives no feasible geometry even with
   # zero laid span, minimal constraint-induced slip restores feasibility.
   if total>z["free_length_px"]+1e-5:
    lo,hi=0.,1.
    for _ in range(24):
     a=(lo+hi)*.5;t=tip+a*(anchor-tip)
     zz=coherent_curve(t,anchor,root,height,z["free_length_px"],.8)
     if zz[-1]>z["free_length_px"]:lo=a
     else:hi=a
    tip=tip+hi*(anchor-tip);ce,l,free,curve,total=coherent_curve(tip,anchor,root,height,z["free_length_px"],.8);regime="length_limit_slip";length_clip=True
  else:
   tip_z=max(0.,g-compression);ce=tip;l=0.;free=float(np.linalg.norm(np.r_[anchor-tip,height-tip_z]));total=free;curve=[[float(tip[0]),float(tip[1]),tip_z],[float(anchor[0]),float(anchor[1]),height]]
  out.append(dict(ring=z["ring"],anchor_xy=anchor.tolist(),tip_xy=tip.tolist(),contact_end_xy=np.asarray(ce).tolist(),normal_load=N,regime=regime,tip_height_px=max(0.,g-compression),contact_radius_px=(.19-.035*.8)*scale if N>0 else 0.,tip_radius_px=(.055*scale+.055*math.sqrt(min(e,scale)*scale))if N>0 else 0.,contact_length_px=l,free_arc_length_px=free,total_curve_length_px=total,free_length_px=z["free_length_px"],length_bound_exceeded=bool(N>0 and total>z["free_length_px"]+1e-5),length_limit_slip=length_clip,curve_xyz=curve,bend_px=float(np.linalg.norm(target-tip)),effective_compression=e,effective_gap=float(g)))
 return out

def simulate(src,points,origin,hold=True,yaw_deg=8.,guide_aligned=False):
 geo=entry_geometry(src,points,origin);scale=geo["scale"];H=bundle(scale);Lmax=max(z["free_length_px"]for z in H);H0=math.sqrt(Lmax**2-scale**2)*.98;P=hold_path(points,geo,H0,Lmax,guide_aligned)
 pp=np.asarray([q["root_px"]for q in P if q["phase"]=="pull"]);ds=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pp,axis=0),axis=1))];n=0;den=max(float(ds[-1]),1e-9)
 prev=np.array(P[0]["root_px"])+np.asarray([z["free_tip_xy"]for z in H]);acc=np.zeros_like(src);frames=[];first=None;last=None;elapsed=0.;target_force=None
 for q0 in P:
  q=dict(q0);yaw=math.radians(yaw_deg)*math.sin(math.pi*float(ds[n]/den)) if q["phase"]=="pull" else 0.
  if q["phase"]=="pull":n+=1
  gaps=effective_gaps(H,q["root_px"],prev,yaw)
  if hold and q["phase"]=="pull"and target_force is not None:q["compression_px"]=solve_compression(target_force,gaps)
  hair=held_step(H,q["root_px"],prev,q["compression_px"],q["dt"],scale,H0,yaw);prev=np.asarray([z["tip_xy"]for z in hair]);root=np.asarray(q["root_px"]);speed=0 if last is None else float(np.linalg.norm(root-last)/q["dt"]);last=root;elapsed+=q["dt"]
  N=sum(z["normal_load"]for z in hair)
  if q["phase"]=="diagonal_compression":target_force=N
  outer=[z for z in hair if z["ring"]==4];tip=np.mean([z["tip_xy"]for z in outer],0)
  if q["phase"]=="touch_pinned":first=tip.copy()
  f={**q,"elapsed":elapsed,"shaft_yaw_rad":yaw,"shaft_base_height_px":max(.2*scale,H0-q["compression_px"])+q["shaft_height_px"],"hairs":hair,"outer_tip_mean_px":tip.tolist(),"outer_tip_distance_from_touch_px":None if first is None else float(np.linalg.norm(tip-first)),"root_speed_px_per_t":speed,"outer_stick_count":sum(z["regime"]=="stick"for z in outer),"contact_count":sum(z["normal_load"]>0 for z in hair),"total_normal_load":N,"target_hold_force":target_force,"force_error":None if q["phase"]!="pull"or target_force is None else N-target_force,"outer_median_laid_length_px":float(np.median([z["contact_length_px"]for z in outer])),"outer_max_laid_length_px":max(z["contact_length_px"]for z in outer),"length_exceed_count":sum(z["length_bound_exceeded"]for z in hair),"length_limit_slips":sum(z["length_limit_slip"]for z in hair),"instantaneous_tip_radius_px":max(z["tip_radius_px"]for z in hair),"measured_force":None,"measured_time":None}
  a=coverage_hi(src.shape,f,origin);acc|=a.reshape(src.shape[0],6,src.shape[1],6).mean((1,3))>=.25;f["instantaneous_contact_area_px2"]=float(a.sum()/36);frames.append(f)
 return frames,acc,H,geo

def review(c,stroke=5,hold=True,guide_aligned=False):
 src=mask_read(c["source"]);origin=np.asarray(c["origin_px"]);old=next(m for m in c["models"]if m["model"]=="lag");total=np.zeros_like(src);S=[]
 for s in old["strokes"]:
  if stroke is not None and s["stroke_index"]!=stroke:continue
  fs=[]
  for f in s["fragments"]:
   pts=f.get("points",[])
   if not f.get("simulated")or not pts:continue
   frames,m,h,g=simulate(src,pts,origin,hold,guide_aligned=guide_aligned);total|=m;fs.append(dict(fragment_index=f["fragment_index"],hairs=h,frames=frames,prediction=pack(m),observed_points=[z["position_px"]for z in pts],entry_geometry=g,gap_contact_unknown=True))
  S.append(dict(stroke_index=s["stroke_index"],fragments=fs))
 return dict(character=c["character"],origin_px=c["origin_px"],source=c["source"],strokes=S,predicted=pack(total),model="force_held_side_contact",hold=hold,guide_aligned=guide_aligned,stroke_scope=stroke,fit_metrics=metrics(src,total)if stroke is None else None,observed_graph_modified=False,historical_motion_observed=False,units="pixels and uncalibrated relative force/time")
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument("json",type=Path);p.add_argument("out",type=Path);p.add_argument("--stroke",type=int,default=5);p.add_argument("--release-control",action="store_true");p.add_argument("--guide-aligned",action="store_true");a=p.parse_args();r=json.loads(a.json.read_text());q=review(r.get("contact",r),a.stroke,not a.release_control,a.guide_aligned);a.out.write_text(json.dumps(q,ensure_ascii=False,default=lambda z:z.item() if isinstance(z,np.generic) else str(z)));print(q["character"],q["stroke_scope"],q["hold"])
if __name__=="__main__":main()
