"""Experimental vertical brush torsion/contact coupling, in image XY coordinates.

Positive yaw rotates +x right toward -y up. The root shaft is still
normal to paper. A reduced shear/torsion coupling changes per-hair
elastic targets; actual contact is resolved by Coulomb stick/slip.
"""
import json,argparse,math
from pathlib import Path
import numpy as np
from .brush_physics import step,mask_read,pack,metrics
from .bristle_bundle import bundle
from .directional_brush import path,coverage_hi

def rotate(yaw):
 c,s=math.cos(yaw),math.sin(yaw);return np.array([[c,s],[-s,c]])

def hair_step(hairs,root,prev,compression,dt,scale,yaw,prev_yaw=0.,body_spread=.8,torsion_coupling=.8):
 root=np.asarray(root,float);R=rotate(yaw);I=np.eye(2);res=[]
 for h,q in zip(hairs,prev):
  e=max(0.,compression-h["tip_gap_px"]);anchor=R@np.asarray(h["anchor_xy"])
  free=R@np.asarray(h["free_tip_xy"])
  # Reduced torsion/bend coupling: the imposed shaft rotation shears the
  # existing lag vector, producing lateral elastic load; not direct
  # forced tip translation. At zero yaw this exactly reduces to prior
  # directional-body model. At stick, the tip stays fixed.
  lag=root-q
  shear=torsion_coupling*((R-I)@lag)
  target=root+free+shear
  tip,N,regime=step(target,q,e,dt=dt,k=h["k"],c=h["c"],kn=3.,mus=.45,muk=.26)
  bend=target-tip;length=float(np.linalg.norm(bend));u=bend/max(length,1e-9);v=np.array([-u[1],u[0]])
  lay=min(length,max(0.,1.45*e)) if N>0 else 0.
  side=min(1.,e/max(scale,1e-6))*body_spread*float(anchor@v) if lay>0 else 0.
  end=tip+lay*u+side*v;rad=(.12*scale+.14*math.sqrt(e*scale))if N>0 else 0.
  res.append(dict(ring=h["ring"],anchor_xy=(root+anchor).tolist(),tip_xy=tip.tolist(),contact_end_xy=end.tolist(),normal_load=N,regime=regime,tip_height_px=max(0.,h["tip_gap_px"]-compression),contact_radius_px=rad,tip_radius_px=(.06*scale+.075*math.sqrt(e*scale))if N>0 else 0.,contact_length_px=lay,free_length_px=h["free_length_px"],bend_px=length,torsion_shear_px=shear.tolist(),shaft_yaw_rad=yaw))
 return res

def simulate(points,shape,origin,max_yaw_deg=8.,offset=.8,body_spread=.8):
 scale=max(.65,float(np.median([p["footprint_radius_px"]for p in points])));hairs=bundle(scale);P=path(points,scale,offset)
 pp=np.asarray([q["root_px"]for q in P if q["phase"]=="pull"]);ds=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pp,axis=0),axis=1))];n=0;den=max(float(ds[-1]),1e-9)
 prev=np.array(P[0]["root_px"])+np.asarray([h["free_tip_xy"]for h in hairs]);frames=[];elapsed=0.;acc=np.zeros(shape,bool);hi=np.zeros((shape[0]*6,shape[1]*6),bool);last=None;first_tip=None;prev_yaw=0.
 for x in P:
  yaw=math.radians(max_yaw_deg)*math.sin(math.pi*float(ds[n]/den)) if x["phase"]=="pull" else 0.
  if x["phase"]=="pull":n+=1
  dt=x["dt"];H=hair_step(hairs,x["root_px"],prev,x["compression_px"],dt,scale,yaw,prev_yaw,body_spread);prev=np.asarray([h["tip_xy"]for h in H]);elapsed+=dt
  root=np.asarray(x["root_px"]);v=0. if last is None else float(np.linalg.norm(root-last)/dt);last=root
  outer=[z for z in H if z["ring"]==4];tip=np.mean([z["tip_xy"]for z in outer],0)
  if x["phase"]=="touch_pinned":first_tip=tip.copy()
  f={**x,"dt":dt,"elapsed":elapsed,"hairs":H,"contact_count":sum(z["normal_load"]>0 for z in H),"total_normal_load":sum(z["normal_load"]for z in H),"outer_tip_mean_px":tip.tolist(),"outer_tip_distance_from_touch_px":None if first_tip is None else float(np.linalg.norm(tip-first_tip)),"root_speed_px_per_t":v,"outer_stick_count":sum(z["regime"]=="stick"for z in outer),"shaft_yaw_rad":yaw,"shaft_yaw_rate_rad_per_t":(yaw-prev_yaw)/dt,"measured_force":None,"measured_time":None}
  z=coverage_hi(shape,f,origin);hi|=z;acc|=z.reshape(shape[0],6,shape[1],6).mean((1,3))>=.25
  yy,xx=np.where(z)
  f["contact_width_y_px"]=float((yy.max()-yy.min()+1)/6)if len(yy)else 0.;f["instantaneous_contact_area_px2"]=float(z.sum()/36);f["instantaneous_tip_radius_px"]=max(h["tip_radius_px"]for h in H);frames.append(f);prev_yaw=yaw
 return frames,acc,hairs

def review(c,stroke_index=5,max_yaw_deg=8.):
 src=mask_read(c["source"]);origin=np.asarray(c["origin_px"]);old=next(m for m in c["models"]if m["model"]=="lag");total=np.zeros_like(src);strokes=[]
 for s in old["strokes"]:
  if stroke_index is not None and s["stroke_index"]!=stroke_index:continue
  fs=[]
  for f in s["fragments"]:
   pts=f.get("points",[])
   if not f.get("simulated")or not pts:continue
   frames,m,h=simulate(pts,src.shape,origin,max_yaw_deg);total|=m
   fs.append(dict(fragment_index=f["fragment_index"],hairs=h,frames=frames,prediction=pack(m),observed_points=[z["position_px"]for z in pts],gap_contact_unknown=True))
  strokes.append(dict(stroke_index=s["stroke_index"],fragments=fs))
 return dict(character=c["character"],origin_px=c["origin_px"],source=c["source"],strokes=strokes,predicted=pack(total),model="vertical_torsion_coupled_pinned_bundle",yaw_convention="image XY +x right +y down; positive yaw maps +x to -y",yaw_max_deg=max_yaw_deg,stroke_scope=stroke_index,fit_metrics=metrics(src,total)if stroke_index is None else None,observed_graph_modified=False,historical_motion_observed=False,units="pixels and uncalibrated normalized time/load")
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument("json",type=Path);p.add_argument("out",type=Path);p.add_argument("--stroke",type=int,default=5);p.add_argument("--yaw",type=float,default=8.);a=p.parse_args();r=json.loads(a.json.read_text());q=review(r.get("contact",r),a.stroke,a.yaw);a.out.write_text(json.dumps(q,ensure_ascii=False));print(q["character"],q["yaw_max_deg"],q["stroke_scope"])
if __name__=="__main__":main()
