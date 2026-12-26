"""Image-supported sharp horizontal entry review; ordered guide unchanged."""
import argparse,json,math
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from .bristle_bundle import bundle
from .directional_brush import path,hair_step,coverage_hi
from .brush_physics import mask_read,pack,metrics
from .twisted_brush import hair_step as twist_hair_step

def entry_geometry(src,points,origin):
 P=np.asarray([z["position_px"]for z in points],float);p=P[0]-origin
 scale=max(.65,float(np.median([z["footprint_radius_px"]for z in points])));t=P[min(4,len(P)-1)]-P[0];t=t/max(np.linalg.norm(t),1e-9)
 if len(P)<6 or t[0]<.8:return dict(status="unsupported_direction",scale=scale)
 # Use the observed connected component containing guide start, not a
 # dictionary label. Restrict the search to an anisotropic start window.
 L,_=ndi.label(src,np.ones((3,3)));x,y=np.rint(p).astype(int)
 if not(0<=x<src.shape[1] and 0<=y<src.shape[0]) or not L[y,x]:return dict(status="guide_not_on_ink",scale=scale)
 n=np.array([-t[1],t[0]]);yy,xx=np.mgrid[:src.shape[0],:src.shape[1]];v=np.stack([xx-p[0],yy-p[1]],-1);U=v@t;V=v@n
 window=(U>=-3.8*scale)&(U<=.6*scale)&(abs(V)<=2.3*scale)
 support=(L==L[y,x])&window;YX=np.argwhere(support)
 if len(YX)<3:return dict(status="insufficient_ink",scale=scale)
 a=U[support].min();va=V[support&(U<=a+.20*scale)];apex=p+a*t+float(np.mean(va))*n
 # Search for the lower (paper +y) expansion behind the sharp leading end.
 # The root target is a candidate over observed ink, not the true historical
 # pen position. Retain original guide start and connect as a virtual action.
 wedge=support&(U>=a+.65*scale)&(U<=min(.65*scale,a+3.0*scale))&(V>=float(np.mean(va)))
 if not wedge.any():return dict(status="no_downward_expansion",scale=scale)
 vmax=float(V[wedge].max());wide=wedge&(V>=vmax-.25*scale);target=p+float(np.mean(U[wide]))*t+vmax*n
 angle=float(math.degrees(math.atan2((target-apex)[1],(target-apex)[0])))
 if not 10.<=angle<=80.:return dict(status="ambiguous_press_direction",scale=scale,observed_angle_deg=angle)
 return dict(status="observed_geometry_candidate",scale=scale,tip_start_px=(apex+origin).tolist(),press_root_target_px=(target+origin).tolist(),guide_start_px=P[0].tolist(),tangent=t.tolist(),apex_to_press_angle_deg=float(math.degrees(math.atan2((target-apex)[1],(target-apex)[0]))),support_pixels=int(support.sum()),width_increase_side="paper +y",local_window=pack(window),historical_start_confirmed=False)

def updated_path(points,geometry,compression_factor=1.4):
 scale=geometry["scale"];old=path(points,scale)
 if geometry["status"]!="observed_geometry_candidate":return old
 a=np.asarray(geometry["tip_start_px"]);b=np.asarray(geometry["press_root_target_px"]);p=np.asarray(points[0]["position_px"]);out=[]
 def add(r,c,h,phase,dt):out.append(dict(root_px=np.asarray(r).tolist(),compression_px=float(c),shaft_height_px=float(h),phase=phase,dt=float(dt),observed_centerline_px=None,shaft_axis=[0,0,1]))
 for h in (1.2,.8,.4,.1):add(a,0,h*scale,"vertical_descent",.12)
 add(a,.045*scale,0,"touch_pinned",.13)
 for t in np.linspace(0,1,13)[1:]:
  # Simultaneous pressing (load ramps slightly sooner than distance).
  add(a+t*(b-a),(.045+compression_factor*t**.72)*scale,0,"diagonal_compression",.12)
 for t in (.25,.5,.75,1.):
  add(b+t*(p-b),scale*((1-t)*(compression_factor+.045)+t*.8),0,"transition_to_guide",.10)
 out.extend(q for q in old if q["phase"]not in {"vertical_descent","touch_pinned","diagonal_compression"})
 return out

def simulate(src,points,origin,variant="geometry",yaw_deg=8.):
 geo=entry_geometry(src,points,origin);scale=geo["scale"];H=bundle(scale)
 comp=1.05 if variant in {"apex","inset"} else 1.45
 if variant=="inset" and geo["status"]=="observed_geometry_candidate":
  geo["observed_expansion_boundary_px"]=geo["press_root_target_px"]
  t=np.asarray(geo["tangent"]);n=np.array([-t[1],t[0]]);geo["press_root_target_px"]=(np.asarray(geo["press_root_target_px"])-.55*scale*n).tolist()
 P=updated_path(points,geo,comp)
 pp=np.asarray([q["root_px"]for q in P if q["phase"]=="pull"]);ds=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pp,axis=0),axis=1))];n=0;den=max(float(ds[-1]),1e-9);prev_yaw=0.
 prev=np.array(P[0]["root_px"])+np.asarray([h["free_tip_xy"]for h in H]);acc=np.zeros_like(src);frames=[];first=None;last=None;elapsed=0.
 for q in P:
  entry=q["phase"] in {"touch_pinned","diagonal_compression","transition_to_guide"} and geo["status"]=="observed_geometry_candidate"
  normal=6. if entry else 3.;spread=.85 if entry else .8
  yaw=math.radians(yaw_deg)*math.sin(math.pi*float(ds[n]/den)) if q["phase"]=="pull" else 0.
  if q["phase"]=="pull":n+=1
  z=hair_step(H,q["root_px"],prev,q["compression_px"],q["dt"],scale,normal_k=normal,body_spread=spread) if entry else twist_hair_step(H,q["root_px"],prev,q["compression_px"],q["dt"],scale,yaw,prev_yaw,body_spread=spread)
  prev_yaw=yaw;prev=np.asarray([p["tip_xy"]for p in z])
  # Entry's down-right laid hair length is the bent portion under pressure.
  # Extend along the actual elastic bend, never fill toward a dictionary
  # label. The taper stays narrow at tip; body widening is transverse.
  if entry and variant=="geometry":
   root=np.asarray(q["root_px"])
   for h,p in zip(H,z):
    e=max(0.,q["compression_px"]-h["tip_gap_px"]);tip=np.asarray(p["tip_xy"]);bend=root+np.asarray(h["free_tip_xy"])-tip;d=np.linalg.norm(bend);u=bend/max(d,1e-9);v=np.array([-u[1],u[0]])
    lay=min(d,2.5*e) if e>0 else 0.;side=min(1.,e/max(scale,1e-9))*.95*float(np.asarray(h["anchor_xy"])@v)if lay else 0.
    p["contact_end_xy"]=(tip+lay*u+side*v).tolist();p["contact_length_px"]=float(lay)
  outer=[p for p in z if p["ring"]==4];tip=np.mean([p["tip_xy"]for p in outer],0)
  if q["phase"]=="touch_pinned":first=tip.copy()
  root=np.asarray(q["root_px"]);speed=0 if last is None else float(np.linalg.norm(root-last)/q["dt"]);last=root;elapsed+=q["dt"]
  f={**q,"shaft_yaw_rad":yaw,"elapsed":elapsed,"hairs":z,"outer_tip_mean_px":tip.tolist(),"outer_tip_distance_from_touch_px":None if first is None else float(np.linalg.norm(tip-first)),"root_speed_px_per_t":speed,"outer_stick_count":sum(p["regime"]=="stick"for p in outer),"contact_count":sum(p["normal_load"]>0 for p in z),"total_normal_load":sum(p["normal_load"]for p in z),"instantaneous_tip_radius_px":max(p["tip_radius_px"]for p in z),"measured_force":None,"measured_time":None}
  a=coverage_hi(src.shape,f,origin);acc|=a.reshape(src.shape[0],6,src.shape[1],6).mean((1,3))>=.25;f["instantaneous_contact_area_px2"]=float(a.sum()/36);frames.append(f)
 return frames,acc,H,geo

def review(c,stroke=5,variant="geometry",yaw_deg=8.):
 src=mask_read(c["source"]);origin=np.asarray(c["origin_px"]);old=next(m for m in c["models"]if m["model"]=="lag");total=np.zeros_like(src);strokes=[]
 for s in old["strokes"]:
  if stroke is not None and s["stroke_index"]!=stroke:continue
  fs=[]
  for f in s["fragments"]:
   pts=f.get("points",[])
   if not f.get("simulated")or not pts:continue
   frames,m,h,g=simulate(src,pts,origin,variant,yaw_deg);total|=m;fs.append(dict(fragment_index=f["fragment_index"],hairs=h,frames=frames,prediction=pack(m),observed_points=[z["position_px"]for z in pts],entry_geometry=g,gap_contact_unknown=True))
  strokes.append(dict(stroke_index=s["stroke_index"],fragments=fs))
 return dict(character=c["character"],origin_px=c["origin_px"],source=c["source"],strokes=strokes,predicted=pack(total),model="observed_entry_geometry_review",variant=variant,yaw_deg=yaw_deg,stroke_scope=stroke,fit_metrics=metrics(src,total)if stroke is None else None,observed_graph_modified=False,historical_motion_observed=False,units="pixels and uncalibrated relative force/time")
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument("json",type=Path);p.add_argument("out",type=Path);p.add_argument("--stroke",type=int,default=5);p.add_argument("--variant",choices=["apex","geometry","inset"],default="apex");p.add_argument("--yaw",type=float,default=8.);a=p.parse_args();r=json.loads(a.json.read_text());q=review(r.get("contact",r),a.stroke,a.variant,a.yaw);a.out.write_text(json.dumps(q,ensure_ascii=False));print(q["character"],q["stroke_scope"],q["strokes"][0]["fragments"][0]["entry_geometry"])
if __name__=="__main__":main()
