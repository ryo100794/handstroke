"""Directional compressed bundle with pinned first contact.

Root moves XY diagonally while continuing the vertical press. A shaft is
always vertical. Dry friction can pin the tip, causing a bent bundle.
No isotropic radial splay is used. Low-dimensional, not beam FEM.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
from .bristle_bundle import bundle,trajectory as prior_path
from .brush_physics import step,mask_read,pack,metrics

def path(points,scale,offset=.8):
 prev=prior_path(points,scale,offset)
 # Replace stationary press followed by translation by simultaneous
 # translation and increased compression after initial tip contact.
 start=np.asarray(prev[0]["root_px"]);first=np.asarray(points[0]["position_px"]);out=[]
 def state(r,z,h,phase,dt,observed=None):
  out.append(dict(root_px=np.asarray(r).tolist(),compression_px=float(z),shaft_height_px=float(h),phase=phase,dt=float(dt),observed_centerline_px=observed,shaft_axis=[0,0,1]))
 for q in prev[:4]:out.append(q)
 state(start,.045*scale,0.,"touch_pinned",.13)
 # Outer tip is held at the original point while force rises.
 for t in np.linspace(0,1,9)[1:]:
  state(start+t*(first-start),(.045+1.02*t)*scale,0.,"diagonal_compression",.12)
 # Keep existing guide order. Replace terminal/corner motions by
 # simultaneous lower/re-press along their already chosen XY vectors.
 for q in prev:
  if q["phase"] in {"vertical_descent","initial_contact","diagonal_press"}:continue
  out.append(q)
 return out

def hair_step(hairs,root,previous,compression,dt,scale,normal_k=3.0,body_spread=0.):
 root=np.asarray(root,float);res=[]
 for h,q in zip(hairs,previous):
  # No radial splay. The elastic target is the undeformed pointed
  # endpoint; newly contacting inner hairs have shorter lengths.
  e=max(0.,compression-h["tip_gap_px"]);target=root+np.asarray(h["free_tip_xy"])
  tip,N,regime=step(target,q,e,dt=dt,k=h["k"],c=h["c"],kn=normal_k,mus=.45,muk=.26)
  bend=target-tip;length=float(np.linalg.norm(bend))
  # Bundle lays a directional segment toward the moving root.
  # Contact length proxy is bounded by real deflection and compression.
  lay=min(length,max(0.,1.45*e)) if N>0 else 0.
  u=bend/max(length,1e-9);v=np.array([-u[1],u[0]]);
  # Optional transverse laying of the contact body, projected from each
  # hair's anchor perpendicular to the bent direction. Tip remains
  # unchanged; this is not radial expansion of the initial pointed end.
  side=min(1.,e/max(scale,1e-6))*body_spread*float(np.asarray(h["anchor_xy"])@v) if lay>0 else 0.
  contact_end=tip+lay*u+side*v;rad=(.12*scale+.14*math.sqrt(e*scale)) if N>0 else 0.
  res.append(dict(ring=h["ring"],tip_xy=tip.tolist(),contact_end_xy=contact_end.tolist(),anchor_xy=(root+np.asarray(h["anchor_xy"])).tolist(),tip_height_px=max(0.,h["tip_gap_px"]-compression),normal_load=N,regime=regime,contact_radius_px=rad,tip_radius_px=(.06*scale+.075*math.sqrt(e*scale)) if N>0 else 0.,contact_length_px=lay,free_length_px=h["free_length_px"],bend_px=length))
 return res

def coverage_hi(shape,frame,origin,ss=6):
 h,w=shape;out=np.zeros((h*ss,w*ss),bool)
 for z in frame["hairs"]:
  if z["normal_load"]<=0:continue
  a=np.asarray(z["tip_xy"])-origin;b=np.asarray(z["contact_end_xy"])-origin;d=b-a
  rr=z["contact_radius_px"];tr=z["tip_radius_px"]
  x0=max(0,int(math.floor((min(a[0],b[0])-rr+.5)*ss)));x1=min(w*ss,int(math.ceil((max(a[0],b[0])+rr+.5)*ss)))
  y0=max(0,int(math.floor((min(a[1],b[1])-rr+.5)*ss)));y1=min(h*ss,int(math.ceil((max(a[1],b[1])+rr+.5)*ss)))
  if x1<=x0 or y1<=y0:continue
  xx=(np.arange(x0,x1)+.5)/ss-.5;yy=(np.arange(y0,y1)+.5)/ss-.5
  X,Y=np.meshgrid(xx,yy);v=np.stack([X,Y],-1)-a
  t=np.clip(np.sum(v*d,axis=-1)/max(float(d@d),1e-9),0,1)
  r=tr+(rr-tr)*t
  out[y0:y1,x0:x1]|=np.sum((v-t[...,None]*d)**2,axis=-1)<=r*r
 return out

def raster(shape,frame,origin):
 x=coverage_hi(shape,frame,origin);h,w=shape
 return x.reshape(h,6,w,6).mean((1,3))>=.25

def simulate(points,shape,origin,speed_factor=1.,offset=.8,body_spread=0.):
 scale=max(.65,float(np.median([p["footprint_radius_px"]for p in points])));hairs=bundle(scale);P=path(points,scale,offset)
 prev=np.array(P[0]["root_px"])+np.asarray([h["free_tip_xy"]for h in hairs]);acc=np.zeros(shape,bool);frames=[];elapsed=0.;first_tip=None;last=None;hi_acc=np.zeros((shape[0]*6,shape[1]*6),bool)
 for x in P:
  dt=x["dt"]/speed_factor;H=hair_step(hairs,x["root_px"],prev,x["compression_px"],dt,scale,body_spread=body_spread);prev=np.asarray([h["tip_xy"]for h in H]);elapsed+=dt
  outer=[h for h in H if h["ring"]==4];tip=np.mean([h["tip_xy"]for h in outer],axis=0)
  if x["phase"]=="touch_pinned":first_tip=tip.copy()
  root=np.asarray(x["root_px"]);v=0. if last is None else float(np.linalg.norm(root-last)/dt);last=root
  f={**x,"dt":dt,"elapsed":elapsed,"hairs":H,"contact_count":sum(h["normal_load"]>0 for h in H),"total_normal_load":sum(h["normal_load"]for h in H),"outer_tip_mean_px":tip.tolist(),"outer_tip_distance_from_touch_px":None if first_tip is None else float(np.linalg.norm(tip-first_tip)),"root_speed_px_per_t":v,"outer_stick_count":sum(h["regime"]=="stick"for h in outer),"measured_force":None,"measured_time":None}
  z=coverage_hi(shape,f,origin);hi_acc|=z;f["instantaneous_contact_area_px2"]=float(z.sum()/36);f["cumulative_contact_area_px2"]=float(hi_acc.sum()/36);f["instantaneous_tip_radius_px"]=max(h["tip_radius_px"]for h in H);acc|=z.reshape(shape[0],6,shape[1],6).mean((1,3))>=.25;frames.append(f)
 return frames,acc,hairs

def review(c,stroke_index=None,body_spread=0.,fit_entry=False):
 src=mask_read(c["source"]);origin=np.asarray(c["origin_px"]);old=next(m for m in c["models"]if m["model"]=="lag");total=np.zeros_like(src);strokes=[]
 for s in old["strokes"]:
  if stroke_index is not None and s["stroke_index"]!=stroke_index:continue
  fs=[]
  for f in s["fragments"]:
   pts=f.get("points",[])
   if not f.get("simulated")or not pts:continue
   offset=.8;trials=[]
   if fit_entry:
    p=np.asarray(pts[0]["position_px"])-origin;scale=max(.65,float(np.median([z["footprint_radius_px"]for z in pts])))
    yy,xx=np.mgrid[:src.shape[0],:src.shape[1]];local=(xx-p[0])**2+(yy-p[1])**2<=(3*scale)**2
    diag=np.array([1.,1.])/math.sqrt(2)
    for a in (.45,.8,1.2,1.6):
     z=p-a*scale*diag;x,y=np.rint(z).astype(int)
     # Directional evidence from actual source: fraction of ink around tip,
     # and a small preference for proximity to the NW edge of the ink.
     if not(0<=x<src.shape[1] and 0<=y<src.shape[0]):continue
     d=(xx-z[0])**2+(yy-z[1])**2;near=d<=max(.8,.4*scale)**2
     ahead=((xx-z[0])*diag[0]+(yy-z[1])*diag[1])>=-.3*scale
     support=float((src&near).sum()/max(near.sum(),1))
     northwest=float((src&local&~ahead).sum()/max((src&local).sum(),1))
     trials.append(dict(offset=a,support=support,northwest_ink_fraction=northwest,score=support-.55*northwest))
    if trials:offset=max(trials,key=lambda z:(z["score"],-z["offset"]))["offset"]
   frames,m,h=simulate(pts,src.shape,origin,offset=offset,body_spread=body_spread);total|=m
   fs.append(dict(fragment_index=f["fragment_index"],hairs=h,frames=frames,prediction=pack(m),entry_offset_r=offset,entry_source_trials=trials,observed_points=[z["position_px"]for z in pts],gap_contact_unknown=True))
  strokes.append(dict(stroke_index=s["stroke_index"],fragments=fs))
 return dict(character=c["character"],origin_px=c["origin_px"],source=c["source"],strokes=strokes,predicted=pack(total),fit_metrics=metrics(src,total) if stroke_index is None else None,model="directional_pinned_bundle",body_spread=body_spread,fit_entry=fit_entry,stroke_scope=stroke_index,observed_graph_modified=False,historical_motion_observed=False,units="image px and uncalibrated normalized time/load")
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument("json",type=Path);p.add_argument("out",type=Path);p.add_argument("--stroke",type=int);p.add_argument("--body-spread",type=float,default=0.);p.add_argument("--fit-entry",action="store_true");a=p.parse_args();r=json.loads(a.json.read_text());q=review(r.get("contact",r),a.stroke,a.body_spread,a.fit_entry);a.out.write_text(json.dumps(q,ensure_ascii=False));print(q["character"],q["stroke_scope"],q["fit_metrics"])
if __name__=="__main__":main()
