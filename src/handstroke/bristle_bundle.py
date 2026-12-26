"""Uncalibrated tapered multi-bristle reduced-order contact model.

Each hair has its own free length, initial curved locus, normal contact
threshold, Kelvin-Voigt bending mode, and Coulomb friction state. The
shaft remains vertical. This is a discrete bundle model, not continuum FEM.
"""
import math,json,argparse
from pathlib import Path
import numpy as np
from .brush_physics import step,mask_read,pack,metrics

def bundle(scale):
 out=[]
 # Outer clothing hairs extend to the sharp tip; shorter inner core hairs
 # terminate above paper and contact progressively during compression.
 for ring,n,rfrac,L,gap in [(0,1,0.,4.0,1.5),(1,8,.30,4.4,1.1),(2,12,.55,4.8,.75),(3,18,.80,5.2,.35),(4,24,1.,5.6,0.)]:
  for j in range(n):
   a=2*math.pi*j/n+ring*.13;u=np.array([math.cos(a),math.sin(a)])
   anchor=u*rfrac*scale;free_tip=u*.035*rfrac*scale
   # Reference curvature is a smooth taper from anchor towards tip,
   # not a constant-width brush. Physical constants are relative.
   length=L*scale; stiffness=(5.6*scale/length)**3
   out.append(dict(ring=ring,anchor_xy=anchor.tolist(),free_tip_xy=free_tip.tolist(),free_length_px=length,tip_gap_px=gap*scale,k=stiffness,c=.14*math.sqrt(stiffness),radial=u.tolist()))
 return out

def contact_hairs(hairs,root,previous,compression,dt,scale):
 root=np.asarray(root,float);res=[]
 for h,q in zip(hairs,previous):
  e=max(0.,compression-h["tip_gap_px"]);radial=np.asarray(h["radial"])
  splay=min(1.35*scale,math.sqrt(max(0.,2*h["free_length_px"]*e))*.27)
  target=root+np.asarray(h["free_tip_xy"])+radial*splay
  q,N,regime=step(target,q,e,dt=dt,k=h["k"],c=h["c"],kn=.35,mus=.45,muk=.26)
  # A single hair contact disk is small; increased total coverage comes
  # from a larger contact count and radial spreading, not a hand-set drop.
  rad=(.13*scale+.15*math.sqrt(e*scale)) if N>0 else 0.
  res.append(dict(ring=h["ring"],tip_xy=q.tolist(),anchor_xy=(root+np.asarray(h["anchor_xy"])).tolist(),tip_height_px=max(0,h["tip_gap_px"]-compression),normal_load=N,regime=regime,contact_radius_px=rad,free_length_px=h["free_length_px"],bend_px=float(np.linalg.norm(target-q))))
 return res

def raster(shape,frame,origin):
 h,w=shape;yy,xx=np.mgrid[:h,:w];a=np.zeros(shape,bool)
 for z in frame["hairs"]:
  if z["normal_load"]<=0:continue
  x,y=np.asarray(z["tip_xy"])-origin;r=z["contact_radius_px"]
  a|=(xx-x)**2+(yy-y)**2<=r*r
 return a

def trajectory(points,scale,offset=.8):
 xy=np.array([z["position_px"]for z in points]);radii=np.array([z["footprint_radius_px"]for z in points]);d=np.array([1.,1.])/math.sqrt(2)
 out=[];start=xy[0]-offset*scale*d
 def emit(r,c,h,phase,v,obs=None,dt=None):
  r=np.asarray(r,float);dist=float(np.linalg.norm(r-out[-1]["root_px"])) if out else 0.
  dt=float(np.clip(dist/max(v,.01),.04,.6)) if dt is None else float(dt)
  out.append(dict(root_px=r.tolist(),compression_px=float(c),shaft_height_px=float(h),phase=phase,command_speed_px_per_t=float(v),dt=dt,observed_centerline_px=obs,shaft_axis=[0,0,1]))
 # Descend in z only at fixed XY (physically distinct from diagonal).
 for h in (1.2,.8,.4,.1):emit(start,0,h*scale,"vertical_descent",0,dt=.12)
 for c in (.04,.25,.6,1.):emit(start,c*scale,0,"initial_contact",0,dt=.13)
 for t in np.linspace(0,1,6)[1:]:emit(start+t*(xy[0]-start),(1.-.2*t)*scale,0,"diagonal_press",.8)
 emit(xy[0],.8*scale,0,"pull",.6,points[0]["position_px"])
 ds=np.linalg.norm(np.diff(xy,axis=0),axis=1);arc=np.r_[0,np.cumsum(ds)];last=-8
 for j in range(1,len(xy)):
  f=float(arc[j]/max(arc[-1],1e-6));v=.6+2.7*math.sin(math.pi*f)**.8
  comp=scale*np.clip(.8*radii[j]/max(scale,1e-6),.2,1.35)
  if 2<=j<len(xy)-2 and j-last>=5:
   a=xy[j]-xy[j-2];b=xy[j+2]-xy[j];n=np.linalg.norm(a)*np.linalg.norm(b);ang=math.degrees(math.acos(np.clip(a@b/max(n,1e-9),-1,1))) if n else 0
   if ang>=60:
    c=xy[j-1]
    emit(c,.55*scale,0,"corner_brake",.15,dt=.15)
    emit(c,.15*scale,0,"corner_light_lift",0,dt=.14)
    begin=c-.4*scale*d
    emit(begin,.04*scale,0,"corner_reposition",.4)
    for t in (.3,.65,1.):emit(begin+t*(xy[j]-begin),(.2+.7*t)*scale,0,"corner_diagonal_press",.6)
    last=j
  emit(xy[j],comp,0,"pull",v,points[j]["position_px"])
 # Endpoint width is an image-only cue, not observed stroke gesture.
 p=xy[-1];t=p-xy[max(0,len(xy)-3)];t=t/max(np.linalg.norm(t),1e-9)
 tapered=radii[-1]<.65*np.median(radii)
 if tapered:
  for a,c in [(0,.36),(.12,.16),(.24,0.)]:emit(p+t*a*scale,c*scale,0,"sweep_release",3.5)
 else:
  emit(p,.88*scale,0,"stop_brake",0,dt=.15)
  begin=p-.35*scale*d
  emit(begin,.25*scale,0,"end_reposition",.45)
  for a in (.4,1.):emit(begin+a*(p-begin),(.35+.23*a)*scale,0,"end_diagonal_press",.6)
  emit(p-t*.15*scale,.08*scale,0,"reverse_release",.4)
 for h in (.1,.45,.9):emit(out[-1]["root_px"],0,h*scale,"vertical_lift",0,dt=.12)
 return out

def simulate(points,shape,origin,offset=.8,speed_factor=1.):
 scale=max(.65,float(np.median([z["footprint_radius_px"]for z in points])));hairs=bundle(scale);path=trajectory(points,scale,offset)
 prev=np.array(path[0]["root_px"])+np.asarray([h["free_tip_xy"]for h in hairs])
 acc=np.zeros(shape,bool);frames=[];elapsed=0.
 for q in path:
  dt=q["dt"]/speed_factor;z=contact_hairs(hairs,q["root_px"],prev,q["compression_px"],dt,scale);prev=np.asarray([h["tip_xy"]for h in z]);elapsed+=dt
  q={**q,"dt":dt,"elapsed":elapsed,"hairs":z,"contact_count":sum(h["normal_load"]>0 for h in z),"total_normal_load":sum(h["normal_load"]for h in z),"measured_force":None,"measured_time":None,"simulated_speed":q["command_speed_px_per_t"]*speed_factor}
  acc|=raster(shape,q,origin);frames.append(q)
 return frames,acc,hairs

def review(c,speed_factor=1.):
 src=mask_read(c["source"]);origin=np.asarray(c["origin_px"]);old=next(m for m in c["models"]if m["model"]=="lag")
 total=np.zeros_like(src);strokes=[]
 for s in old["strokes"]:
  fs=[]
  for f in s.get("fragments",[]):
   pts=f.get("points",[])
   if not f.get("simulated")or not pts:continue
   # Fixed prior for diagonal entry on every stroke, no fitting to labels.
   frames,m,h=simulate(pts,src.shape,origin,speed_factor=speed_factor)
   total|=m;fs.append(dict(fragment_index=f["fragment_index"],hairs=h,frames=frames,prediction=pack(m),observed_points=[z["position_px"]for z in pts],gap_contact_unknown=True))
  strokes.append(dict(stroke_index=s["stroke_index"],fragments=fs))
 return dict(character=c["character"],origin_px=c["origin_px"],source=c["source"],strokes=strokes,predicted=pack(total),fit_metrics=metrics(src,total),legacy_metrics=old["fit_metrics"],model="tapered_63_bristle_kelvin_voigt_coulomb",speed_factor=speed_factor,observed_graph_modified=False,historical_motion_observed=False,units="image pixels and normalized simulation time/load, uncalibrated")
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument("contact_json",type=Path);p.add_argument("output_json",type=Path);p.add_argument("--speed-factor",type=float,default=1.);a=p.parse_args()
 r=json.loads(a.contact_json.read_text());q=review(r.get("contact",r),a.speed_factor);a.output_json.write_text(json.dumps(q,ensure_ascii=False));print(q["character"],q["fit_metrics"],q["legacy_metrics"])
if __name__=="__main__":main()
