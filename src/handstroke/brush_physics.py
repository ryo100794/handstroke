"""Reduced-order vertical brush model with elastic bending and dry friction.

All lengths are image pixels, time/load are normalized simulation units.
Physical values are not measured. A Kelvin-Voigt contact point follows a
vertical shaft; normal compression k_n*z supplies Coulomb friction.
"""
import math,base64
import numpy as np
from scipy import ndimage as ndi

def mask_read(e):
 h,w=e["mask_shape_px"];return np.unpackbits(np.frombuffer(base64.b64decode(e["mask_packbits_base64"]),np.uint8))[:h*w].reshape(h,w).astype(bool)

def step(root,tip,compression,dt=.08,k=1.,c=.16,kn=1.,mus=.45,muk=.28):
 r=np.asarray(root,float);q=np.asarray(tip,float);N=kn*max(0.,compression)
 if N<=0:
  # Unloaded Kelvin-Voigt recovery (implicit Euler), no paint.
  return (q+(dt*k/c)*r)/(1+dt*k/c),N,"air"
 v=r-q;d=float(np.linalg.norm(v))
 if k*d<=mus*N:return q.copy(),N,"stick"
 # Implicit overdamped slip, (k r - k q_new) - c*(q_new-q)/dt
 # balances dynamic friction opposite to slip. Radial problem.
 ds=max(0.,(k*d-muk*N)/(k+c/dt))
 return q+ds*v/max(d,1e-12),N,"slip"

def stamp(shape,frame,origin):
 h,w=shape;out=np.zeros(shape,bool)
 if frame["normal_load"]<=0:return out
 q=np.array(frame["tip_px"])-origin;r=np.array(frame["root_px"])-origin;rad=frame["radius_px"]
 # Effective compressed footprint: circular bristle bundle broadened
 # by compression, swept fraction of the elastic bend from q to r.
 yy,xx=np.mgrid[:h,:w];p=np.stack([xx,yy],-1);v=(r-q)*.45
 u=np.clip(np.sum((p-q)*v,axis=-1)/max(float(v@v),1e-12),0,1)
 d=p-(q+u[...,None]*v)
 return np.sum(d*d,axis=-1)<=rad**2

def metrics(a,b):
 n=int((a&b).sum());return dict(iou=n/max(1,int((a|b).sum())),overlap=n,missing=int((a&~b).sum()),excess=int((b&~a).sum()),source_pixels=int(a.sum()),predicted_pixels=int(b.sum()))

def pack(a):
 return dict(mask_shape_px=list(a.shape),mask_packbits_base64=base64.b64encode(np.packbits(a).tobytes()).decode())

def commands(points,entry,corner=True):
 p=np.asarray([z["position_px"]for z in points],float)
 if not len(p):return []
 radii=np.array([max(.65,z["footprint_radius_px"])for z in points]);r0=float(np.median(radii));scale=max(.65,r0)
 # A radius inferred in the existing model is a target, not a force sensor.
 # Keep axis exactly vertical. Precontact XY fixed, then move diagonally.
 diag=np.array([1,1])/math.sqrt(2)
 start=p[0]-entry*scale*diag;out=[]
 def add(x,z,phase,observed=None):out.append((np.asarray(x,float),float(z),phase,observed))
 for z in (0,0,0):add(start,z,"vertical_descent")
 for a in (.05,.5,1.):add(start,a*scale,"initial_compression")
 for t in np.linspace(0,1,5)[1:]:add(start+t*(p[0]-start),scale,"diagonal_press")
 add(p[0],.70*radii[0],"pull",points[0]["position_px"])
 last_corner=-4
 for j in range(1,len(p)):
  if corner and 2<=j<len(p)-2 and j-last_corner>=4:
   a=p[j]-p[j-2];b=p[j+2]-p[j];norm=np.linalg.norm(a)*np.linalg.norm(b)
   angle=math.degrees(math.acos(float(np.clip(a@b/max(norm,1e-9),-1,1)))) if norm>0 else 0
   if angle>=60:
    c=p[j-1];lift=c-.35*scale*diag
    for t in (.4,.1):add(c,t*scale,"corner_light_lift")
    add(lift,.04*scale,"corner_reposition")
    for t in (.3,.7,1.):add(lift+t*(p[j]-lift),(.16+.68*t)*scale,"corner_diagonal_press")
    last_corner=j
  add(p[j],.70*radii[j],"pull",points[j]["position_px"])
 # Stop: modest re-compression, then unload vertically fixed XY.
 add(p[-1],.82*radii[-1],"end_press")
 for t in (.50,.18,0.,0.):add(p[-1],t*radii[-1],"vertical_lift")
 return out

def simulate(points,source,origin,entry=.45,corner=True,radius_mode="legacy"):
 C=commands(points,entry,corner);p=np.zeros_like(source,bool);frames=[]
 if not C:return frames,p
 tip=C[0][0].copy();h=1.5;scale=float(np.median([z["footprint_radius_px"]for z in points]))
 for i,(r,z,phase,observed)in enumerate(C):
  tip,N,regime=step(r,tip,z)
  # Effective radial bundle expansion under compression; scale selected from
  # the observed width proxy. It is not fitted material stiffness.
  rad=max(.1,scale*.70*math.sqrt(1+z/max(h,.5*scale))) if N>0 else 0.
  if radius_mode=="compression":rad=scale*(.12+.88*math.sqrt(z/max(.7*scale,1e-6))) if N>0 else 0.
  z_height=([1.,.66,.33][i]*scale if phase=="vertical_descent" else (0. if N>0 else .5*scale))
  f=dict(step=i,shaft_height_above_contact_px=z_height,root_px=r.tolist(),tip_px=tip.tolist(),compression=z,normal_load=N,radius_px=rad,regime=regime,phase=phase,observed_centerline_px=observed,shaft_axis=[0,0,1],shaft_tilt_rad=0.,measured_force=None,measured_time=None,kinetic_friction=.28,static_friction=.45,elastic_bend_px=float(np.linalg.norm(r-tip)),ink_contact=N>0)
  p|=stamp(source.shape,f,origin);frames.append(f)
 return frames,p

def review(c,radius_mode="legacy"):
 source=mask_read(c["source"]);origin=np.asarray(c["origin_px"]);old=next(m for m in c["models"]if m["model"]=="lag")
 total=np.zeros_like(source);strokes=[]
 for s in old["strokes"]:
  forms=[]
  for f in s.get("fragments",[]):
   pts=f.get("points",[])
   if not f.get("simulated")or not pts:continue
   # Local footprint fit at the start: compare zero/diagonal amplitudes,
   # independent of identity. Preserve source pixels and canonical route.
   start=np.asarray(pts[0]["position_px"])-origin
   yy,xx=np.mgrid[:source.shape[0],:source.shape[1]]
   rr=max(3.,3*float(pts[0]["footprint_radius_px"]))
   local=(xx-start[0])**2+(yy-start[1])**2<=rr**2
   trials=[]
   for a in (0.,.45,.8):
    frames,m=simulate(pts,source,origin,a,radius_mode=radius_mode)
    trials.append((metrics(source&local,m&local)["iou"],a,frames,m))
   score,a,frames,m=max(trials,key=lambda x:(x[0],-x[1]))
   total|=m
   ddx=xx-start[0];ddy=yy-start[1];rad0=max(1.,float(pts[0]["footprint_radius_px"]));
   nw=local&(ddx<-.25*rad0)&(ddy<-.25*rad0)&(np.abs(ddx-ddy)<=rad0);
   se=local&(ddx>.25*rad0)&(ddy>.25*rad0)&(np.abs(ddx-ddy)<=rad0);
   protrusion=dict(northwest_observed_pixels=int((nw&source).sum()),southeast_observed_pixels=int((se&source).sum()),northwest_region_pixels=int(nw.sum()),southeast_region_pixels=int(se.sum()),definition="Observed local diagonal support only; not proof of actual entry motion.")
   forms.append(dict(fragment_index=f["fragment_index"],entry_offset_r=a,local_iou=score,entry_diagonal_support=protrusion,trials=[dict(entry_r=x[1],local_iou=x[0])for x in trials],frames=frames,prediction=pack(m),guide_points=[z["position_px"]for z in pts],gap_contact_unknown=True))
  strokes.append(dict(stroke_index=s["stroke_index"],fragments=forms))
 return dict(character=c["character"],origin_px=c["origin_px"],source=c["source"],strokes=strokes,model="vertical_kelvin_voigt_coulomb",radius_mode=radius_mode,parameters=dict(k=1.,c=.16,kn=1.,mus=.45,muk=.28,dt=.08,units="normalized/load and image pixels; uncalibrated"),predicted=pack(total),fit_metrics=metrics(source,total),legacy_metrics=old["fit_metrics"],observed_graph_modified=False,historical_motion_observed=False)

def main():
 import argparse,json
 from pathlib import Path
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("contact_json",type=Path);p.add_argument("output_json",type=Path)
 p.add_argument("--glyph-index",type=int,default=0)
 p.add_argument("--radius-mode",choices=["legacy","compression"],default="compression")
 a=p.parse_args();r=json.loads(a.contact_json.read_text())
 if "glyphs"in r:r=r["glyphs"][a.glyph_index]["contact_review"]
 else:r=r.get("contact",r.get("contact_review",r))
 a.output_json.write_text(json.dumps(review(r,a.radius_mode),ensure_ascii=False,indent=2))
if __name__=="__main__":main()
