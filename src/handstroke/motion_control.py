"""Explicit hybrid Z/normal-load controller for review playback.

No robot protocol or calibrated force/position. Geometry and phases remain
inferred from the frozen dictionary-matched path. No source graph is edited.
The reduced JP39 contact model is independent-hair, not converged JP40 rods.
"""
import argparse, json, math
from pathlib import Path
import numpy as np
from .force_hold_brush import hold_path,effective_gaps
from .brush_physics import step,mask_read,pack,metrics
from .bristle_bundle import bundle
from .entry_geometry import entry_geometry
from .laid_brush import coherent_curve
from .twisted_brush import rotate
from .directional_brush import coverage_hi

def normal_axis(mode,*,z=None,load=None,gaps,H0,stiffness=3.,z_bounds=None):
    if stiffness<=0 or not np.isfinite(stiffness):raise ValueError("invalid stiffness")
    if mode=="z" and z is not None and load is None:target=float(z)
    elif mode=="load" and load is not None and z is None and load>=0:target=float(load)
    else:raise ValueError("exactly one matching normal-axis command required")
    if not np.isfinite(target):raise ValueError("nonfinite target")
    lo,hi=z_bounds or (.2,H0+4)
    if not 0<=lo<hi:raise ValueError("invalid bounds")
    def force(z):return float(stiffness*np.maximum(0.,H0-z-np.asarray(gaps)).sum())
    if mode=="z":actual=float(np.clip(target,lo,hi));sat=actual!=target
    else:
        sat=target>force(lo)+1e-10 or target<force(hi)-1e-10
        if target>=force(lo):actual=lo
        elif target<=force(hi):actual=hi
        else:
            a,b=lo,hi
            for _ in range(48):
                mid=(a+b)/2
                if force(mid)>target:a=mid
                else:b=mid
            actual=(a+b)/2
    N=force(actual)
    return dict(mode=mode,z_command_px=z if mode=="z" else None,
                normal_load_command=load if mode=="load" else None,z_actual_px=actual,
                load_actual=N,load_residual=None if mode=="z" else N-target,
                z_residual=None if mode=="load" else actual-target,saturated=bool(sat),
                z_bounds_px=[lo,hi])
def controlled_hair_step(H,root,prior,compression,dt,scale,H0,yaw,normal_stiffness):
 root=np.asarray(root,float);R=rotate(yaw);gaps=effective_gaps(H,root,prior,yaw);height=max(.2*scale,H0-compression);out=[]
 for z,prev,g in zip(H,prior,gaps):
  anchor=root+R@np.asarray(z["anchor_xy"]);e=max(0.,compression-g);shear=.8*(R-np.eye(2))@(root-prev);target=root+R@np.asarray(z["free_tip_xy"])+shear
  tip,N,regime=step(target,prev,e,dt=dt,k=z["k"],c=z["c"],kn=normal_stiffness,mus=.45,muk=.26)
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

def frames_brush(src,points,origin,stiffness=3.,adjustments=None):
    geo=entry_geometry(src,points,origin);scale=geo["scale"];H=bundle(scale)
    Lmax=max(h["free_length_px"]for h in H);H0=math.sqrt(Lmax**2-scale**2)*.98
    P=hold_path(points,geo,H0,Lmax,True)
    prev=np.array(P[0]["root_px"])+np.asarray([h["free_tip_xy"]for h in H])
    pp=np.array([q["root_px"]for q in P if q["phase"]=="pull"])
    ds=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pp,axis=0),axis=1))] if len(pp) else np.array([0.])
    n=0;target=None;last_root=None
    if adjustments is not None and len(adjustments)!=len(P):raise ValueError("adjustment/frame mismatch")
    for index,q in enumerate(P):
        phase=q["phase"];dt=q["dt"];root=np.asarray(q["root_px"]);yaw=0.
        if phase=="pull":
            yaw=math.radians(8)*math.sin(math.pi*float(ds[n]/max(ds[-1],1e-9)));n+=1
        base_root=root.copy();base_yaw=yaw;load_factor=1.
        if adjustments is not None:
            a=adjustments[index]
            if a["phase"]!=phase:raise ValueError("adjustment phase mismatch")
            root=root+np.asarray(a["root_offset_px"],float);yaw+=float(a["yaw_offset_rad"]);load_factor=float(a["load_factor"])
            if phase!="pull" and (np.linalg.norm(root-base_root)>1e-9 or abs(yaw-base_yaw)>1e-9 or load_factor!=1.):raise ValueError("non-pull adjustment rejected")
            if last_root is not None:
                olddist=np.linalg.norm(base_root-np.asarray(P[index-1]["root_px"]))
                newdist=np.linalg.norm(root-last_root)
                dt*=max(1.,newdist/max(olddist,.25))
        last_root=root.copy()
        gaps=effective_gaps(H,root,prev,yaw)
        z_target=H0-q["compression_px"]+q["shaft_height_px"]
        # Hold the attained entry load; corner unloading and end phases
        # are position-controlled and never co-command load.
        use_hold=phase=="pull" and target is not None
        ctl=normal_axis("load" if use_hold else "z",z=None if use_hold else z_target,
            load=target*load_factor if use_hold else None,gaps=gaps,H0=H0,stiffness=stiffness,
            z_bounds=(.2*scale,H0+1.3*scale))
        comp=max(0.,H0-ctl["z_actual_px"]);air=max(0.,ctl["z_actual_px"]-H0)
        hairs=controlled_hair_step(H,root,prev,comp,dt,scale,H0,yaw,stiffness)
        for h,old in zip(hairs,prev):
            h["tip_xyz_px"]=[*h["tip_xy"],h["tip_height_px"]+air]
            h["slip_xy_px"]=(np.asarray(h["tip_xy"])-old).tolist()
            if air:
                h["curve_xyz"]=[[x,y,z+air]for x,y,z in h["curve_xyz"]]
        prev=np.asarray([h["tip_xy"]for h in hairs])
        if phase=="diagonal_compression":target=ctl["load_actual"]
        N=sum(h["normal_load"]for h in hairs)
        # Force prediction from same normal law as controller.
        if abs(N-ctl["load_actual"])>1e-7:raise RuntimeError("force mismatch")
        m=coverage_hi(src.shape,{"hairs":hairs},origin)
        ink=m.reshape(src.shape[0],6,src.shape[1],6).mean((1,3))>=.25
        yield dict(phase=phase,dt=dt,root_xyz_px=[*root.tolist(),ctl["z_actual_px"]],
          shaft_axis=[0,0,1],yaw_rad=yaw,normal_axis=ctl,hairs=hairs,
          contact_count=sum(h["normal_load"]>0 for h in hairs),paper_contact=N>0,
          observed_centerline_px=q.get("observed_centerline_px"),predicted_ink=pack(ink),
          ink_transfer_state="model_footprint_not_measured",entry_status=geo["status"],
          inter_hair_contact_mode="not_solved_reduced_model",length_exceed_count=sum(h["length_bound_exceeded"]for h in hairs),**({} if adjustments is None else dict(root_offset_px=(root-base_root).tolist(),yaw_offset_rad=yaw-base_yaw,held_load_factor=load_factor)))

def frames_pen(src,fragment,origin,stiffness=3.):
    xy=np.array([[p["x_px"],p["y_px"]]for p in fragment],float);width=np.array([max(.5,p["width_px"])for p in fragment])
    yy,xx=np.mgrid[:src.shape[0],:src.shape[1]];H0=1.
    def frame(p,phase,z,load,dt,radius):
        ctl=normal_axis("z" if load is None else "load",z=z,load=load,gaps=[0.],H0=H0,stiffness=stiffness,z_bounds=(0.,2.))
        contact=ctl["load_actual"]>1e-9;v=p-origin
        mask=((xx-v[0])**2+(yy-v[1])**2<=radius**2)&contact
        return dict(phase=phase,dt=dt,root_xyz_px=[*p.tolist(),ctl["z_actual_px"]],
           shaft_axis=[0,0,1],yaw_rad=0.,normal_axis=ctl,hairs=[],contact_count=int(contact),
           paper_contact=contact,observed_centerline_px=p.tolist() if phase=="pull"else None,
           predicted_ink=pack(mask),ink_transfer_state="model_footprint_not_measured",length_exceed_count=0,
           pen_tip_xyz_px=[*p.tolist(),max(0.,ctl["z_actual_px"]-H0)])
    yield frame(xy[0],"vertical_descent",2.,None,.15,0.)
    yield frame(xy[0],"vertical_descent",1.,None,.15,0.)
    for i,p in enumerate(xy):
        frac=i/max(1,len(xy)-1);speed=.6+2.7*math.sin(math.pi*frac)**.8
        dt=.1 if i==0 else float(np.clip(np.linalg.norm(p-xy[i-1])/speed,.04,.6))
        load=stiffness*float(np.clip(.5*width[i]/max(np.median(width),.5),.05,.8))
        yield frame(p,"pull",None,load,dt,width[i]/2)
    yield frame(xy[-1],"vertical_lift",1.,None,.15,0.)
    yield frame(xy[-1],"vertical_lift",2.,None,.15,0.)

def compile_control(data,tool="brush",stiffness=3.,adjustments=None):
    if tool not in ("pen","brush"):raise ValueError("explicit pen/brush mode required")
    r=data["reconstruction"];c=data["contact"]
    if r["character"]!=c["character"]:raise ValueError("mismatched class")
    src=mask_read(c["source"]);origin=np.asarray(c["origin_px"])
    lag={s["stroke_index"]:s for s in next((m for m in c["models"]if m["model"]=="lag"),{"strokes":[]})["strokes"]}
    if tool=="brush" and not lag:raise ValueError("brush requires matched lag contact review")
    frames=[];missing=[];acc=np.zeros_like(src);time=0.;last=None;vel=None
    def append(f,index,frag):
        nonlocal time,last,vel
        xyz=np.asarray(f["root_xyz_px"]);dt=f["dt"];time+=dt
        v=(xyz-last)/dt if last is not None else np.zeros(3)
        a=(v-vel)/dt if vel is not None else np.zeros(3)
        f.update(stroke_index=index,fragment_index=frag,time_sim=time,
          velocity_xyz_px_per_t=v.tolist(),acceleration_xyz_px_per_t2=a.tolist(),
          measured_xyz=None,measured_time=None,measured_force=None)
        last,vel=xyz,v;frames.append(f);acc[:]|=mask_read(f["predicted_ink"])
    for s in r["strokes"]:
        i=s["stroke_index"]
        lookup={f["fragment_index"]:f for f in lag.get(i,{}).get("fragments",[])}
        if not s["fragments"]:missing.append({"stroke_index":i,"fragment_index":None,"reason":"no_observed_route","source_points":0})
        for j,fragment in enumerate(s["fragments"]):
            q=lookup.get(j)
            if not fragment or (tool=="brush" and(not q or not q.get("simulated")or not q.get("points"))):
                missing.append({"stroke_index":i,"fragment_index":j,"reason":"motion_unresolved","source_points":len(fragment)});continue
            F=frames_brush(src,q["points"],origin,stiffness,None if adjustments is None else adjustments.get((i,j))) if tool=="brush" else frames_pen(src,fragment,origin,stiffness)
            first=True
            for f in F:
                if first and frames:
                    # Plan an explicit pen-up transfer for playback; never
                    # interpret an observed gap as historical lift or ink.
                    prev=frames[-1];z=max(prev["root_xyz_px"][2],f["root_xyz_px"][2]);p=np.asarray(f["root_xyz_px"])
                    for x in (prev["root_xyz_px"][:2],p[:2].tolist()):
                        append(dict(phase="air_transfer_review",dt=.2,root_xyz_px=[*x,z],
                           shaft_axis=[0,0,1],yaw_rad=0.,normal_axis=dict(mode="z",z_command_px=z,normal_load_command=None,z_actual_px=z,load_actual=0.,load_residual=None,z_residual=0.,saturated=False,z_bounds_px=None),
                           hairs=[],contact_count=0,paper_contact=False,observed_centerline_px=None,predicted_ink=pack(np.zeros_like(src)),ink_transfer_state="no_transfer",length_exceed_count=0),i,j)
                first=False;append(f,i,j)
    return dict(schema="handstroke.control.review.v1",tool=tool,character=r["character"],
      classification_confirmed=False,recognition_status="fixed_label_review_only",
      source=c["source"],origin_px=c["origin_px"],source_reconstruction=r,
      units={"xy_z":"image px","time":"uncalibrated simulation time","force":"relative proxy","yaw":"rad"},
      hardware_ready=False,historical_motion_observed=False,source_graph_modified=False,
      interhair_constraints="JP40/42 separate review; not recomputed in this reduced simulation",
      frames=frames,unresolved_fragments=missing,predicted=pack(acc),fit_metrics=metrics(src,acc),
      measured_calibration=None,gaps="unknown contact; safe virtual lifted transfer is not historical evidence")

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("input",type=Path);p.add_argument("output",type=Path)
    p.add_argument("--tool",choices=("brush","pen"),required=True);p.add_argument("--stiffness",type=float,default=3.)
    a=p.parse_args();q=compile_control(json.loads(a.input.read_text()),a.tool,a.stiffness)
    a.output.write_text(json.dumps(q,ensure_ascii=False,default=lambda a:a.item() if isinstance(a,np.generic) else str(a)))
    print(q["character"],q["tool"],len(q["frames"]),q["fit_metrics"],"unresolved",len(q["unresolved_fragments"]))
if __name__=="__main__":main()
