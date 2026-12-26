"""Frozen real-stroke review: geometry-derived source ownership, not true per-stroke ink labels."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt
from handstroke.brush_physics import mask_read
from handstroke.discrete_hairs import deposit,capsule_contacts
from audit_packed_rods import audit

def guide_dist(src,origin,points):
    p=np.asarray(points,float)-origin
    mask=np.zeros_like(src)
    for a,b in zip(p,p[1:]):
        n=max(2,int(np.ceil(np.linalg.norm(b-a)*4)))
        q=np.rint(np.linspace(a,b,n)).astype(int)
        valid=(q[:,0]>=0)&(q[:,0]<src.shape[1])&(q[:,1]>=0)&(q[:,1]<src.shape[0])
        mask[q[valid,1],q[valid,0]]=True
    if len(p)==1:
        x,y=np.rint(p[0]).astype(int)
        if 0<=x<src.shape[1] and 0<=y<src.shape[0]:mask[y,x]=True
    return distance_transform_edt(~mask) if mask.any() else np.full(src.shape,np.inf)

def candidate_ownership(contact,stroke):
    src=mask_read(contact['source']);origin=np.array(contact['origin_px']);m=next(x for x in contact['models']if x['model']=='lag')
    dist=[];labels=[]
    for s in m['strokes']:
        ds=[]
        for f in s['fragments']:
            p=[x['position_px'] for x in f.get('points',[]) if 'position_px'in x]
            if p:ds.append(guide_dist(src,origin,p))
        if ds:dist.append(np.minimum.reduce(ds));labels.append(s['stroke_index'])
    rank=np.argsort(dist,axis=0);D=np.take_along_axis(np.array(dist),rank,axis=0);lab=np.array(labels)[rank[0]]
    uncertain=src&((D[1]-D[0])<.75) if len(dist)>1 else np.zeros_like(src)
    own=src&~uncertain&(lab==stroke);other=src&~uncertain&(lab!=stroke)
    assert np.array_equal(own|other|uncertain,src)
    return own,other,uncertain

def compare_mask(pred,own,other,uncertain,roi=None):
    if roi is None:roi=np.ones_like(own)
    p=pred&roi;o=own&roi;u=uncertain&roi;t=other&roi
    return dict(candidate_source_pixels=int(o.sum()),predicted_pixels=int(p.sum()),candidate_overlap=int((p&o).sum()),other_candidate_overlap=int((p&t).sum()),ambiguous_overlap=int((p&u).sum()),outside_source=int((p&~(o|u|t)).sum()),candidate_recall=float((p&o).sum()/max(1,o.sum())),candidate_iou=float((p&o).sum()/max(1,(o|p).sum())))
def relative_tip(P,B,yaw):
    # Relative variation after removing rigid translation & yaw.
    def center(x,a):
        x=x[:,-1,:2]-x[:,-1,:2].mean(0)
        R=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
        return x@R.T
    return float(np.sqrt(np.mean(np.sum((center(P,yaw[0])-center(B,yaw[1]))**2,axis=1))))
def row(case,base):
    fixed=json.load(open(base/'replay-input'/f"{case['source']}.json"))['contact']
    prior=json.load(open(base/'evidence'/f"{case['id']}-prior.json"))
    run=json.load(open(base/'evidence'/f"{case['id']}-packed.json"))
    a=audit(run);(base/'evidence'/f"{case['id']}-audit.json").write_text(json.dumps(a,indent=2))
    f=run['frames'];frag=prior['strokes'][0]['fragments'][0];pts=np.array(frag['observed_points']);ar=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1))];prefix=pts[ar<=max(ar[-1]*.2,1.)]
    source=mask_read(run['source']);origin=np.array(run['origin_px']);own,other,uncertain=candidate_ownership(fixed,case['stroke'])
    roi=guide_dist(source,origin,prefix)<=2.5*frag['entry_geometry']['scale']
    p=mask_read(run['predicted']);q=mask_read(prior['predicted'])
    # Per-frame geometry / residue from actual independent hairs.
    pull=[z for z in f if z['phase']=='pull'];R=[]
    for i,z in enumerate(f):
        P=np.array(z['positions']);B=P if not i else np.array(f[i-1]['positions'])
        prev=z['shaft_yaw_rad'] if not i else f[i-1]['shaft_yaw_rad']
        rel=relative_tip(P,B,[z['shaft_yaw_rad'],prev])
        U=np.diff(P,axis=1);U=U/np.maximum(np.linalg.norm(U,axis=2,keepdims=True),1e-10)
        angle=np.rad2deg(np.arccos(np.clip((U[:,1:]*U[:,:-1]).sum(2),-1,1)))
        R.append(dict(phase=z['phase'],tip_shape_delta_px=rel,median_joint_bend_deg=float(np.median(angle)),max_joint_bend_deg=float(angle.max()),contact_nodes=int((P[:,:,2]<=run['radius_px']*1.4).sum())))
    err=[abs(z['force_error'])/z['target_reaction_proxy'] for z in pull if z['target_reaction_proxy'] and z['force_error']is not None]
    corner_review=[]
    for i,z in enumerate(f):
        if not z['phase'].startswith('corner'):continue
        rr=R[i]
        corner_review.append(dict(frame=i,phase=z['phase'],reaction=z['normal_reaction_proxy'],target=z['target_reaction_proxy'],root_height=z['root_height'],tip_shape_delta_px=rr['tip_shape_delta_px'],contact_nodes=rr['contact_nodes'],max_capsule_penetration=z['max_capsule_penetration']))
    out=dict(id=case['id'],stroke=case['stroke'],entry_geometry=frag['entry_geometry']['status'],points=len(pts),frames=len(f),pull_frames=len(pull),corner_phase_counts={k:sum(z['phase']==k for z in f) for k in sorted({z['phase'] for z in f if z['phase'].startswith('corner')})},initial_min_distance=a['initial_min_distance'],diameter=a['diameter'],initial_pair_count=a['initial_pair_count'],initial_violations=a['initial_violations'],max_pen=max(z['max_capsule_penetration']for z in f),max_length=max(z['max_segment_relative_error']for z in f),exact_max_pen=max(z['max_penetration']for z in a['frames']),exact_max_plane=max(z['plane_violation']for z in a['frames']),exact_max_length=max(z['max_length_relative_error']for z in a['frames']),pull_mean_relative_reaction_error=float(np.mean(err))if err else None,pull_within10=sum(e<=.1 for e in err),pull_zero=sum(z['normal_reaction_proxy']==0 for z in pull),pull_tip_shape_delta_mean=float(np.mean([r['tip_shape_delta_px']for r in R if r['phase']=='pull'])),median_joint_bend_pull=float(np.median([r['median_joint_bend_deg']for r in R if r['phase']=='pull'])),prior_local=compare_mask(q,own,other,uncertain,roi),packed_local=compare_mask(p,own,other,uncertain,roi),prior_total=compare_mask(q,own,other,uncertain),packed_total=compare_mask(p,own,other,uncertain),seconds=run['seconds'],corner_review=corner_review,motion=R)
    # RGB separate modeled ink from observed geometry and other/ambiguous ink.
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);a=p.parse_args();base=a.directory;cases=json.load(open(base/'evidence/frozen-cases.json'))['selection'];rows=[row(c,base)for c in cases];(base/'evidence/benchmark.json').write_text(json.dumps(rows,indent=2))
    for r in rows:print({k:v for k,v in r.items() if k!='motion'})
