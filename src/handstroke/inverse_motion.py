"""Review-only local inverse brush control, using frozen source and ordered guide."""
import argparse,json,math
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.ndimage import gaussian_filter1d,distance_transform_edt
from scipy.spatial import cKDTree
from .brush_physics import mask_read
from .brush_fit import ordered_contact_review
from .motion_control import compile_control

def phase_analysis(q):
 src=mask_read(q['source']);pred=mask_read(q['predicted']);o=np.asarray(q['origin_px']);pts=[];tags=[]
 for s in q['source_reconstruction']['strokes']:
  for f in s['fragments']:
   a=np.array([[z['x_px'],z['y_px']]for z in f],float)
   if not len(a):continue
   arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(a,axis=0),axis=1))];frac=arc/max(float(arc[-1]),1e-9)
   labels=np.array(['middle']*len(a),object);labels[frac<=.12]='entry';labels[frac>=.88]='end';last=-8
   for j in range(2,len(a)-2):
    v=a[j]-a[j-2];w=a[j+2]-a[j];n=np.linalg.norm(v)*np.linalg.norm(w)
    if n>0 and j-last>=5 and np.dot(v,w)/n<=.5:
     labels[max(0,j-2):min(len(a),j+3)]='corner';last=j
   pts.extend(a);tags.extend([(int(s['stroke_index']),str(x))for x in labels])
 for p in q['source_reconstruction']['unassigned_paths']:
  for z in p['points']:pts.append([z['x_px'],z['y_px']]);tags.append((0,'unassigned'))
 cat=['entry','middle','corner','end','unassigned','ambiguous'];mask=np.full(src.shape,-1,np.int16)
 y,x=np.nonzero(src);xy=np.c_[x,y]+o
 if pts:
  tree=cKDTree(np.array(pts));D,I=tree.query(xy,k=1)
  for n,(d,i)in enumerate(zip(D,I)):
   tied={tags[j]for j in tree.query_ball_point(xy[n],d+1e-8)}
   phase={a[1]for a in tied};stroke={a[0]for a in tied}
   z=next(iter(phase))if len(phase)==1 and len(stroke)==1 else'ambiguous';mask[y[n],x[n]]=cat.index(z)
 else:mask[src]=4
 coverage={k:dict(source=int((mask==i).sum()),covered=int(((mask==i)&pred).sum()),missing=int(((mask==i)&~pred).sum()))for i,k in enumerate(cat)}
 E=pred&~src;parts={k:np.zeros_like(src)for k in ('entry','middle','corner','end')}
 for f in q['frames']:
  p=f['phase'];kind='entry'if p in ('touch_pinned','diagonal_compression','vertical_descent','transition_to_guide') else'middle'if p=='pull' else'corner'if p.startswith('corner_')else'end'if p in ('stop_brake','end_reposition','end_diagonal_press','reverse_release','sweep_release','vertical_lift')else None
  if kind:parts[kind]|=mask_read(f['predicted_ink'])
 K=np.stack(list(parts.values())).sum(0);excess={k:int((E&m&(K==1)).sum())for k,m in parts.items()}
 excess.update(multiple=int((E&(K>1)).sum()),unattributed=int((E&(K==0)).sum()))
 assert sum(x['missing']for x in coverage.values())==int((src&~pred).sum())
 assert sum(excess.values())==int(E.sum())
 return dict(source_partition=coverage,excess_by_simulated_phase=excess,partition_is_geometric_not_historical=True)

def smooth_pull(frames,values,sigma=2.):
 v=np.asarray(values,float).copy();n=len(v);i=0
 while i<n:
  if frames[i]['phase']!='pull':v[i]=0.;i+=1;continue
  j=i
  while j<n and frames[j]['phase']=='pull':j+=1
  if j-i>1:
   v[i:j]=gaussian_filter1d(v[i:j],sigma,axis=0,mode='nearest')
   f=np.minimum(1.,np.minimum(np.arange(j-i),np.arange(j-i)[::-1])/3.)
   v[i:j]*=f.reshape((-1,)+(1,)*(v.ndim-1))
  else:v[i:j]=0.
  i=j
 return v

def make_adjustments(q,mode='tracking'):
 if mode not in ('tracking','tracking_twist','tracking_load'):raise ValueError('invalid mode')
 src=mask_read(q['source']);o=np.asarray(q['origin_px']);edt=distance_transform_edt(src);groups=defaultdict(list)
 for f in q['frames']:
  if f['phase']!='air_transfer_review':groups[(f['stroke_index'],f['fragment_index'])].append(f)
 out={}
 for key,F in groups.items():
  v=[];tw=[];loads=[]
  for f in F:
   p=f.get('observed_centerline_px');m=mask_read(f['predicted_ink'])
   if p is None or f['phase']!='pull' or not m.any():
    v.append([0.,0.]);tw.append(0.);loads.append(0.);continue
   p=np.asarray(p,float);px=np.rint(p-o).astype(int)
   if not(0<=px[0]<src.shape[1]and 0<=px[1]<src.shape[0]):
    v.append([0.,0.]);tw.append(0.);loads.append(0.);continue
   r=max(.65,edt[px[1],px[0]]);y,x=np.nonzero(m);cloud=np.c_[x,y]+o
   e=p-np.median(cloud,axis=0);e=.7*e*min(1.,.65*r/max(np.linalg.norm(e),1e-9))
   t=np.asarray(f['velocity_xyz_px_per_t'][:2]);t=t/max(np.linalg.norm(t),1e-9);n=np.array([-t[1],t[0]])
   v.append(e.tolist());tw.append(float(np.clip(e@n/max(r,1e-9),-.6,.6))*math.radians(5) if mode=='tracking_twist' else 0.)
   width=np.ptp(cloud@n) if np.linalg.norm(n)>0 else 0.
   loads.append(float(np.clip((2*r-width)/max(2*r,1.),-.15,.15)) if abs(t[0])<.8 and mode=='tracking_load' else 0.)
  v=smooth_pull(F,v);tw=smooth_pull(F,tw);loads=smooth_pull(F,loads)
  for i,f in enumerate(F):
   t=np.asarray(f['velocity_xyz_px_per_t'][:2]);t=t/max(np.linalg.norm(t),1e-9)
   if abs(t[0])>=.8:loads[i]=0.
  out[key]=[dict(phase=f['phase'],root_offset_px=v[i].tolist(),yaw_offset_rad=float(tw[i]),load_factor=1.+float(loads[i]))for i,f in enumerate(F)]
 return out

def compare(baseline,archive,mode):
 if baseline['tool']!='brush':raise ValueError('brush only')
 r=baseline['source_reconstruction'];src=mask_read(baseline['source']);o=baseline['origin_px']
 c=ordered_contact_review(src,r,origin=o,mode='brush',dictionary_archive=archive)
 q=compile_control(dict(reconstruction=r,contact=c),'brush',3.,make_adjustments(baseline,mode))
 q.update(source_input=baseline['source_input'],recognition=baseline['recognition'],recognition_status=baseline['recognition_status'],review_mode=mode,phase_analysis=phase_analysis(q))
 assert [(z['stroke_index'],z['fragment_index'],z['phase'],z.get('observed_centerline_px'))for z in q['frames']]==[(z['stroke_index'],z['fragment_index'],z['phase'],z.get('observed_centerline_px'))for z in baseline['frames']]
 return q

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('baseline',type=Path);p.add_argument('output',type=Path);p.add_argument('--archive',type=Path);p.add_argument('--mode',choices=('baseline','tracking','tracking_twist','tracking_load'),required=True);a=p.parse_args()
 b=json.loads(a.baseline.read_text());q=phase_analysis(b) if a.mode=='baseline' else compare(b,a.archive,a.mode)
 a.output.write_text(json.dumps(q,ensure_ascii=False,default=lambda z:z.item()if isinstance(z,np.generic)else str(z)));print(a.mode,q.get('fit_metrics',q))
if __name__=='__main__':main()
