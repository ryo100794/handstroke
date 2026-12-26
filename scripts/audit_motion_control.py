"""Audit exported fixed-label trajectories, synthetic taper controls."""
import argparse,json
from pathlib import Path
from collections import Counter
import numpy as np
from handstroke.brush_physics import mask_read,pack
from handstroke.motion_control import frames_brush
def audit(q):
 f=q['frames'];t=[z['time_sim']for z in f];assert np.all(np.diff(t)>0)
 ix=[z['stroke_index']for z in f];assert ix==sorted(ix)
 for z in f:
  c=z['normal_axis'];assert (c['z_command_px'] is None)!=(c['normal_load_command'] is None)
  assert z['shaft_axis']==[0,0,1] and z['measured_force'] is None
  if not z['paper_contact']:assert not mask_read(z['predicted_ink']).any()
  assert z['paper_contact']==(c['load_actual']>0)
  assert all(all(np.isfinite(h['tip_xyz_px'])) for h in z['hairs'])
  assert np.isfinite(z['velocity_xyz_px_per_t']).all()
 return dict(character=q['character'],tool=q['tool'],frames=len(f),time_sim=t[-1],
    phase_counts=dict(Counter(z['phase']for z in f)),modes=dict(Counter(z['normal_axis']['mode']for z in f)),
    max_load_residual=max(abs(z['normal_axis']['load_residual']or 0)for z in f),saturated=sum(z['normal_axis']['saturated']for z in f),
    length_bound_exceedances=sum(z['length_exceed_count']for z in f),unresolved=len(q['unresolved_fragments']),fit=q['fit_metrics'])
def taper(path):
 # Synthetic centerline and decreasing radius, not a real pen/brush record.
 src=np.zeros((48,56),bool)
 yy,xx=np.mgrid[:48,:56]
 for p,r in path:src|=((xx-p[0])**2+(yy-p[1])**2<=r*r)
 q=[dict(position_px=p,footprint_radius_px=r)for p,r in path]
 z=list(frames_brush(src,q,np.zeros(2)))
 end=[f for f in z if f['phase']=='sweep_release']
 assert end and end[-1]['normal_axis']['load_actual']==0.
 assert all(f['normal_axis']['mode']=='z' for f in end)
 # release is a taper prior; not inferred actual gesture.
 return dict(phases=dict(Counter(f['phase']for f in z)),sweep_load=[f['normal_axis']['load_actual']for f in end],sweep_xy=[f['root_xyz_px'][:2]for f in end],last_paper_contact=end[-1]['paper_contact'])
def main():
 p=argparse.ArgumentParser();p.add_argument('directory',type=Path);a=p.parse_args();B=a.directory
 s={x.stem:audit(json.loads(x.read_text()))for x in B.glob('*-brush.json')};s.update({x.stem:audit(json.loads(x.read_text()))for x in B.glob('*-pen.json')})
 s['synthetic_taper']={'harai':taper([([10+i,10+i*.75],3.-2.5*i/15)for i in range(16)]),
   'hane':taper([([20,10+i],2.)for i in range(10)]+[([20+i,19-i],2.-1.6*i/7)for i in range(1,8)])}
 (B/'motion-audit.json').write_text(json.dumps(s,ensure_ascii=False,indent=2));print(json.dumps(s,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
