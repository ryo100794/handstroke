"""Render independently ordered-coordinate validation, truth used for display only."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from PIL import Image
import numpy as np
def plot(base,out):
 rows=json.load(open(base/'evidence/holdout-results.json'));selected=[]
 for r in rows:
  if r['source']=='tomoe' and r['recognition_correct']:
   for s in r['auto_strokes']:
    if s['status']=='preferred_review_candidate'and s['decision']and s['decision']['good']and not(s['base']and s['base']['good']):selected.append((r,s))
 if not selected:raise ValueError('no qualifying comparison')
 fig,ax=plt.subplots(len(selected),2,figsize=(10,3*len(selected)),squeeze=False);jp=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
 for i,(r,s)in enumerate(selected):
  z=json.load(open(base/'evidence'/f"{r['id']}-auto.json"))['strokes'][s['stroke']-1]
  m=np.asarray(Image.open(base/'sources'/f"{r['id']}.png").convert('L'));truth=np.array(json.load(open(base/'sources'/f"{r['id']}-truth.json"))[s['stroke']-1])
  for a,id,title in zip(ax[i],['existing',z['best_id']],['Existing route','Preferred review candidate']):
   c=next(q for q in z['candidates'] if q['id']==id);a.imshow(m,cmap='gray',vmin=0,vmax=255,alpha=.48)
   a.plot(truth[:,0],truth[:,1],ls='--',lw=2,color='#2776a8')
   for q in c['parts']:
    if not q:continue
    p=np.array(q);a.plot(p[:,0],p[:,1],lw=2,color='#b43532');a.scatter(*p[0],s=18,color='#31934e')
   a.set_xticks([]);a.set_yticks([])
   e=s['base']if id=='existing'else s['decision'];err='gap / no single route'if e is None else f"ordered error {e['forward']:.3f}"
   a.set_title(f"{r['truth']} {s['stroke']}  {title}\n{err}",fontproperties=jp,fontsize=12)
 fig.suptitle('Automatic recognized labels: independent coordinate-order comparison\nBlue dashed = independent reference only for scoring.\nRed = original-skeleton route; green = start.\nNo automatic adoption; selected improved cases shown, not an overall accuracy claim.',fontsize=12)
 fig.tight_layout(rect=[0,0,1,.94]);fig.savefig(out,dpi=145)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('output',type=Path);a=p.parse_args();plot(a.base,a.output)
