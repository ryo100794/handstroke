"""Render actual observed skeleton and transformed reference support for holdout outcomes."""
import json,argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from PIL import Image
from scipy import ndimage as ndi
from handstroke.vector_match import Index
from handstroke.stroke import InkIndex
from handstroke.alignment_rank import observed_skeleton,support,forward,CENTER,S
def run(base,cache):
 r=json.load(open(base/'evidence/holdout.json'));new=[q for q in r if q['learned_rank']==1 and q['old_rank']!=1];lost=[q for q in r if q['old_rank']==1 and q['learned_rank']!=1];examples=new[:4]+lost[:3];examples=examples or r[:4]
 I=Index.build(cache/'kanjivg.zip',cache/'vector_index.npz');ink=InkIndex(cache/'kanjivg.zip',I.chars,cache/'ink_index.npz');lookup=I.lookup;jp=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
 fig,ax=plt.subplots(len(examples),3,figsize=(10,len(examples)*3),squeeze=False)
 for i,z in enumerate(examples):
    n=int(z['id'].split('-')[1]);m=np.asarray(Image.open(base/'sources'/f'working-{n:02d}.png'))<128;q=observed_skeleton(m);P,dt=support(q)
    a=ax[i,0];a.imshow(~m,cmap='gray',vmin=0,vmax=1);a.axis('off');a.set_title(f"Actual ink {z['label']} ({z['group']})",fontproperties=jp,fontsize=11)
    candidates=json.load(open(base/'evidence'/f"{z['id']}-features.json"))['candidates']
    for j,c in enumerate([z['old_top'][0]['char']if z['old_top']else None,z['learned_top'][0]['char']if z['learned_top']else None],1):
      a=ax[i,j];a.axis('off')
      if c is None:continue
      row=next((q for q in candidates if q['char']==c),None)
      if row is None:continue
      ref=ink.masks[lookup[c],0];rp,_=support(ref);T=np.array(row['transform'])[None];p=forward(rp,T)[0]+CENTER
      # Distances used for visual support only; transformed skeleton is not a
      # replacement for source ink or a historical stroke trajectory.
      xy=np.rint(p).astype(int);mask=np.zeros_like(q);inside=(xy[:,0]>=0)&(xy[:,0]<S)&(xy[:,1]>=0)&(xy[:,1]<S);mask[xy[inside,1],xy[inside,0]]=True
      d=ndi.distance_transform_edt(~mask);rgb=np.ones((S,S,3));rgb[q]=[.55,.55,.55];rgb[q&(d>2)]=[.75,.22,.42];rgb[mask&(dt>2)]=[.92,.37,.13];rgb[mask&(dt<=2)]=[.12,.50,.67]
      a.imshow(rgb,interpolation='nearest');a.set_title(f"{'Legacy'if j==1 else 'Learned'} {c}\nmissing {row['warped_missing']:.2f} extra {row['warped_extra']:.2f}",fontproperties=jp,fontsize=11)
 fig.suptitle("Selected recovered held-out characters (no rank-one losses in this sample)\nGray observed skeleton; magenta unexplained source; orange missing expected support; blue reference near actual ink.\nTransformed references are recognition hypotheses only, not new strokes.",fontsize=12)
 fig.tight_layout(rect=[0,0,1,.90]);fig.savefig(base/'figures/holdout-alignment-examples.png',dpi=145)
 summary=json.load(open(base/'evidence/summary.json'))['holdout'];methods=['old_rank','relation_rank','relation_fusion','alignment_rank','alignment_fusion','learned_rank'];labels=['Legacy','Relation','Legacy/rel','Alignment','Legacy/align','Learned'];f,a=plt.subplots(figsize=(11,5));x=np.arange(len(methods))
 for i,k in enumerate(['top1','top5','top50']):a.bar(x+(i-1)*.24,[summary['rank'][m][k]for m in methods],.24,label=k)
 a.axhline(summary['n'],color='black',ls=':');a.set_xticks(x,labels);a.set_ylabel('held-out cells');a.set_title(f"Previously unseen 51 manuscript cells; candidate pool {summary['union_covered']}/{summary['n']}");a.legend();f.tight_layout();f.savefig(base/'figures/holdout-ranking-summary.png',dpi=145)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('cache',type=Path);a=p.parse_args();run(a.base,a.cache)
