"""Compare the same observed source and independent stroke predictions without ground-truth ownership claims."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np
from benchmark_packed_strokes import candidate_ownership
from handstroke.brush_physics import mask_read
def render(base,out):
 c=json.load(open(base/'evidence/frozen-cases.json'))['selection'];rows=json.load(open(base/'evidence/benchmark.json'))
 f,axes=plt.subplots(len(c),4,figsize=(15,13))
 jp=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
 for j,(d,r) in enumerate(zip(c,rows)):
    fixed=json.load(open(base/'replay-input'/f"{d['source']}.json"))['contact'];prior=json.load(open(base/'evidence'/f"{d['id']}-prior.json"));run=json.load(open(base/'evidence'/f"{d['id']}-packed.json"))
    src=mask_read(run['source']);own,other,u=candidate_ownership(fixed,d['stroke']);prev=mask_read(prior['predicted']);pred=mask_read(run['predicted'])
    mask=own|u|prev|pred;y,x=np.where(mask);box=(max(0,x.min()-3),min(src.shape[1],x.max()+4),max(0,y.min()-3),min(src.shape[0],y.max()+4))
    def rgb(p=None):
      a=np.full((*src.shape,3),.98)
      a[src]=[.72,.72,.72]
      if p is None:a[own]=[.2,.6,.6];a[u]=[.9,.78,.4]
      else:
        a[p&own]=[.12,.39,.68];a[p&other]=[.65,.21,.68];a[p&u]=[.94,.73,.26];a[p&~src]=[.9,.32,.13]
      return a[box[2]:box[3],box[0]:box[1]]
    for a,p,title in zip(axes[j,:3],[None,prev,pred],['Source candidate + uncertainty','Earlier individual curve prior','Packed solver prediction']):
      a.imshow(rgb(p),interpolation='nearest');a.axis('off');a.set_title(title,fontsize=10)
    axes[j,0].text(-.08,.5,f"{prior['character']} {d['stroke']}",transform=axes[j,0].transAxes,fontproperties=jp,fontsize=15,ha='right',va='center')
    axes[j,1].set_xlabel('IoU %.3f'%r['prior_total']['candidate_iou'])
    axes[j,2].set_xlabel('IoU %.3f'%r['packed_total']['candidate_iou'])
    axes[j,2].set_title('Packed IoU %.3f (prior %.3f)'%(r['packed_total']['candidate_iou'],r['prior_total']['candidate_iou']),fontsize=10)
    frames=run['frames'];t=np.array([z['elapsed']for z in frames]);target=np.array([z['target_reaction_proxy']or np.nan for z in frames]);load=np.array([z['normal_reaction_proxy'] for z in frames]);rat=load/target
    a=axes[j,3];a.plot(t,rat,color='#346fa0',lw=1.3);a.axhline(1,color='black',ls='--',lw=.7)
    for i,z in enumerate(frames):
      if z['phase'].startswith('corner'):a.axvspan(t[max(0,i-1)],t[i],color='#ffcc66',alpha=.38)
    a.set_ylim(0,max(1.5,min(5,np.nanmax(rat)*1.05)));a.set_xlabel('model elapsed t')
    a.set_title('Pull error %.1f%%; zero %d/%d'%(100*(r['pull_mean_relative_reaction_error']or 0),r['pull_zero'],r['pull_frames']),fontsize=10);a.grid(alpha=.2)
    if 'ambiguous' in r['entry_geometry']:a.text(.03,.9,'Ambiguous entry',transform=a.transAxes,fontsize=9,color='#a83322')
 f.suptitle('Fixed-settings multi-stroke review (two glyphs, four strokes)\nTeal: nearest-guide candidate ink; gray: other source; yellow: uncertain; blue: overlap; purple: other stroke candidate; orange: excess.\nYellow time bands: corner actions. Reaction is a normalized model proxy, not force measured on paper.',fontsize=13)
 f.tight_layout(rect=[.02,0,1,.93]);f.savefig(out,dpi=135)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('output',type=Path);a=p.parse_args();render(a.base,a.output)
