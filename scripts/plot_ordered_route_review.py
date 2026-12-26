"""Overlay all retained candidates against the same original source and ordered guide."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from handstroke.brush_physics import mask_read
def plot(contact,review,stroke,out):
 src=mask_read(contact['source']);z=review['strokes'][stroke-1];ox,oy=contact['origin_px'];g=np.array(z['guide'])-[ox,oy];names=z['candidates'];n=len(names)
 fig,ax=plt.subplots(2,n,figsize=(3.5*n,7.5),squeeze=False);jp=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
 for i,c in enumerate(names):
    name='existing'if c['id']=='existing' else 'reverse diagnostic'if c['id']=='reverse_diagnostic' else f'forward candidate {i}'
    for a in ax[:,i]:
      a.imshow(~src,cmap='gray',vmin=0,vmax=1,alpha=.45,interpolation='nearest')
      a.plot(g[:,0],g[:,1],'--',lw=1.4,color='#287ab0',label='dictionary guide')
      for q in c['parts']:
       if len(q)==0:continue
       p=np.array(q)-[ox,oy];a.plot(p[:,0],p[:,1],color='#c6433c',lw=1.8);a.scatter(p[0,0],p[0,1],s=20,color='#28934d',zorder=4);a.scatter(p[-1,0],p[-1,1],s=20,color='#c6433c',zorder=4)
       if len(p)>3:a.annotate('',xy=p[min(4,len(p)-1)],xytext=p[0],arrowprops=dict(arrowstyle='->',color='#28934d',lw=2.))
      a.set_xticks([]);a.set_yticks([])
    ce=c.get('entry_evidence',{});ang=ce.get('observed_angle_deg');status=ce.get('status','not evaluated').replace('_',' ')
    ax[0,i].set_title(f"{name}\nscore={c['total']:.3f}")
    if c['parts'] and c['parts'][0]:
      p=np.array(c['parts'][0])-np.array([ox,oy]);cx,cy=p[0];ax[1,i].set_xlim(cx-9,cx+10);ax[1,i].set_ylim(cy+10,cy-9)
    ax[1,i].set_title(f"start: {status}\n"+(f"ink cue angle {ang:.1f}°"if ang is not None else "No supported horizontal cue"),fontsize=10)
 fig.suptitle(f"{review['character']} 第{stroke}画 — {z['status']}\nRed: candidate skeleton route; blue dashed: dictionary guide; green: proposed start and direction.\nSame observed source; no candidate is automatically used for brush motion.",fontproperties=jp,fontsize=15)
 fig.tight_layout(rect=[0,0,1,.90],h_pad=2.7);fig.savefig(out,dpi=145)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('review');p.add_argument('stroke',type=int);p.add_argument('output');a=p.parse_args();d=json.load(open(a.source));plot(d.get('contact',d),json.load(open(a.review)),a.stroke,a.output)
