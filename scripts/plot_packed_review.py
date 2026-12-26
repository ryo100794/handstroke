"""Render geometry and convergence directly from simulated JSON; no invented trajectories."""
import json,argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from handstroke.brush_physics import mask_read

def run(paths,out):
 ds=[json.load(open(p)) for p in paths]
 names=['JP40 previous','Free rods','Packed individual prior'][:len(ds)]
 colors=['#b34d45','#3473aa','#32945b']
 fig,ax=plt.subplots(3,3,figsize=(14,11))
 for a,d,n in zip(ax[0],ds,names):
  p=np.array(d['frames'][16]['positions']);r=np.array(d['frames'][16]['root_px'])
  for h,ring in zip(p,d['rings']):
   a.plot(h[:,0]-r[0],h[:,2],lw=.6,alpha=.7,color=plt.cm.viridis(ring/4))
  a.axhline(0,color='black',lw=1);a.set_aspect('equal');a.set_title(n+' | final compression');a.set_xlabel('horizontal offset (px)');a.set_ylabel('height (px)')
 for d,n,c in zip(ds,names,colors):
  f=d['frames'];t=np.arange(len(f))
  ax[1,0].semilogy(t,np.maximum(1e-8,[z['max_capsule_penetration']for z in f]),label=n,color=c)
  ax[1,1].semilogy(t,np.maximum(1e-8,[z['max_segment_relative_error']*100 for z in f]),label=n,color=c)
  rat=[z['normal_reaction_proxy']/z['target_reaction_proxy'] if z['phase']=='pull' and z['target_reaction_proxy'] else np.nan for z in f]
  ax[1,2].plot(t,rat,label=n,color=c)
 for a,title in zip(ax[1],['Max capsule penetration (px)','Max length error (%)','Pull reaction / compression target']):
  a.set_title(title);a.set_xlabel('frame');a.grid(alpha=.24);a.legend(fontsize=8)
 ax[1,2].axhline(1,color='black',ls='--',lw=.9)
 for a,d,n in zip(ax[2],ds,names):
  src=mask_read(d['source']);pred=mask_read(d['predicted']);rgb=np.ones((*src.shape,3));rgb[src]=[.72,.72,.72];rgb[pred&~src]=[.9,.35,.18];rgb[pred&src]=[.1,.42,.68];a.imshow(rgb,interpolation='nearest');a.set_title(n+' | predicted ink');a.axis('off')
 fig.suptitle('Individual bristle constraints: finite diameter, no path correction. Gray observed; blue overlap; orange excess.\nModel only: normalized reaction is not physical force; some candidates lose paper contact.',fontsize=15)
 fig.tight_layout(rect=[0,0,1,.94]);fig.savefig(out,dpi=130)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('old');p.add_argument('free');p.add_argument('guide');p.add_argument('out');a=p.parse_args();run([a.old,a.free,a.guide],a.out)
