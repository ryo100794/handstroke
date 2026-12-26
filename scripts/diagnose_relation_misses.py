"""Truth is used only to locate the reference for a post-hoc diagnostic figure."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from PIL import Image
from handstroke.vector_match import Index,image_vectors
from handstroke.relation_index import geometry,signature,compare,complexity,complexity_penalty
def stats(v):
 g=geometry(v);return dict(vector_count=len(v),total_arc=float(g['arc'].sum()),long_count=int((g['L']>.18).sum()),short_isolated_strength=float(g['short'].sum()),connections=float(g['contact'].sum()/2),crossings=float(g['crossing'].sum()/2),long_lines=[dict(center=g['c'][i].tolist(),chord=float(g['L'][i]),axis_deg=float(np.degrees(np.arctan2(*g['axis'][i][::-1]))%180))for i in np.argsort(-g['L'])[:5]])
def run(base,cache):
 rows=json.load(open(base/'evidence/recognition.json'));R=[r for r in rows if r['group']=='dev10'and r['old_rank']!=1];idx=Index.build(cache/'kanjivg.zip',cache/'vector_index.npz');out=[];jp=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc');fig,axs=plt.subplots(len(R),3,figsize=(11,len(R)*2.6),squeeze=False)
 for j,r in enumerate(R):
  m=np.asarray(Image.open(base/'sources'/f"working-{r['n']:03d}.png"))<128;v=image_vectors(m);g=geometry(v);sg=signature(g);label=r['label'];wrong=r['old_top'][0]['char'];d={'id':r['n'],'label':label,'old_top':wrong,'query':stats(v)}
  for k,c in enumerate((label,wrong)):
   if c not in idx.lookup:continue
   vv=idx.get(idx.lookup[c],1);gg=geometry(vv);s=compare(g,gg,sg,signature(gg));mp,jp1=complexity_penalty(complexity(g),complexity(gg));d['truth'if k==0 else 'wrong']=dict(stats(vv),**s,mass_penalty=float(mp),junction_penalty=float(jp1))
   a=axs[j,k+1]
   for seg in vv:
    x,y,dx,dy,l,_=seg;a.plot([x,x+dx],[y,y+dy],color='#21699d',lw=1+2*l)
   a.set(xlim=(-.05,1.05),ylim=(1.05,-.05),aspect='equal');a.axis('off');a.set_title(f"{'Truth'if k==0 else 'Old rank 1'} {c} | support {gg['arc'].sum():.2f}\nmissing {s['missing']:.2f}, extra {s['extra']:.2f}, mass penalty {mp:.2f}",fontproperties=jp,fontsize=11)
   a.grid(False)
  a=axs[j,0];a.imshow(~m,cmap='gray',vmin=0,vmax=1,alpha=.72);a.axis('off');a.set_title(f"Actual ink {label} | support {g['arc'].sum():.2f}\n{len(v)} vectors, fixed crop",fontproperties=jp,fontsize=11);out.append(d)
 fig.suptitle('Real brush errors: actual ink vs geometric dictionary candidates\nTruth reference shown only for post-hoc diagnosis, not inserted into search.',fontsize=14)
 fig.tight_layout(rect=[0,0,1,.95]);fig.savefig(base/'figures/real-brush-error-analysis.png',dpi=130)
 (base/'evidence/real-brush-error-analysis.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
 for z in out:print(z['label'],z['old_top'],z['query']['total_arc'],z.get('truth',{}).get('total_arc'),z.get('wrong',{}).get('total_arc'))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('cache',type=Path);a=p.parse_args();run(a.base,a.cache)
