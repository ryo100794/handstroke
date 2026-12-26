"""Visual summary of actual frozen real-glyph rankings, including missed cases."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from PIL import Image
def run(base,out):
 rows=json.load(open(base/'evidence/recognition-structured.json'));new=[r for r in rows if r['group'].startswith('new')];jp=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
 f,ax=plt.subplots(2,2,figsize=(12,8))
 groups=['new-Zhu','new-Dong','new-Wen','all new'];methods=['old_rank','relation_rank','fused50_rank'];names=['Legacy','Relation + complexity','Legacy/structure fusion']
 for a,K in zip(ax.flat[:3],[1,5,50]):
    for j,(k,n)in enumerate(zip(methods,names)):
        vals=[]
        for g in groups:
            r=new if g=='all new'else [z for z in new if z['group']==g]
            vals.append(100*sum(z[k]is not None and z[k]<=K for z in r)/len(r))
        a.bar(np.arange(4)+(.25*(j-1)),vals,.25,label=n)
    a.set_xticks(np.arange(4),['Zhu 24','Dong 25','Wen 28','All 77']);a.set_ylim(0,100);a.set_ylabel('% fixed glyphs');a.set_title(f'Top-{K}');a.legend(fontsize=8)
 a=ax[1,1];a.axis('off')
 gains=[r for r in new if r['old_rank']is None and r['relation_rank']is not None];txt='Candidate pool recoveries (old unavailable in Top50):\n'+'\n'.join(f"{r['group'].replace('new-','')}: {r['label']}  relation rank {r['relation_rank']}"for r in gains)
 a.text(.02,.95,txt,va='top',fontsize=11,fontproperties=jp)
 f.suptitle('Real-brush recognition review: 77 previously unused cells, no new writers\nTop-50 candidate coverage increases; top-1 accuracy does not. Default recognizer unchanged.',fontsize=15);f.tight_layout(rect=[0,0,1,.92]);f.savefig(out,dpi=145)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('out',type=Path);a=p.parse_args();run(a.base,a.out)
