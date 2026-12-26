import argparse,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from handstroke.brush_physics import mask_read
p=argparse.ArgumentParser();p.add_argument('hold');p.add_argument('release');p.add_argument('photo');p.add_argument('output');a=p.parse_args()
F=[json.load(open(x))for x in [a.hold,a.release]];Q=[[q for q in r['strokes'][0]['fragments'][0]['frames']if q['phase']=='pull']for r in F]
plt.rcParams['font.family']='Noto Sans CJK JP'
fig,axs=plt.subplots(3,2,figsize=(12,10));keys=[('total_normal_load','法線力（相対）'),('compression_px','押下Z (px)'),('outer_median_laid_length_px','外周接触長中央値 (px)'),('outer_tip_mean_px','毛先と根元X (px)')]
for ax,(k,label) in zip(axs.flat[:4],keys):
 for q,name,col in zip(Q,['力保持','圧解除'],['#146a95','#b75932']):
  x=np.arange(len(q))
  if k=='outer_tip_mean_px':
   ax.plot(x,[z[k][0]for z in q],label=name+'毛先',color=col);ax.plot(x,[z['root_px'][0]for z in q],label=name+'根元',color=col,linestyle='--')
  else:ax.plot(x,[z[k]for z in q],label=name,color=col)
 ax.set_title(label);ax.set_xlabel('横引き中心点番号');ax.grid(alpha=.25);ax.legend(fontsize=9)
img=np.asarray(Image.open(a.photo).convert('L'));src=mask_read(F[0]['source'])
for ax,r,name in zip(axs.flat[4:],F,['力保持','圧解除']):
 m=mask_read(r['predicted']);rgb=np.repeat(img[...,None],3,2);rgb[src]=[120,120,120];rgb[m]=[193,52,37];rgb[m&src]=[26,112,156];ax.imshow(rgb,interpolation='nearest');ax.set_title(f'{name}: 一致{(m&src).sum()} / 過剰{(m&~src).sum()}');ax.axis('off')
fig.suptitle('立 第5画：力保持＋根元を原墨へ誘導／圧解除（軌跡は別）' if F[0].get('guide_aligned')!=F[1].get('guide_aligned') else '立 第5画：同じ根元軌跡で押し付け力維持と圧解除を比較',fontsize=21);fig.tight_layout();fig.savefig(a.output,dpi=120)
