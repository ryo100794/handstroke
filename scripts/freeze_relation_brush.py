"""Freeze previously unused cells of two cached official brush manuscript pages."""
import json,hashlib,argparse
from pathlib import Path
from PIL import Image
def run(out,zhu,dong,truth):
 out=Path(out);(out/'sources').mkdir(exist_ok=True);records=[]
 Z=Image.open(zhu);D=Image.open(dong);old=json.load(open(truth));cuts=old['cuts']
 # Independent new crops, not independent writers: no overlap with first 12
 # Zhu rightmost two columns or first 35 Dong cell records.
 def save(im,box,c,author,origin,prior):
  name=f'{author.lower()}-{len(records):02d}.png';path=out/'sources'/name;im.crop(box).save(path)
  records.append(dict(file=name,label=c,author=author,box=box,source=origin,prior_overlap=prior,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
 zcols=[(320,374,'習聽禍因惡積'),(226,284,'福緣善慶尺璧'),(172,226,'非寶寸陰是競'),(112,172,'資父事君曰嚴')]
 y=[60,108,156,204,252,300,354]
 for a,b,text in zcols:
  for i,c in enumerate(text):save(Z,[a+2,y[i]+2,b-2,y[i+1]-2],c,'Zhu','NPM item2555 image521608 CC BY4.0',False)
 for a,b,start,txt in [(1345,1441,5,'雨露結為霜金生麗水玉'),(1245,1345,0,'出崑岡劍號巨闕珠稱夜光果珍李柰')]:
  for j,c in enumerate(txt):
   i=start+j;save(D,[a+5,cuts[i]+5,b-5,cuts[i+1]-5],c,'Dong','NPM item2586 image522016 CC BY4.0',False)
 (out/'evidence/frozen-brush-holdout.json').write_text(json.dumps(dict(records=records,new_regions=True,new_authors=False,frozen_before_retrieval=True,truth_not_used_for_ranking=True),ensure_ascii=False,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('out');p.add_argument('zhu');p.add_argument('dong');p.add_argument('truth');a=p.parse_args();run(a.out,a.zhu,a.dong,a.truth)
