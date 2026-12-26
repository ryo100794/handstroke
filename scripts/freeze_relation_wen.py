"""Freeze previously unused Wen Zhengming glyph cells before structural retrieval test."""
import json,hashlib,argparse
from PIL import Image
from pathlib import Path
def main():
 p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('source');p.add_argument('truth');a=p.parse_args();B=a.base;im=Image.open(a.source);old=json.load(open(a.truth));cuts=old['cuts'];records=[]
 for x0,x1,start,txt in [(1099,1158,14,'雨露結為霜金生'),(1040,1099,0,'麗水玉出崑岡劍號巨闕珠稱夜光果珍李柰菜重芥')]:
  for j,c in enumerate(txt):
   i=start+j;b=[x0+3,cuts[i]+3,x1-3,cuts[i+1]-3];name=f'wen-{len(records):02d}.png';q=B/'sources'/name;im.crop(b).save(q);records.append(dict(file=name,label=c,author='Wen',box=b,source='NPM item17583 image915330 CC BY4.0',sha256=hashlib.sha256(q.read_bytes()).hexdigest()))
 (B/'evidence/frozen-wen-holdout.json').write_text(json.dumps(dict(records=records,new_regions=True,new_author_for_this_variant=True,writer_previously_used_in_project=True,frozen_before_structured_scoring=True),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
