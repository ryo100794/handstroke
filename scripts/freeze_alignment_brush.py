"""Fixed previously unused manuscript cells; labels only for evaluation."""
import argparse,json,hashlib
from pathlib import Path
from PIL import Image
def main():
 p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('dong');p.add_argument('dong_truth');p.add_argument('wen');p.add_argument('wen_truth');a=p.parse_args();B=a.base;records=[]
 for author,src,truth,cols,item in [('Dong',a.dong,a.dong_truth,[(1075,1170,'菜重芥薑海鹹河淡鱗潛羽翔龍師火'),(980,1075,'帝鳥官人皇始制文字乃服衣裳推位')],'NPM item2586 image522016 CC BY4.0'),('Wen',a.wen,a.wen_truth,[(980,1040,'薑海鹹河淡鱗潛羽翔龍師火帝鳥官人皇始制文字')],'NPM item17583 image915330 CC BY4.0')]:
    im=Image.open(src);cuts=json.load(open(truth))['cuts'];margin=5 if author=='Dong'else 3
    for x,X,text in cols:
      for i,c in enumerate(text):
        box=[x+margin,cuts[i]+margin,X-margin,cuts[i+1]-margin];name=f'{author.lower()}-{len(records):02d}.png';q=B/'sources'/name;im.crop(box).save(q);records.append(dict(author=author,label=c,box=box,file=name,source=item,sha256=hashlib.sha256(q.read_bytes()).hexdigest()))
 (B/'evidence/frozen-alignment-holdout.json').write_text(json.dumps(dict(records=records,new_regions=True,previously_known_authors=True,frozen_before_scoring=True,truth_not_used_for_query=True),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
