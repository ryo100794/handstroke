"""Compare actual observed ink and entry-only/early-pull predictions."""
import argparse,json
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from handstroke.directional_brush import coverage_hi
from handstroke.brush_physics import mask_read
F=lambda n:ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",n)
def run(records,image,output,roi):
 x,y,X,Y=roi;M=mask_read(records[0]["source"]);g=np.asarray(Image.open(image).convert("L"));src=M[y:Y,x:X];origin=np.asarray(records[0]["origin_px"])
 dimg=Image.new("RGB",(1200,740),"white");d=ImageDraw.Draw(dimg)
 d.text((15,4),"立 第5画：実原墨の始筆と自動抽出した先端・斜め押圧",font=F(26),fill="#173d50")
 raw=Image.fromarray(g[y:Y,x:X]).resize((285,238),Image.Resampling.NEAREST).convert("RGB")
 dimg.paste(raw,(10,72));d.text((10,43),"原画像　補間なし",font=F(18),fill="#555")
 dimg.paste(raw,(10,393));d.text((10,365),"原画像・5点分比較基準",font=F(17),fill="#555")
 for i,r in enumerate(records):
  f=r["strokes"][0]["fragments"][0];A=np.zeros_like(M);B=np.zeros_like(M);n=0
  for q in f["frames"]:
   if q["phase"]=="pull":n+=1
   if n>5:break
   z=coverage_hi(M.shape,q,origin).reshape(M.shape[0],6,M.shape[1],6).mean((1,3))>=.25
   B|=z
   if n==0:A|=z
  ox=310+i*295
  for j,P in enumerate([A,B]):
   p=P[y:Y,x:X];v=np.repeat(g[y:Y,x:X,None],3,2);v[src]=[75,75,75];v[p]=[198,60,40];v[src&p]=[28,115,172]
   tile=Image.fromarray(v).resize((285,238),Image.Resampling.NEAREST)
   oy=72+j*321;dimg.paste(tile,(ox,oy));title=("旧:中心線基準"if i==0 else "新:原墨先端＋押圧"if i==1 else "強い押圧(比較)")
   d.text((ox,oy-29),title+(" 初期" if j==0 else " 5点"),font=F(17),fill="#163d50")
   overlap=(src&p).sum();iou=overlap/max(1,(src|p).sum());d.text((ox,oy+242),f"IoU {iou:.3f} / 不足{int((src&~p).sum())} / 過剰{int((p&~src).sum())}",font=F(16),fill="#555")
 d.text((10,680),"青=原墨一致、灰=不足、赤=余分。初期と中心線5点までを分ける。",font=F(19),fill="#555")
 d.text((10,710),"原墨は静止画像、運筆順序・圧力は推定。墨の物理寸法換算と実際の時系列は不明。",font=F(17),fill="#555")
 dimg.save(output)
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("old");p.add_argument("apex");p.add_argument("strong");p.add_argument("image");p.add_argument("output");p.add_argument("--roi",nargs=4,type=int,default=[6,35,18,45]);a=p.parse_args();run([json.load(open(x))for x in [a.old,a.apex,a.strong]],a.image,a.output,a.roi)
