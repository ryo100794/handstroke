"""Replay actual multi-bristle states and export static geometry comparisons."""
import argparse,json,math,subprocess
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from handstroke.bristle_bundle import raster
from handstroke.brush_physics import mask_read
F=lambda n:ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",n)
colors=["#e9b46b","#da8b50","#b96336","#9a4925","#6b3524"]
phase={"vertical_descent":"垂直降下・XY固定","initial_contact":"初接触・押し込む","diagonal_press":"左上→右下の斜め押し","pull":"運筆：中央は加速","corner_brake":"折れ：減速","corner_light_lift":"折れ：軽く圧解除","corner_reposition":"折れ：左上へ戻す","corner_diagonal_press":"折れ：斜め再押し","stop_brake":"止め：減速・押す","end_reposition":"終筆：左上へ","end_diagonal_press":"終筆：小さな斜め押し","reverse_release":"止め：逆向き解除","sweep_release":"払い：加速し圧解除","vertical_lift":"垂直離筆"}
def side(d,q,bounds):
 x0,y0,x1,y1=bounds;cx=(x0+x1)/2;paper=y1-16
 H=max(h["free_length_px"]for h in q["hairs"]);factor=min((y1-y0-40)/(H*1.30), (x1-x0)/6)
 root=np.array(q["root_px"]);base=paper-factor*(H+q["shaft_height_px"]-q["compression_px"])
 d.line([(x0,paper),(x1,paper)],fill="#755b36",width=2)
 d.rectangle((cx-12,base-25,cx+12,base),fill="#b68c5a",outline="#513a29")
 d.line([(cx,base-25),(cx,base)],fill="#2b83aa",width=3)
 for z in sorted(q["hairs"],key=lambda z:(-z["ring"],z["anchor_xy"][1])):
  a=(np.array(z["anchor_xy"])-root)[0];t=(np.array(z["tip_xy"])-root)[0];h=z["tip_height_px"]+q["shaft_height_px"]
  ax=cx+a*factor;tx=cx+t*factor;ty=paper-h*factor
  pts=[]
  for u in np.linspace(0,1,28):
   # Rendering of actual anchor and tip using initial taper/curved interpolation.
   x=ax+(tx-ax)*(2*u-u*u);y=base+(ty-base)*u
   pts.append((x,y))
  d.line(pts,fill=colors[z["ring"]],width=1)
  if z["normal_load"]>0:d.ellipse((tx-1,ty-1,tx+1,ty+1),fill="#1b984e")
def still(q,output):
 im=Image.new("RGB",(1200,480),"white");d=ImageDraw.Draw(im)
 d.text((18,8),"実シミュレーションの毛束：外周長、内周短、尖った先端から順次接触",font=F(25),fill="#193c51")
 stages=[q[0],next(z for z in q if z["contact_count"]==24),max(q,key=lambda z:z["contact_count"])]
 for i,z in enumerate(stages):
  x=i*400;d.text((x+14,45),f"{phase[z['phase']]}：接触 {z['contact_count']}本",font=F(20),fill="#193c51")
  side(d,z,(x+20,80,x+380,390))
  d.text((x+20,410),f"荷重 {z['total_normal_load']:.2f}, Z {z['shaft_height_px']:.2f}",font=F(18),fill="#555")
 d.text((20,448),"色＝5つの毛長リング。緑＝接触端。単位未校正、個々の毛の曲線は端点間の補間表示。",font=F(17),fill="#555")
 im.save(output)
def render(obj,image,out,static=None,fps=12):
 src=mask_read(obj["source"]);h,w=src.shape;origin=np.array(obj["origin_px"]);grey=np.asarray(Image.open(image).convert("L"));assert grey.shape==src.shape
 bg=np.repeat((190+grey*.255).astype(np.uint8)[...,None],3,axis=2)
 if static:still(obj["strokes"][0]["fragments"][0]["frames"],static)
 acc=np.zeros_like(src);scale=min(395/w,385/h);ow,oh=round(w*scale),round(h*scale);ox=10+(420-ow)//2;oy=100+(385-oh)//2;n=0
 proc=subprocess.Popen(["ffmpeg","-hide_banner","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","960x600","-r",str(fps),"-i","-","-an","-c:v","libx264","-pix_fmt","yuv420p","-movflags","+faststart",str(out)],stdin=subprocess.PIPE)
 for s in obj["strokes"]:
  for f in s["fragments"]:
   last=None
   for q in f["frames"]:
    z=raster(src.shape,q,origin);acc|=z;rgb=bg.copy();rgb[acc]=[26,30,33];rgb[z]=[206,57,38]
    im=Image.new("RGB",(960,600),"white");d=ImageDraw.Draw(im);im.paste(Image.fromarray(rgb).resize((ow,oh),Image.Resampling.NEAREST),(ox,oy))
    d.text((15,5),f"{obj['character']} 第{s['stroke_index']}画　外周長・内周短の63毛束",font=F(27),fill="#193c51");d.text((15,40),phase[q["phase"]],font=F(23),fill="#ad3026")
    d.text((15,75),"上面：原墨＝薄灰、累積＝黒、現接触＝赤",font=F(16),fill="#555")
    def xy(p):x,y=np.array(p)-origin;return (ox+x*scale,oy+y*scale)
    r=xy(q["root_px"]);d.ellipse((r[0]-4,r[1]-4,r[0]+4,r[1]+4),fill="#1c72b0")
    for a in q["hairs"]:
     if a["normal_load"]>0:
      x,y=xy(a["tip_xy"]);d.ellipse((x-1,y-1,x+1,y+1),fill="#1a9753")
    d.text((440,78),"側面：垂直軸・尖った毛束と曲げ",font=F(20),fill="#193c51");side(d,q,(450,120,940,449))
    speed=0 if last is None else float(np.linalg.norm(np.array(q["root_px"])-last)/q["dt"]);last=np.asarray(q["root_px"])
    d.text((440,460),f"接触 {q['contact_count']}/63本　荷重 {q['total_normal_load']:.2f}",font=F(19),fill="#193c51")
    d.text((440,490),f"速度 {speed:.2f} px/t  Δt {q['dt']:.2f}",font=F(19),fill="#193c51")
    d.rectangle((444,519,925,532),outline="#777");d.rectangle((444,519,444+min(481,speed/4*481),532),fill="#398fae")
    d.text((15,540),"青＝根元、緑＝接触端。速度はモデルの相対値、実筆圧・時刻未測定。",font=F(17),fill="#555")
    d.text((15,568),"毛の曲線は端点の補間表示。元線央・順序を変更しない。",font=F(17),fill="#555")
    # Presentation sampling from actual dt; slow phases remain slower.
    rep=max(1,round(q["dt"]*fps*1.8))
    for _ in range(rep):proc.stdin.write(im.tobytes());n+=1
 proc.stdin.close();assert proc.wait()==0;assert np.array_equal(acc,mask_read(obj["predicted"]));print("raster exact",acc.sum(),"frames",n,"seconds",n/fps)
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("json");p.add_argument("image");p.add_argument("video");p.add_argument("--static");p.add_argument("--fps",type=int,default=12);a=p.parse_args();render(json.load(open(a.json)),a.image,a.video,a.static,a.fps)
