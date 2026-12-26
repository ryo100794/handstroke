"""Render the saved physical simulation JSON. No new motion is created."""
import argparse,json,subprocess
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from handstroke.brush_physics import mask_read,stamp
def run(obj,image,out,fps=12):
 src=mask_read(obj["source"]);h,w=src.shape;origin=np.array(obj["origin_px"]);grey=np.asarray(Image.open(image).convert("L"))
 if grey.shape!=src.shape:raise ValueError("source size differs")
 bg=np.repeat((190+grey*.255).astype(np.uint8)[...,None],3,axis=2)
 fnt="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc";F=lambda n:ImageFont.truetype(fnt,n)
 acc=np.zeros_like(src);n=0;W,H=960,600;scale=min(395/w,405/h);ow,oh=round(w*scale),round(h*scale);ox=10+(420-ow)//2;oy=100+(405-oh)//2
 proc=subprocess.Popen(["ffmpeg","-hide_banner","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","960x600","-r",str(fps),"-i","-","-an","-c:v","libx264","-pix_fmt","yuv420p","-movflags","+faststart",str(out)],stdin=subprocess.PIPE)
 tr={"vertical_descent":"垂直降下（XY固定）","initial_compression":"初接触・垂直押圧","diagonal_press":"接触後：左上→右下へ押す","pull":"引く：毛束の曲げと摩擦","corner_light_lift":"折れ：圧力を弱める","corner_reposition":"折れ：軽く浮かせて移動","corner_diagonal_press":"折れ：斜めに押し直す","end_press":"終筆：再押圧","vertical_lift":"垂直離筆"}
 for s in obj["strokes"]:
  for b in s["fragments"]:
   for q in b["frames"]:
    now=stamp(src.shape,q,origin);acc|=now;rgb=bg.copy();rgb[acc]=[27,30,32];rgb[now]=[203,62,44]
    canvas=Image.new("RGB",(W,H),"white");d=ImageDraw.Draw(canvas);canvas.paste(Image.fromarray(rgb).resize((ow,oh),Image.Resampling.NEAREST),(ox,oy))
    d.text((18,7),f"{obj['character']} 第{s['stroke_index']}画　垂直筆軸・毛束接触の物理モデル",font=F(25),fill="#193c51")
    d.text((18,43),tr[q["phase"]],font=F(23),fill="#a23329")
    d.text((18,76),"原墨＝薄灰　累積接触＝黒　現在の接触＝赤",font=F(16),fill="#394c56")
    # Paper-plane view includes root and contact point.
    def xy(p):x,y=np.array(p)-origin;return ox+x*scale,oy+y*scale
    r=xy(q["root_px"]);t=xy(q["tip_px"]);d.line([r,t],fill="#159e9b",width=3)
    for p,c in [(r,"#1178aa"),(t,"#1a9451")]:x,y=p;d.ellipse((x-5,y-5,x+5,y+5),fill=c,outline="white",width=1)
    d.text((455,83),"側面：筆軸は常に垂直（傾き0°）",font=F(19),fill="#193c51")
    px,py=690,425;d.line([(465,py),(945,py)],fill="#765c3e",width=4)
    # Project actual XY bend vector onto side diagram horizontal axis.
    root=np.array(q["root_px"]);tip=np.array(q["tip_px"]);delta=tip-root
    bend=float(np.linalg.norm(delta));vx=float(delta[0]) if abs(delta[0])>=abs(delta[1]) else float(delta[1])
    tipx=px+max(-150,min(150,vx*30));height=q["shaft_height_above_contact_px"];load=q["normal_load"]
    ty=py-round(30*height);ry=py-160-round(25*height)+round(16*load)
    d.rectangle((px-16,ry-160,px+16,ry),fill="#b88a58",outline="#503c28")
    d.line([(px,ry-160),(px,ry)],fill="#287ca5",width=4)
    for a in np.linspace(-1,1,13):
     p=[]
     for u in np.linspace(0,1,30):
      x=px+a*12+(tipx-px)*u*u+a*q["radius_px"]*4*u
      y=ry+(ty-ry)*u
      p.append((x,y))
     d.line(p,fill="#472f20",width=2)
    d.ellipse((tipx-4,ty-4,tipx+4,ty+4),fill="#189a50");d.text((470,455),f"状態 {q['regime']}  荷重 {load:.2f}  曲げ {bend:.2f}px",font=F(18),fill="#193c51")
    d.text((20,523),"青：根元　緑：毛先　側面は面内曲げの代表投影",font=F(20),fill="#45545c")
    d.text((20,555),"単位未校正の低次元推定。筆順・線央の観測値を変更しない。",font=F(17),fill="#555")
    rep=4 if q["phase"]!="pull" else 1
    for _ in range(rep):proc.stdin.write(canvas.tobytes());n+=1
 proc.stdin.close();assert proc.wait()==0
 assert np.array_equal(acc,mask_read(obj["predicted"]))
 print("frames",n,"seconds",n/fps,"predicted raster exact",int(acc.sum()))
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("json");p.add_argument("image");p.add_argument("output");p.add_argument("--fps",type=int,default=12);a=p.parse_args();run(json.load(open(a.json)),a.image,a.output,a.fps)
