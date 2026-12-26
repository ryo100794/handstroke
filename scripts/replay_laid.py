"""Render measured-in-model directional pinned contact states and ink."""
import argparse,json,subprocess,math
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from handstroke.directional_brush import coverage_hi,raster
from handstroke.brush_physics import mask_read
F=lambda n:ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",n)
colors=["#e0b35e","#c88a47","#b56a35","#914725","#643123"]
phases={"vertical_descent":"接触前：XY固定の垂直降下","touch_pinned":"尖った毛先の初接触","diagonal_compression":"斜めに引きながら同時に押下、毛先を保持","transition_to_guide":"押圧から元の中心線へ移る","pull":"運筆","corner_brake":"折れ減速","corner_light_lift":"折れで圧解除","corner_reposition":"折れ左上へ","corner_diagonal_press":"折れ再押し","stop_brake":"終筆減速・押圧","end_reposition":"終筆左上へ","end_diagonal_press":"終筆斜め押し","reverse_release":"逆向き解除","sweep_release":"払い加速・解除","vertical_lift":"垂直離筆"}
def replay(obj,image,out,still=None,fps=12):
 src=mask_read(obj["source"]);h,w=src.shape;origin=np.asarray(obj["origin_px"]);gray=np.asarray(Image.open(image).convert("L"));assert gray.shape==src.shape
 gh=np.repeat(np.repeat(gray,6,0),6,1);bg=np.repeat((200+.215*gh).astype(np.uint8)[...,None],3,2)
 acc=np.zeros((h*6,w*6),bool);binacc=np.zeros_like(src);proc=subprocess.Popen(["ffmpeg","-hide_banner","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","1100x700","-r",str(fps),"-i","-","-an","-c:v","libx264","-pix_fmt","yuv420p","-movflags","+faststart",out],stdin=subprocess.PIPE)
 n=0;st=[]
 for s in obj["strokes"]:
  for f in s["fragments"]:
   first=next(z for z in f["frames"]if z["phase"]=="touch_pinned");anchor=np.asarray(first["outer_tip_mean_px"]);di=np.array([1.,1.])/math.sqrt(2)
   for q in f["frames"]:
    zz=coverage_hi(src.shape,q,origin);acc|=zz;binacc|=raster(src.shape,q,origin)
    rgb=bg.copy();rgb[acc]=[31,31,33];rgb[zz]=[185,47,32]
    im=Image.new("RGB",(1100,700),"white");d=ImageDraw.Draw(im)
    d.text((15,6),f"{obj['character']} 第{s['stroke_index']}画　深い押し込み・毛側面の接触長",font=F(28),fill="#163d50")
    d.text((15,44),phases[q["phase"]],font=F(24),fill="#a02c23")
    # fixed first-tip crop, actual supersampled deposition
    cam=anchor if np.linalg.norm(np.asarray(q["root_px"])-anchor)<10 else np.asarray(q["root_px"]);xx,yy=cam-origin;x0=max(0,int(xx)-7);y0=max(0,int(yy)-7);x1=min(w,x0+20);y1=min(h,y0+18);box=(x0*6,y0*6,x1*6,y1*6)
    tile=Image.fromarray(rgb).crop(box).resize((460,420),Image.Resampling.NEAREST);im.paste(tile,(15,115));d.text((15,82),"始筆拡大・上面：薄灰＝元墨、黒＝累積、赤＝現接触",font=F(16),fill="#555")
    def xy(p):x,y=np.asarray(p)-origin;return 15+(x-x0+.5)*460/(x1-x0),115+(y-y0+.5)*420/(y1-y0)
    root=xy(q["root_px"]);tip=xy(q["outer_tip_mean_px"]);touch=xy(anchor)
    d.line([touch,root],fill="#378fa7",width=2)
    for p,c in ((touch,"#854787"),(root,"#1468a0"),(tip,"#1b9a51")):
     if 15<=p[0]<=475 and 115<=p[1]<=535:d.ellipse((p[0]-6,p[1]-6,p[0]+6,p[1]+6),outline=c,width=2)
    # Side projection along actual diagonal from fixed first tip.
    side_ref=anchor if np.linalg.norm(np.asarray(q["root_px"])-anchor)<7 else np.asarray(q["root_px"])-di*2;cx,py=719,536;H=max(z["free_length_px"]for z in q["hairs"]);S=min(300/(H*1.25),52)
    def proj(p):return cx+float((np.asarray(p)-side_ref)@di)*S
    rz=py-S*q.get("shaft_base_height_px",H+q["shaft_height_px"]-q["compression_px"]);rx=proj(q["root_px"])
    d.text((515,82),"側面：緑=紙面接触、茶=紙から離れた曲線",font=F(18),fill="#555")
    d.line([(510,py),(1080,py)],fill="#66513c",width=3);ax0=proj(anchor);
    if 510<=ax0<=1080:d.line([(ax0,py-20),(ax0,py+14)],fill="#854787",width=2)
    d.rectangle((rx-12,rz-62,rx+12,rz),fill="#b68b56",outline="#5a3a25");d.line([(rx,rz-62),(rx,rz)],fill="#2479a7",width=4)
    for z in sorted(q["hairs"],key=lambda h:-h["ring"]):
     ax=proj(z["anchor_xy"]);tx=proj(z["tip_xy"]);ex=proj(z["contact_end_xy"]);ty=py-S*(z["tip_height_px"]+q["shaft_height_px"])
     if "curve_xyz"in z:
      C=np.asarray(z["curve_xyz"]);pts=[(proj(c[:2]),py-S*c[2])for c in C]
      # Actual solved-in-model contact segment and free curve are separate.
      if z["normal_load"]>0 and len(pts)>2:
       d.line(pts[:2],fill="#168d53",width=2);d.line(pts[1:],fill=colors[z["ring"]],width=1)
      else:d.line(pts,fill=colors[z["ring"]],width=1)
     else:
      pts=[]
      for u in np.linspace(0,1,30):pts.append((ax+(ex-ax)*u*u,rz+(ty-rz)*(2*u-u*u)))
      d.line(pts,fill=colors[z["ring"]],width=1)
      if z["normal_load"]>0:d.line([(ex,py),(tx,py)],fill="#358c52",width=2)
    d.text((15,550),f"接触 {q['contact_count']}/63本・面積 {q['instantaneous_contact_area_px2']:.3f}px²・先端半径 {q['instantaneous_tip_radius_px']:.3f}px",font=F(19),fill="#223d50")
    move=q["outer_tip_distance_from_touch_px"];d.text((15,580),f"根元速度 {q['root_speed_px_per_t']:.2f}px/t・先端変位 {'—'if move is None else format(move,'.3f')}px・外周stick {q['outer_stick_count']}/24",font=F(19),fill="#163d50")
    d.text((15,610),f"押下 {q['compression_px']:.3f}px・荷重 {q['total_normal_load']:.2f}・外周接触長中央値 {q['outer_median_laid_length_px']:.3f}px",font=F(18),fill="#555")
    d.text((15,660),"始筆曲線は毛長制約と紙面接触から計算。物性未校正、観測中心線・辞書順不変。",font=F(16),fill="#555")
    if q["phase"] in ("touch_pinned","diagonal_compression"):st.append((q,im.copy()))
    rep=max(1,round(q["dt"]*fps*2.2))
    for _ in range(rep):proc.stdin.write(im.tobytes());n+=1
 proc.stdin.close();assert proc.wait()==0;assert np.array_equal(binacc,mask_read(obj["predicted"]));print("raster exact",binacc.sum(),"frames",n,"seconds",n/fps)
 if still and len(st)>2:
  z=Image.new("RGB",(1650,350),"white")
  for i,(q,im)in enumerate([st[0],st[len(st)//2],st[-1]]):z.paste(im.resize((550,350)),(i*550,0))
  z.save(still)
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("json");p.add_argument("image");p.add_argument("video");p.add_argument("--still");a=p.parse_args();replay(json.load(open(a.json)),a.image,a.video,a.still)
