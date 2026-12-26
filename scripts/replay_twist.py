"""Render synchronous 0/+/- yaw from actual simulation JSON; no new path."""
import argparse,json,subprocess,math
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from handstroke.directional_brush import coverage_hi
from handstroke.brush_physics import mask_read
F=lambda n:ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",n)
cols=["#e0b35e","#c88a47","#b56a35","#914725","#643123"]
def run(objects,image,out,still=None,fps=12):
 src=mask_read(objects[0]["source"]);h,w=src.shape;origin=np.asarray(objects[0]["origin_px"]);g=np.asarray(Image.open(image).convert("L"));assert g.shape==src.shape
 gh=np.repeat(np.repeat(g,6,0),6,1);bg=np.repeat((200+.215*gh).astype(np.uint8)[...,None],3,2)
 F0=[r["strokes"][0]["fragments"][0]["frames"]for r in objects]
 assert all(len(F0[0])==len(z)for z in F0)
 acc=[np.zeros((h*6,w*6),bool)for _ in objects];pred=[np.zeros_like(src)for _ in objects]
 p=subprocess.Popen(["ffmpeg","-hide_banner","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","1200x720","-r",str(fps),"-i","-","-an","-c:v","libx264","-pix_fmt","yuv420p","-movflags","+faststart",out],stdin=subprocess.PIPE)
 n=0;midim=None;lastim=None;best=-1
 for qs in zip(*F0):
  im=Image.new("RGB",(1200,720),"white");d=ImageDraw.Draw(im);d.text((14,5),"立 第5画：同じ運筆・押圧で軸周りのねじり 0° / +8° / −8°",font=F(26),fill="#163d50")
  d.text((14,42),"正のねじりは紙面座標 +X（右）→−Y（上）。赤＝現接触、黒＝累積、薄灰＝原墨",font=F(17),fill="#555")
  for j,(q,r)in enumerate(zip(qs,objects)):
   z=coverage_hi(src.shape,q,origin);acc[j]|=z;pred[j]|=z.reshape(h,6,w,6).mean((1,3))>=.25
   a=bg.copy();a[acc[j]]=[25,29,32];a[z]=[191,54,35]
   x=j*400;root=np.asarray(q["root_px"]);tip=np.asarray(q["outer_tip_mean_px"]);cam=root-origin;x0=max(0,min(w-20,int(cam[0])-10));y0=max(0,min(h-18,int(cam[1])-9))
   tile=Image.fromarray(a).crop((x0*6,y0*6,(x0+20)*6,(y0+18)*6)).resize((380,342),Image.Resampling.NEAREST);im.paste(tile,(x+10,100))
   yaw=math.degrees(q["shaft_yaw_rad"]);d.text((x+10,73),f"設定 {r['yaw_max_deg']:+.0f}°　実yaw {yaw:+.2f}°",font=F(20),fill="#163d50")
   def xy(p):u,v=np.asarray(p)-origin;return x+10+(u-x0+.5)*19,100+(v-y0+.5)*19
   # Show actual per-hair anchors and contact endpoints on plan view.
   R=xy(root);T=xy(tip);d.line([R,T],fill="#246d9c",width=2)
   for a0 in q["hairs"][::4]:
    px,py=xy(a0["anchor_xy"]);d.ellipse((px-1,py-1,px+1,py+1),fill="#1d79ac")
   for pt,col in [(R,"#106f9e"),(T,"#1b9a51")]:d.ellipse((pt[0]-5,pt[1]-5,pt[0]+5,pt[1]+5),outline=col,width=2)
   # Side projection of actual deformation along horizontal motion.
   cx=x+200;py=584;H=max(a0["free_length_px"]for a0 in q["hairs"]);scale=10
   base=py-scale*(H+q["shaft_height_px"]-q["compression_px"])
   d.line([(x+14,py),(x+386,py)],fill="#795c37",width=2)
   d.rectangle((cx-6,base-30,cx+6,base),fill="#b68a58",outline="#694620")
   for a0 in sorted(q["hairs"],key=lambda z:-z["ring"]):
    ax=cx+(a0["anchor_xy"][0]-root[0])*scale;tx=cx+(a0["tip_xy"][0]-root[0])*scale;ex=cx+(a0["contact_end_xy"][0]-root[0])*scale;ty=py-(a0["tip_height_px"]+q["shaft_height_px"])*scale
    pts=[(ax+(ex-ax)*t*t,base+(ty-base)*(2*t-t*t))for t in np.linspace(0,1,18)]
    d.line(pts,fill=cols[a0["ring"]],width=1)
    if a0["normal_load"]>0:d.line([(tx,py),(ex,py)],fill="#349252",width=1)
   dy=tip[1]-qs[0]["outer_tip_mean_px"][1]
   d.text((x+12,600),f"毛先Y差 {dy:+.3f}px",font=F(18),fill="#164a68")
   d.text((x+12,628),f"接触幅 {q['contact_width_y_px']:.2f}px  荷重 {q['total_normal_load']:.1f}",font=F(15),fill="#555")
  d.text((14,672),"同じ根元座標・dt・圧力。相対物性は未校正。側面曲線は計算端点間の補間表示。",font=F(17),fill="#555")
  d.text((14,695),"緑=接触端　青=根元　黒い累積墨の幅を比較。",font=F(15),fill="#555")
  if abs(qs[1]["shaft_yaw_rad"])>best:best=abs(qs[1]["shaft_yaw_rad"]);midim=im.copy()
  lastim=im.copy();rep=max(1,round(qs[0]["dt"]*fps*1.6))
  for _ in range(rep):p.stdin.write(im.tobytes());n+=1
 p.stdin.close();assert p.wait()==0
 for m,r in zip(pred,objects):assert np.array_equal(m,mask_read(r["predicted"]))
 print("all 3 predicted rasters exact",*[int(a.sum())for a in pred],"frames",n,"seconds",n/fps)
 if still:
  # Full-stroke raster plus mid-twist state from computation.
  c=Image.new("RGB",(1200,1000),"white");d=ImageDraw.Draw(c);c.paste(midim,(0,0))
  for j,(r,m)in enumerate(zip(objects,pred)):
   u=np.repeat((200+.215*g).astype(np.uint8)[...,None],3,2);u[m]=[25,25,25]
   pic=Image.fromarray(u).resize((225,210),Image.Resampling.NEAREST);c.paste(pic,(j*400+85,740))
   widths=np.sum(m,axis=0)[18:35];d.text((j*400+35,950),f"中央幅 {widths.mean():.3f}px / 累積墨 {m.sum()}px",font=F(20),fill="#163d50")
  c.save(still)
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("zero");p.add_argument("positive");p.add_argument("negative");p.add_argument("image");p.add_argument("out");p.add_argument("--still");a=p.parse_args();run([json.load(open(x))for x in [a.zero,a.positive,a.negative]],a.image,a.out,a.still)
