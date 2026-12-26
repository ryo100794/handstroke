"""Replay actual independent rod positions, hair contact and paper deposit."""
import argparse,json,subprocess,math
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from handstroke.discrete_hairs import deposit,capsule_contacts
from handstroke.brush_physics import mask_read
F=lambda n:ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",n)
colors=["#d49a45","#b97135","#94522d","#72402d","#473128"]
def pair_stats(P,B,r):
 c=capsule_contacts(P,r)
 if c is None:return 0,0.,0.
 i,j,s,t,n,p=c;K=P.shape[1]-1;N=P.shape[1];ids=np.stack([i//K*N+i%K,i//K*N+i%K+1,j//K*N+j%K,j//K*N+j%K+1],1);coef=np.stack([1-s,s,-(1-t),-t],1)
 d=np.sum(coef[:,:,None]*(P.reshape(-1,3)[ids]-B.reshape(-1,3)[ids]),1);tang=d-np.sum(d*n,1)[:,None]*n;v=np.linalg.norm(tang,axis=1)
 return len(set(zip((i//K).tolist(),(j//K).tolist()))),float(v.mean()),float(v.max())
def replay(objs,image,out,still=None,summary=None,fps=12):
 src=mask_read(objs[0]["source"]);h,w=src.shape;origin=np.asarray(objs[0]["origin_px"]);gray=np.array(Image.open(image).convert("L"));assert gray.shape==src.shape
 bkg=np.repeat((190+.255*gray).astype(np.uint8)[...,None],3,2)
 A=[np.zeros_like(src)for _ in objs];prev=[None]*len(objs);S=[[]for _ in objs]
 proc=subprocess.Popen(["ffmpeg","-hide_banner","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","1200x720","-r",str(fps),"-i","-","-an","-c:v","libx264","-pix_fmt","yuv420p","-movflags","+faststart",out],stdin=subprocess.PIPE)
 n=0;save=None;best=0
 for idx,qs in enumerate(zip(*[r["frames"]for r in objs])):
  im=Image.new("RGB",(1200,720),"white");d=ImageDraw.Draw(im)
  d.text((10,4),"63本×6節点：毛間摩擦ゼロ／有限／一体拘束(人工対照)" if any(r.get("locked_control")for r in objs) else "63本×6節点の個別毛：毛間摩擦ゼロ／有限／高摩擦近似",font=F(25),fill="#173c51")
  d.text((10,40),"計算された節点・毛間接触。毛の相対移動を直接表示。残留貫通あり、未収束の実験。",font=F(17),fill="#a33c2d")
  for j,(q,r)in enumerate(zip(qs,objs)):
   x=400*j;P=np.asarray(q["positions"]);B=P if prev[j]is None else prev[j];cnt,sl,slmax=pair_stats(P,B,r["radius_px"]);prev[j]=P
   S[j].append(dict(phase=q["phase"],pair_count=cnt,mean_tangential_relative_displacement_px=sl,max_tangential_relative_displacement_px=slmax,root_height=q["root_height"],reaction=q["normal_reaction_proxy"],target=q["target_reaction_proxy"],penetration=q["max_capsule_penetration"],length_error=q["max_segment_relative_error"]))
   m=deposit(src.shape,P,r["radius_px"],origin);A[j]|=m;rgb=bkg.copy();rgb[A[j]]=[28,28,31];rgb[m]=[198,53,39]
   root=np.asarray(q["root_px"]);u0=root-origin;bx=max(0,min(w-18,int(u0[0])-9));by=max(0,min(h-15,int(u0[1])-7));tile=Image.fromarray(rgb[by:by+15,bx:bx+18]).resize((370,280),Image.Resampling.NEAREST);im.paste(tile,(x+15,100))
   label="一体拘束対照" if r.get("locked_control") else "μ=%.1f"%r["mu_hair"];d.text((x+12,75),f"{label}　{q['phase']}",font=F(17),fill="#163e52")
   def xy(p):return (x+15+(p[0]-origin[0]-bx+.5)*370/18,100+(p[1]-origin[1]-by+.5)*280/15)
   for k,H in enumerate(P):
    c=colors[r["rings"][k]];points=[xy(z)for z in H]
    d.line(points,fill=c,width=1);p=points[-1];d.ellipse((p[0]-1,p[1]-1,p[0]+1,p[1]+1),fill=c)
   # side using actual individual 3D node coordinates, not interpolated bundle.
   cx=x+200;py=565;scale=20
   d.line([(x+14,py),(x+386,py)],fill="#755e37",width=2)
   for k,H in sorted(enumerate(P),key=lambda v:v[1][0,1]):
    c=colors[r["rings"][k]];points=[(cx+(z[0]-root[0])*scale,py-z[2]*scale)for z in H];d.line(points,fill=c,width=1)
    for p in points[1:]:d.ellipse((p[0]-1,p[1]-1,p[0]+1,p[1]+1),fill=c)
   # actual capsule-pair contact links between tip coordinates (link is a
   # relation marker, not a claim the tip itself is the contact location).
   for aa,bb in q["contact_pairs"][:4]:
    z1=P[aa,-1];z2=P[bb,-1];d.line([xy(z1),xy(z2)],fill="#28adab",width=1)
   d.text((x+12,579),f"接触毛ペア {cnt}　相対接線移動 {sl:.3f}px",font=F(15),fill="#173c51")
   d.text((x+12,603),f"反力 {q['normal_reaction_proxy']:.0f}  Z {q['root_height']:.2f}",font=F(15),fill="#555")
   d.text((x+12,627),f"残留貫通 {q['max_capsule_penetration']:.3f}px　長誤差 {q['max_segment_relative_error']:.1%}",font=F(14),fill="#a33c2d")
  d.text((10,676),"茶線=毛ごとの実節点、青緑線=接触毛ペア関係。反力は未校正のPBD補正量。",font=F(17),fill="#555")
  d.text((10,700),"一体拘束は毛間相対位置を固定した人工対照。物理最適化前の比較。",font=F(15),fill="#555")
  if qs[0]["phase"]=="pull" and idx>18 and save is None:save=im.copy()
  dt=.12 if idx==0 else max(.04,qs[0]["elapsed"]-objs[0]["frames"][idx-1]["elapsed"]);rep=max(1,round(dt*fps*1.6))
  for _ in range(rep):proc.stdin.write(im.tobytes());n+=1
 proc.stdin.close();assert proc.wait()==0
 for a,r in zip(A,objs):assert np.array_equal(a,mask_read(r["predicted"]))
 if still:(save or im).save(still)
 result=[]
 for r,z in zip(objs,S):
  pull=[q for q in z if q["phase"]=="pull"];result.append(dict(mu=r["mu_hair"],mean_pairs=float(np.mean([q["pair_count"]for q in pull])),mean_relative_slide=float(np.mean([q["mean_tangential_relative_displacement_px"]for q in pull])),max_relative_slide=max(q["max_tangential_relative_displacement_px"]for q in pull),max_pen=max(q["penetration"]for q in z),max_length_error=max(q["length_error"]for q in z),force_min=min(q["reaction"]for q in pull),force_max=max(q["reaction"]for q in pull),target=pull[0]["target"],pixels=int(mask_read(r["predicted"]).sum()),series=z))
 if summary:Path(summary).write_text(json.dumps(result,indent=2))
 print("raster exact",*[int(a.sum())for a in A],"frames",n,"seconds",n/fps)
 for r in result:print({k:v for k,v in r.items()if k!="series"})
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("zero");p.add_argument("finite");p.add_argument("high");p.add_argument("image");p.add_argument("video");p.add_argument("--still");p.add_argument("--summary");a=p.parse_args();replay([json.load(open(x))for x in (a.zero,a.finite,a.high)],a.image,a.video,a.still,a.summary)
