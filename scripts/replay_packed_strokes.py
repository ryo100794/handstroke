"""Replay multiple actual independent-hair stroke simulations in elapsed model time."""
import argparse,json,subprocess
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from handstroke.discrete_hairs import deposit
from handstroke.brush_physics import mask_read
F=lambda n:ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',n)
COL=['#d49a45','#b97135','#94522d','#72402d','#473128']
def make(base,out,still):
 cases=json.load(open(base/'evidence/frozen-cases.json'))['selection'];data=[]
 for c in cases:
    r=json.load(open(base/'evidence'/f"{c['id']}-packed.json"));prior=json.load(open(base/'evidence'/f"{c['id']}-prior.json"));src=mask_read(r['source']);origin=np.array(r['origin_px']);i=0;acc=np.zeros_like(src);frames=[]
    for q in r['frames']:
     p=np.asarray(q['positions']);ink=deposit(src.shape,p,r['radius_px'],origin);acc|=ink;frames.append((q,p,ink,acc.copy()))
    assert np.array_equal(acc,mask_read(r['predicted']))
    data.append((c,r,prior,src,origin,frames))
 side_scale=min(14.,130./max(float(z[1][:,:,2].max()) for v in data for z in v[-1]));fps=12;duration=max(z[-1][-1][0]['elapsed']for z in data);slow=1.6;N=int(np.ceil(duration*fps*slow))+12
 proc=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x960','-r',str(fps),'-i','-','-an','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(out)],stdin=subprocess.PIPE)
 saved=False
 for i in range(N):
  t=i/(fps*slow);im=Image.new('RGB',(1280,960),'white');d=ImageDraw.Draw(im)
  for j,(c,r,prior,src,origin,fs)in enumerate(data):
   x=(j%2)*640;y=(j//2)*480;idx=np.searchsorted([f[0]['elapsed']for f in fs],t,side='right')-1
   idx=max(0,min(len(fs)-1,idx));q,P,ink,acc=fs[idx];state='終了' if t>fs[-1][0]['elapsed']else q['phase'];root=np.array(q['root_px']);h,w=src.shape
   d.text((x+12,y+7),f"{prior['character']} 第{c['stroke']}画  {state}  t={q['elapsed']:.2f}",font=F(20),fill='#173c51')
   rgb=np.full((h,w,3),248,np.uint8);rgb[src]=[185,185,185];rgb[acc&src]=[35,90,135];rgb[acc&~src]=[222,93,46];rgb[ink]=[185,42,37]
   # fixed whole glyph inset + moving zoom, all in observed pixel coordinates
   whole=Image.fromarray(rgb).resize((130,130),Image.Resampling.NEAREST);im.paste(whole,(x+490,y+50));op=root-origin;bx=max(0,min(w-22,int(op[0])-11));by=max(0,min(h-19,int(op[1])-9));tile=Image.fromarray(rgb[by:by+19,bx:bx+22]).resize((460,220),Image.Resampling.NEAREST);im.paste(tile,(x+12,y+42))
   def pp(z):return (x+12+(z[0]-origin[0]-bx+.5)*460/22,y+42+(z[1]-origin[1]-by+.5)*220/19)
   for k,H in enumerate(P):
    co=COL[r['rings'][k]];d.line([pp(z)for z in H],fill=co,width=1)
   scale=side_scale;cx=x+230;py=y+405;d.line([(x+12,py),(x+472,py)],fill='#755e37',width=2)
   for k,H in enumerate(P):
    co=COL[r['rings'][k]];pts=[(cx+(z[0]-root[0])*scale,py-z[2]*scale)for z in H];d.line(pts,fill=co,width=1)
    for a,b in pts[1:]:d.ellipse((a-1,b-1,a+1,b+1),fill=co)
   tar=q['target_reaction_proxy'];rat=q['normal_reaction_proxy']/tar if tar else float('nan')
   d.text((x+485,y+190),f"荷重比 {rat:.2f}",font=F(15),fill='#173c51')
   d.text((x+485,y+214),f"Z {q['root_height']:.2f}",font=F(15),fill='#173c51')
   d.text((x+485,y+238),f"貫通 {q['max_capsule_penetration']:.4f}",font=F(14),fill='#a33c2d')
   d.text((x+485,y+262),f"長誤差 {q['max_segment_relative_error']:.3%}",font=F(14),fill='#a33c2d')
   d.text((x+12,y+421),"灰=元墨 青=一致 橙=余分 赤=瞬間接触 | 独立毛モデル、未校正",font=F(16),fill='#555')
   if 'ambiguous' in prior['strokes'][0]['fragments'][0]['entry_geometry']['status']:
    d.text((x+12,y+449),"始筆方向が曖昧、正しい運筆と断定しない",font=F(16),fill='#a33c2d')
   else:d.text((x+12,y+449),"同じ設定・辞書対応経路。実時間・実荷重ではない。",font=F(16),fill='#555')
  if still and not saved and t>duration*.45:im.save(still);saved=True
  proc.stdin.write(im.tobytes())
 proc.stdin.close();assert proc.wait()==0
 print('all 4 cumulative masks exact',N,'frames',N/fps,'sec')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('output',type=Path);p.add_argument('--still',type=Path);a=p.parse_args();make(a.directory,a.output,a.still)
