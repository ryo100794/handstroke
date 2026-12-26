"""Plot actual controller result (commands and realized values)."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
def main():
 p=argparse.ArgumentParser();p.add_argument("input",type=Path);p.add_argument("output",type=Path);p.add_argument("--stroke",type=int,default=5);a=p.parse_args()
 q=json.loads(a.input.read_text());f=[z for z in q['frames']if z['stroke_index']==a.stroke and z['phase']!='air_transfer_review']
 t=np.array([x['time_sim'] for x in f]);x=(t-t[0])/max(t[-1]-t[0],1e-9);P=Image.new('RGB',(1300,850),'#fafafa');d=ImageDraw.Draw(P);font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc';F=lambda n:ImageFont.truetype(font,n)
 d.text((25,12),f'制御データ：{q["character"]} 第{a.stroke}画（{q["tool"]}）',font=F(30),fill='#172b4d')
 d.text((25,54),'青帯=荷重指令でZを逆解。白帯=Z指令で荷重はモデル出力。相対値のみ。',font=F(20),fill='#172b4d')
 tracks=[('根元Z [px]',[z['normal_axis']['z_actual_px']for z in f],[z['normal_axis']['z_command_px']for z in f]),('法線荷重 [relative]',[z['normal_axis']['load_actual']for z in f],[z['normal_axis']['normal_load_command']for z in f]),('根元XY速度 [px/t]',[np.linalg.norm(z['velocity_xyz_px_per_t'][:2])for z in f],None),('軸yaw [degrees]',[np.degrees(z['yaw_rad'])for z in f],None)]
 l,r=240,1245
 for i,(label,v,cmd) in enumerate(tracks):
  y=115+i*158;b=y+132;hi=max(v+[.001]);lo=min(v+[0]);sy=lambda j:b-(float(j)-lo)/max(hi-lo,1e-9)*(b-y)
  d.rectangle((l,y,r,b),outline='#bec4cd',fill='#fff')
  for j,z in enumerate(f):
   if z['normal_axis']['mode']=='load':
    z0=l+(r-l)*x[max(j-1,0)];z1=l+(r-l)*x[min(j+1,len(f)-1)]
    d.rectangle((z0,y,z1,b),fill='#e0edf8')
  d.line([(l+(r-l)*k,sy(j))for k,j in zip(x,v)],fill='#173d87',width=3)
  if cmd is not None:
   for j,(a0,a1)in enumerate(zip(cmd[:-1],cmd[1:])):
    if a0 is not None and a1 is not None:d.line([(l+(r-l)*x[j],sy(a0)),(l+(r-l)*x[j+1],sy(a1))],fill='#e48436',width=2)
  d.text((20,y+12),label,font=F(18),fill='#172b4d');d.text((20,y+48),f'{lo:.2f} ～ {hi:.2f}',font=F(17),fill='#34435b')
  # phase boundaries from actual frames
  for j,z in enumerate(f):
   if j and z['phase']!=f[j-1]['phase']:d.line((l+x[j]*(r-l),y,l+x[j]*(r-l),b),fill='#8a8a8a',width=1)
 d.text((l,766),f'{t[0]:.2f} t',font=F(18),fill='#172b4d');d.text((r-140,766),f'{t[-1]:.2f} t',font=F(18),fill='#172b4d')
 d.text((25,810),'実線＝実現値、橙線＝有効指令。画ID・原墨は保持。実機安全制約・物性校正は未完。',font=F(18),fill='#172b4d');P.save(a.output)
if __name__=='__main__':main()
