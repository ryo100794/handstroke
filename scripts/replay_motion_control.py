"""Replay the actual exported control JSON; no trajectory recomputation."""
import argparse,json,math,subprocess
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from handstroke.brush_physics import mask_read

def render(q,output,figure=None,fps=12,playback_factor=1.):
    src=mask_read(q['source']);acc=np.zeros_like(src);o=np.asarray(q['origin_px'])
    frames=q['frames'];font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc';F=lambda s:ImageFont.truetype(font,s)
    w,h=1120,720
    proc=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}','-r',str(fps),'-i','-','-c:v','libx264','-pix_fmt','yuv420p','-crf','22',str(output)],stdin=subprocess.PIPE)
    s=390/max(src.shape); x0=42;y0=125
    cmap=lambda pos:(x0+(pos[0]-o[0]+.5)*s,y0+(pos[1]-o[1]+.5)*s)
    marked=[]
    for j,f in enumerate(frames):
        m=mask_read(f['predicted_ink']);acc|=m
        canvas=Image.new('RGB',(w,h),'#f7f8fa');d=ImageDraw.Draw(canvas)
        d.text((25,15),f"HandStroke 制御時系列 / {q['character']} / "+('毛筆'if q['tool']=='brush' else 'ペン'),font=F(29),fill='#142047')
        d.text((25,55),"辞書順の固定ラベルレビュー・相対値（実筆の測定値ではありません）",font=F(19),fill='#4c5772')
        d.text((42,93),"上面：灰＝原墨、黒＝再現、橙＝現在の接触",font=F(18),fill='#192a4d')
        a=np.full((*src.shape,3),255,np.uint8);a[src]=[194,194,194];a[acc]=[30,39,60];a[m]=[211,130,38]
        im=Image.fromarray(a).resize((round(src.shape[1]*s),round(src.shape[0]*s)),Image.Resampling.NEAREST);canvas.paste(im,(x0,y0))
        root=np.array(f['root_xyz_px']);rx,ry=cmap(root[:2]);d.ellipse((rx-5,ry-5,rx+5,ry+5),fill='#df214a')
        for hair in f['hairs'][::max(1,len(f['hairs'])//17)]:
            a0=cmap(hair['tip_xyz_px'][:2]);a1=cmap(hair['anchor_xy']);d.line([a0,a1],fill='#4877bd',width=1)
        d.text((470,93),("側面：紙面・軸・毛先曲げ（XY速度方向投影）"if q["tool"]=="brush"else"側面：ペン軸と先端、紙面接触"),font=F(18),fill='#192a4d')
        u=np.asarray(f['velocity_xyz_px_per_t'][:2]);u=u/max(np.linalg.norm(u),1e-9) if np.linalg.norm(u)>.01 else np.array([1.,0.])
        cx=785;paper=400;zmax=max(1.,root[2],max((x['free_length_px'] for x in f['hairs']),default=1.))
        sc=min(22.,255/(zmax+2))
        d.line((500,paper,1080,paper),fill='#a2a2a2',width=2)
        def side(p):return(cx+float((np.array(p[:2])-root[:2])@u)*sc,paper-float(p[2])*sc)
        r=side(root);d.line((r[0],r[1],r[0],max(115,r[1]-95)),fill='#264b78',width=11)
        if q["tool"]=="pen" and f.get("pen_tip_xyz_px") is not None:
            tip=side(f["pen_tip_xyz_px"]);d.line((r[0],r[1],tip[0],tip[1]),fill="#284d76",width=5);d.ellipse((tip[0]-3,tip[1]-3,tip[0]+3,tip[1]+3),fill="#db8a31"if f["paper_contact"]else"#5576a4")
        for hair in f['hairs']:
            p=[side(x)for x in hair['curve_xyz']]
            if len(p)>1:d.line(p,fill='#314d83' if hair['normal_load']>0 else '#90a1be',width=1)
            tip=side(hair['tip_xyz_px'])
            if hair['normal_load']>0:d.ellipse((tip[0]-1.5,tip[1]-1.5,tip[0]+1.5,tip[1]+1.5),fill='#db8a31')
        ctl=f['normal_axis'];d.text((472,421),f"画 {f['stroke_index']} / {f['fragment_index']}   {f['phase']}",font=F(19),fill='#182d52')
        d.text((472,454),f"制御モード：{ctl['mode']}   Z実現 {ctl['z_actual_px']:.3f} px",font=F(20),fill='#235b74')
        d.text((472,488),f"荷重 {ctl['load_actual']:.3f} relative    {'接触毛' if q['tool']=='brush' else '接触'} {f['contact_count']}",font=F(20),fill='#235b74')
        d.text((472,521),f"Z指令 {ctl['z_command_px'] if ctl['z_command_px'] is not None else '—'}   荷重指令 {str(round(ctl['normal_load_command'],3)) if ctl['normal_load_command'] is not None else '—'}",font=F(17),fill='#34435b')
        d.text((472,553),f"残差 {ctl['load_residual'] if ctl['load_residual'] is not None else '—'} / 飽和 {ctl['saturated']}",font=F(16),fill='#34435b')
        d.text((42,550),f"時刻 {f['time_sim']:.2f}（相対時間）  yaw {math.degrees(f['yaw_rad']):.1f}°",font=F(18),fill='#34435b')
        d.text((42,585),f"速度 XY {np.linalg.norm(f['velocity_xyz_px_per_t'][:2]):.2f} px/t",font=F(18),fill='#34435b')
        d.text((42,635),"原墨・辞書画IDを不変に保全。接触予測≠実際の発色、かすれ・欠墨は未観測。",font=F(19),fill='#172b4d')
        d.text((42,668),("毛束は軽量弾性・摩擦モデル。毛間非貫通や実物性は未校正。機器出力は禁止。"if q["tool"]=="brush"else"ペン先は幅推定から描画。実圧・機械制約は未校正。機器出力は禁止。"),font=F(17),fill='#43516b')
        for _ in range(max(1,round(f['dt']*fps/playback_factor))):proc.stdin.write(canvas.tobytes())
        if f['phase'] in ('diagonal_compression','pull','corner_diagonal_press','end_diagonal_press','sweep_release','vertical_lift') and (not marked or marked[-1][0]!=f['phase']):
            marked.append((f['phase'],canvas.copy()))
    proc.stdin.close();assert proc.wait()==0
    if figure:canvas.save(figure)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('input',type=Path);p.add_argument('output',type=Path);p.add_argument('--figure',type=Path);p.add_argument('--playback-factor',type=float,default=2.0);a=p.parse_args()
    render(json.loads(a.input.read_text()),a.output,a.figure,playback_factor=a.playback_factor)
if __name__=='__main__':main()
