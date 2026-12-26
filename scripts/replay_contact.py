#!/usr/bin/env python3
"""Render actual HandStroke contact-review JSON, with no new trajectories.

Usage: PYTHONPATH=src python scripts/replay_contact.py result.json source.png output.mp4
Supports fixed-label records, contact review itself, and normal CLI glyphs.
The playback controls are only presentation timing, not historical time.
Requires ffmpeg and Pillow, numpy (existing HandStroke dependencies).
"""
import argparse,base64,json,math,subprocess,shutil
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from handstroke.brush_entry import _stamp


def mask_from_evidence(e):
    h,w=e["mask_shape_px"]
    return np.unpackbits(np.frombuffer(base64.b64decode(e["mask_packbits_base64"]),dtype=np.uint8))[:h*w].reshape(h,w).astype(bool)


def get_contact(r,index=0):
    if "glyphs" in r:return r["glyphs"][index]["contact_review"]
    return r.get("contact",r.get("contact_review",r))


def states(model):
    for stroke in model["strokes"]:
        n=stroke["stroke_index"];fs=stroke.get("fragments",[])
        if not fs:yield n,None,"missing",None
        for j,f in enumerate(fs):
            if not f.get("simulated",False):
                yield n,j,"missing",None;continue
            if j>0:yield n,j,"gap",None
            for q in f.get("simulated_entry_frames",[]):yield n,j,"entry",q
            for q in f.get("points",[]):yield n,j,"matched",q
            for q in f.get("simulated_terminal_frames",[]):yield n,j,"terminal",q
            yield n,j,"fragment_end",None


def raster_check(contact,model):
    m=mask_from_evidence(contact["source"]);pred=np.zeros_like(m);origin=np.array(contact["origin_px"])
    for _,_,_,q in states(model):
        if q is not None:_stamp(pred,q,model["model"],origin)
    expected=mask_from_evidence(model["predicted_footprint"])
    return pred,{"shape":list(m.shape),"replayed_pixels":int(pred.sum()),"stored_pixels":int(expected.sum()),"xor_pixels":int((pred^expected).sum()),"exact":bool(np.array_equal(pred,expected))}


def font_path():
    candidates=["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    return next((x for x in candidates if Path(x).exists()),None)


def phase_text(kind,q):
    labels={"hover_lowering":"始筆：紙へ降ろす（非接触）","first_contact":"始筆：初接触",
    "press_in":"始筆：押し込み","pressed_transition":"始筆：斜めのしずく",
    "horizontal_pull":"横引き：毛先の遅れ","end_prepare_upper_left":"終筆：左上へ整える",
    "end_small_diagonal_press":"終筆：小さい斜め押し","reverse_light_contact":"離筆：逆方向の弱接触",
    "reverse_lift":"離筆：逆方向・紙から離す","turn_press":"折れ：押圧候補","pull":"運筆",
    "initial_press":"始筆：押圧候補","stop_repress":"止め：再押圧候補",
    "sweep_release":"払い：抜き","flick_candidate":"はね候補","observed_width":"運筆：観測幅"}
    if q is None:return {"gap":"同じ画内の欠墨：接触不明（線を補わない）","fragment_end":"画・断片終了","missing":"対応画なし：推測で描かない"}.get(kind,kind)
    return labels.get(q.get("gesture_phase",q.get("phase_candidate")),q.get("gesture_phase",q.get("phase_candidate","運筆")))


def make_frames(contact,model,source,fps,view_scale=1):
    m=mask_from_evidence(contact["source"]);h,w=m.shape;origin=np.asarray(contact["origin_px"])
    if source.size!=(w,h):
        x,y=map(int,origin)
        if x<0 or y<0 or x+w>source.width or y+h>source.height:raise ValueError("source frame does not cover contact mask")
        source=source.crop((x,y,x+w,y+h))
    source=source.convert("L")
    # True source intensity shown lightly, not a new drawing.
    gray=np.asarray(source)
    bg=np.repeat((180+gray.astype(float)*.294).astype(np.uint8)[...,None],3,axis=2)
    accumulated=np.zeros((h,w),bool)
    font=font_path();F=lambda n:ImageFont.truetype(font,n) if font else ImageFont.load_default()
    W,H=960,560
    s=min(420/w,380/h);ow,oh=max(1,round(w*s)),max(1,round(h*s));sx=ow/w;sy=oh/h
    X0=20+(420-ow)//2;Y0=90+(380-oh)//2
    src_pil=Image.fromarray(bg)
    idx=0;current=None;phase_counter=0
    def render(number,j,kind,q):
        stamp=np.zeros_like(m)
        if q is not None:
            _stamp(stamp,q,model["model"],origin)
            accumulated[:]|=stamp
        a=bg.copy();a[accumulated]=[26,28,31]
        # Red tint marks the current *actual stamped* footprint, not invented.
        if q is not None and stamp.any():a[stamp]=[187,49,41]
        whole=Image.fromarray(a).resize((ow,oh),Image.Resampling.NEAREST)
        out=Image.new("RGB",(W,H),"white");d=ImageDraw.Draw(out)
        d.text((20,9),f"{contact.get('character','?')}  第{number}画　辞書にマッチした推定動作",font=F(25),fill="#18384f")
        d.text((20,43),phase_text(kind,q),font=F(22),fill="#a62e2e")
        d.text((28,70),"全体：薄灰=原筆、黒=累積予測墨、赤=現在の接触",font=F(16),fill="#333")
        out.paste(whole,(X0,Y0))
        zp=np.array(q["footprint_center_px"])-origin if q is not None else None
        if zp is None:
            cx,cy=(w-1)/2,(h-1)/2;r=max(w,h)/2
        else:
            cx,cy=zp;r=max(6,3.3*float(q["footprint_radius_px"]),2*float(q["footprint_tail_px"]))
        # Zoom around observed/virtual center from JSON only. Crop is an aid.
        rr=max(r,5);bx,by=math.floor(cx-rr),math.floor(cy-rr);bX,bY=math.ceil(cx+rr),math.ceil(cy+rr)
        zoom=Image.fromarray(a).crop((bx,by,bX,bY)).resize((390,390),Image.Resampling.NEAREST)
        # Outside image is paper/white rather than black padded artifact.
        pad=Image.new('RGB',(bX-bx,bY-by),'white');pad.paste(Image.fromarray(a).crop((max(0,bx),max(0,by),min(w,bX),min(h,bY))),(max(0,-bx),max(0,-by)))
        zoom=pad.resize((390,390),Image.Resampling.NEAREST)
        zz=(548,84);out.paste(zoom,zz);d.rectangle((548,84,938,474),outline="#9ba8ab",width=2)
        d.text((548,58),"接触拡大：赤=しずく輪郭",font=F(16),fill="#333")
        if q is not None:
            def xy(p,zoom=True):
                t=np.asarray(p)-origin
                if zoom:return (zz[0]+(t[0]-bx)*390/(bX-bx),zz[1]+(t[1]-by)*390/(bY-by))
                return (X0+t[0]*sx,Y0+t[1]*sy)
            def point(p,color,label,dx=8,dy=-15):
                x,y=xy(p)
                if zz[0]<=x<=zz[0]+390 and zz[1]<=y<=zz[1]+390:
                    d.ellipse((x-5,y-5,x+5,y+5),fill=color,outline="white",width=1)
            root=q.get("root_position_proxy_px");tip=q.get("bristle_tip_motion_proxy_px");center=q.get("footprint_center_px")
            if root is not None and tip is not None:
                d.line([xy(root),xy(tip)],fill="#22a4ad",width=3)
                point(root,"#067ba4","根元",9,-20);point(tip,"#14904d","毛先",9,7)
            else:point(center,"#923ca9","接触中心",8,-18)
            # For a lift, actual stamp is empty; orientation line still shows contact hypothesis.
            a0=float(q.get("footprint_orientation_rad",0));u=np.array([math.cos(a0),math.sin(a0)])
            c=np.asarray(center);p0=c-u*float(q["footprint_tail_px"]);p1=c+u*float(q["footprint_front_px"])
            d.line([xy(p0),xy(p1)],fill="#db8a14",width=2)
            point(p0,"#c27c06","しずく尾",7,7)
            # Continuous contour from the same stored footprint parameters
            # and exact stamp equations; pixel stamp remains the evidence.
            f=float(q['footprint_front_px']);b=float(q['footprint_tail_px']);rad=float(q['footprint_radius_px'])
            if f>0 and b>0 and rad>0:
                t=np.linspace(-b,f,80)
                if model["model"] in ("edt","ellipse"):
                    widths=rad*np.sqrt(np.maximum(0,1-(t/f)**2))
                else:
                    widths=rad*np.where(t>=0,np.sqrt(np.maximum(0,1-(t/f)**2)),np.maximum(0,1+t/b))
                ortho=np.array([-u[1],u[0]])
                upper=[xy(c+v*u+rw*ortho)for v,rw in zip(t,widths)]
                lower=[xy(c+v*u-rw*ortho)for v,rw in zip(t[::-1],widths[::-1])]
                d.line(upper+lower+[upper[0]], fill="#e34234",width=3)
            if root is not None and tip is not None:
                d.text((550,476),"●根元",font=F(16),fill="#067ba4")
                d.text((640,476),"●毛先",font=F(16),fill="#14904d")
            else:d.text((550,476),"●接触中心",font=F(16),fill="#923ca9")
            d.text((730,476),"●しずく尾",font=F(16),fill="#c27c06")
            if q.get("position_px") is not None:
                xx,yy=xy(q["position_px"],False);d.ellipse((xx-4,yy-4,xx+4,yy+4),outline="#c4302c",width=2)
            speed=q.get("relative_root_speed_prior",q.get("relative_speed_playback_prior"))
            load=q.get("relative_contact_load_proxy",q.get("relative_load_proxy"))
            z=q.get("relative_z_height_prior",q.get("relative_z_lowering_prior"))
            fmt=lambda v:"未推定"if v is None else f"{float(v):.2f}"
            d.text((23,476),f"相対荷重 {fmt(load)} ／相対速度 {fmt(speed)} ／高さ {fmt(z)}",font=F(17),fill="#173c55")
        d.text((22,510),"再生用の推定動作。歴史的な筆順・筆圧・速度・筆軸角は実測なし。",font=F(18),fill="#555")
        d.text((22,535),"欠墨・未割当は補わない。根元/毛先の表示は推定値が出力された画のみ。",font=F(15),fill="#555")
        return out
    for number,j,kind,q in states(model):
        frame=render(number,j,kind,q);rep=4 if kind in ("entry","terminal") else 5 if q is None else 1
        for _ in range(rep):yield frame
        current=(number,j,kind,q);idx+=rep
    if current:
        # Final source+accumulated mask, no highlighted imaginary point.
        f=render(current[0],current[1],"fragment_end",None)
        for _ in range(fps):yield f


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("json_file",type=Path);p.add_argument("source_image",type=Path);p.add_argument("output",type=Path)
    p.add_argument("--glyph-index",type=int,default=0);p.add_argument("--model",default="lag");p.add_argument("--fps",type=int,default=24)
    p.add_argument("--report",type=Path)
    a=p.parse_args();assert a.fps>0
    c=get_contact(json.loads(a.json_file.read_text()),a.glyph_index)
    model=next((m for m in c.get("models",[])if m["model"]==a.model),None)
    if model is None:raise ValueError("requested contact model unavailable")
    _,report=raster_check(c,model)
    source=Image.open(a.source_image);a.output.parent.mkdir(parents=True,exist_ok=True)
    if not shutil.which("ffmpeg"):raise RuntimeError("ffmpeg required")
    proc=subprocess.Popen(["ffmpeg","-hide_banner","-loglevel","error","-y","-f","rawvideo","-vcodec","rawvideo","-pix_fmt","rgb24","-s","960x560","-r",str(a.fps),"-i","-","-an","-c:v","libx264","-pix_fmt","yuv420p","-movflags","+faststart",str(a.output)],stdin=subprocess.PIPE)
    n=0
    try:
        for frame in make_frames(c,model,source,a.fps):
            proc.stdin.write(frame.tobytes());n+=1
    finally:
        proc.stdin.close()
    if proc.wait():raise RuntimeError("ffmpeg failed")
    report.update(character=c.get("character"),model=a.model,frames=n,fps=a.fps,duration_seconds=n/a.fps,source=str(a.source_image.name),json=str(a.json_file.name),historical_time_observed=False,rendered_from_json=True)
    if a.report:a.report.write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps(report,ensure_ascii=False))

if __name__=="__main__":main()
