#!/usr/bin/env python3
"""Offline Japanese handwriting image -> ordered, estimated pen trajectories.

Stroke order dictionaries: KanjiVG, Ulrich Apel and contributors, CC BY-SA 3.0.
https://kanjivg.tagaini.net/ https://github.com/KanjiVG/kanjivg
The source handwriting image remains the user's; output uses dictionary priors.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, re, sys, urllib.request, zipfile
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy import ndimage as ndi, sparse
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import dijkstra
from PIL import Image, ImageDraw, ImageOps
from svgpathtools import parse_path

KVG_URL = 'https://github.com/KanjiVG/kanjivg/releases/download/r20260714/kanjivg-20260714-main.zip'
KVG_SHA = 'b5df6cd2bc249dd49b8041eb99e38ba9f8dc6b9ea57962a80084b4a315d1a7fc'
N = 64
PAD = 5
NS = '{http://www.w3.org/2000/svg}'
LICENSE = {'data':'KanjiVG r20260714','copyright':'Ulrich Apel and contributors','license':'CC BY-SA 3.0','url':'https://kanjivg.tagaini.net/','source':KVG_URL,'source_sha256':KVG_SHA}

def sha256(path):
    with open(path,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def download(path):
    path = Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if sha256(path)!=KVG_SHA: raise ValueError('existing KanjiVG ZIP checksum mismatch')
        return
    tmp=path.with_suffix('.part')
    try:
        with urllib.request.urlopen(KVG_URL,timeout=60) as src, tmp.open('wb') as dst:
            while chunk:=src.read(1024*1024): dst.write(chunk)
        if sha256(tmp)!=KVG_SHA: raise ValueError('KanjiVG checksum mismatch')
        tmp.replace(path)
    finally:
        if tmp.exists(): tmp.unlink()

def resample(p, step=1.0):
    p=np.asarray(p,float).reshape(-1,2)
    if len(p)<2:return p
    l=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    keep=np.r_[True,np.diff(l)>1e-8];p,l=p[keep],l[keep]
    if len(l)<2:return p
    s=np.linspace(0,l[-1],max(2,int(math.ceil(l[-1]/step))+1))
    return np.column_stack([np.interp(s,l,p[:,i]) for i in range(2)])

def parse_svg(raw):
    root=ET.fromstring(raw)
    strokes=[]
    for path in root.iter(NS+'path'):
        sid=path.get('id',''); m=re.search(r'-s(\d+)$',sid)
        if not m or not path.get('d'):continue
        p=parse_path(path.attrib['d']); v=[]
        for seg in p:
            # Sample each Bezier densely enough by control polygon length;
            # linear interpolation then makes approximately uniform arc length.
            b=[seg.start]+([getattr(seg,'control1'),getattr(seg,'control2')] if hasattr(seg,'control1') else ([seg.control] if hasattr(seg,'control') else []))+[seg.end]
            L=sum(abs(q-p) for p,q in zip(b,b[1:]))
            n=max(8,min(250,int(L/1.15)+1))
            v.extend([[z.real,z.imag] for z in (seg.point(t) for t in np.linspace(0,1,n))])
        if v:strokes.append((int(m.group(1)),resample(v,.85)))
    strokes.sort(key=lambda x:x[0])
    if not strokes or [i for i,_ in strokes]!=list(range(1,len(strokes)+1)):raise ValueError('invalid stroke numbering')
    return [p for _,p in strokes]

def coord_norm(points):
    points=np.asarray(points,float); lo=points.min(0); hi=points.max(0)
    factor=(N-1-2*PAD)/max(float((hi-lo).max()),1.)
    center=(hi+lo)/2
    return (points-center)*factor+(N-1)/2, center, factor

def norm_strokes(strokes):
    orig=np.vstack(strokes); _,c,f=coord_norm(orig)
    return [(p-c)*f+(N-1)/2 for p in strokes]

def raster(strokes):
    canvas=Image.new('L',(N,N)); d=ImageDraw.Draw(canvas)
    for p in strokes:
        coords=[tuple(x) for x in np.rint(p).astype(int)]
        if len(coords)>1:d.line(coords,fill=255,width=1)
        else:d.point(coords[0],fill=255)
    return np.asarray(canvas)>0

def feature(mask):
    # Gaussian soft centerline occupancy, 32 x 32, normalized L2.
    a=ndi.gaussian_filter(mask.astype(np.float32),1.7)[::2,::2].ravel()
    return a/max(float(np.linalg.norm(a)),1e-9)

def load_templates(path, chars=None):
    wanted=set(chars) if chars else None
    out={}
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            m=re.search(r'/([0-9a-f]{5,6})\.svg$',name)
            if not m:continue
            c=chr(int(m.group(1),16))
            if wanted is not None and c not in wanted:continue
            # Main Japanese set, plus kana and Japanese punctuation/numerals.
            if wanted is None and not (0x3000<=ord(c)<=0x30ff or 0x3400<=ord(c)<=0x9fff or '0'<=c<='9' or 0xf900<=ord(c)<=0xfaff):continue
            try: out[c]=parse_svg(z.read(name))
            except Exception as exc:print(f'skip {c} {name}: {exc}',file=sys.stderr)
    if not out:raise ValueError('no valid KanjiVG templates')
    return out

@dataclass
class TemplateIndex:
    chars: list
    features: np.ndarray
    masks: np.ndarray
    archive_sha: str
    @classmethod
    def build(cls,arc,index=None,charset=None):
        arc=Path(arc); digest=sha256(arc)
        if index and Path(index).exists():
            with np.load(index,allow_pickle=False) as z:
                if str(z['sha'].item())==digest and str(z['charset'].item())==(charset or '') and int(z['version'].item())==2:
                    return cls(z['chars'].tolist(),z['features'],np.unpackbits(z['masks'],axis=-1,count=N).astype(bool),digest)
        templates=load_templates(arc,charset)
        chars=list(templates);masks=np.array([raster(norm_strokes(templates[c])) for c in chars])
        features=np.array([feature(m) for m in masks],dtype=np.float32)
        if index:
            Path(index).parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(index,chars=np.asarray(chars),features=features,masks=np.packbits(masks,axis=-1),sha=digest,charset=charset or '',version=2)
        return cls(chars,features,masks,digest)

def otsu(gray):
    h=np.bincount(gray.ravel(),minlength=256).astype(float)
    q=np.cumsum(h); m=np.cumsum(h*np.arange(256)); t=m[-1]
    numer=(t*q-m*q[-1])**2
    s=np.divide(numer,q*(q[-1]-q),out=np.zeros(256),where=(q>0)&(q<q[-1]))
    return int(s.argmax())

def read_mask(path,threshold=None,invert=False,min_area=3,polarity='auto'):
    im=ImageOps.exif_transpose(Image.open(path)).convert('RGBA')
    bg=Image.new('RGBA',im.size,'white');bg.alpha_composite(im)
    gray=np.asarray(bg.convert('L'))
    # Detect background polarity at perimeter, explicit invert overrides.
    dark_bg=np.median(np.r_[gray[0],gray[-1],gray[:,0],gray[:,-1]])<128
    if polarity not in ('auto','dark-ink','light-ink'):raise ValueError('invalid input polarity')
    if polarity!='auto' and invert:raise ValueError('explicit polarity and invert cannot both be specified')
    flip=(dark_bg != bool(invert)) if polarity=='auto' else polarity=='light-ink'
    if flip:gray=255-gray
    t=otsu(gray) if threshold is None else int(threshold)
    mask=gray<=t
    labels,count=ndi.label(mask,structure=np.ones((3,3),int))
    sizes=np.bincount(labels.ravel());keep=sizes>=min_area;keep[0]=False
    mask=keep[labels]
    if mask.sum()==0:raise ValueError('no foreground ink')
    if mask.mean()>.7:raise ValueError('excess foreground; check polarity/threshold or crop')
    return bg.convert('RGB'),mask,t

def runs(v,max_gap=0):
    q=np.flatnonzero(v)
    if not q.size:return []
    return [(int(a[0]),int(a[-1]+1)) for a in np.split(q,np.where(np.diff(q)>max_gap+1)[0]+1)]

def bounding(mask,box):
    x0,y0,x1,y1=box;yy,xx=np.nonzero(mask[y0:y1,x0:x1])
    if not len(xx):return None
    return (x0+int(xx.min()),y0+int(yy.min()),x0+int(xx.max()+1),y0+int(yy.max()+1))

def segment(mask,orientation='horizontal',gap_ratio=.60,boxes=None,index=None):
    """Projection plus dictionary-scored dynamic grouping of disconnected components."""
    H,W=mask.shape
    if boxes is not None:
        out=[]
        for b in boxes:
            if len(b)!=4 or not all(isinstance(v,int) for v in b):raise ValueError('boxes use integer [x0,y0,x1,y1]')
            x0,y0,x1,y1=b
            if not(0<=x0<x1<=W and 0<=y0<y1<=H):raise ValueError('box outside image')
            t=bounding(mask,b)
            if t is None:raise ValueError('empty supplied box')
            out.append(t)
        return out
    a=mask if orientation=='horizontal' else mask.T
    # Merge thin white inter-component gaps across line axis relative to typical CC sizes.
    line_runs=runs(a.any(1),max_gap=max(2,round(0.012*min(a.shape))))
    if orientation=='vertical':line_runs=list(reversed(line_runs))
    out=[]
    for l0,l1 in line_runs:
        h=l1-l0; row=a[l0:l1]
        rr=runs(row.any(0),max_gap=max(1,round(h*.08)))
        def makebox(u,v):
            b=(u,l0,v,l1) if orientation=='horizontal' else (l0,u,l1,v)
            return bounding(mask,b)
        if index is None:
            out.extend(t for u,v in rr if (t:=makebox(u,v)) is not None)
            continue
        # Group adjacent pieces of multi-component kana/kanji. A small
        # per-character prior discourages over-splitting い/小 etc. A large
        # inter-piece gap or implausibly wide group is forbidden, not filled.
        n=len(rr); cost=np.full(n+1,np.inf);cost[0]=0.;previous={}
        for i in range(n):
            if not np.isfinite(cost[i]):continue
            for j in range(i,min(n,i+5)):
                if j>i and (rr[j][0]-rr[j-1][1]>h*gap_ratio or rr[j][1]-rr[i][0]>1.55*h):break
                box=makebox(rr[i][0],rr[j][1])
                if box is None:continue
                x0,y0,x1,y1=box; sk=thin(np.pad(mask[y0:y1,x0:x1],1))
                if not sk.any():continue
                yy,xx=np.nonzero(sk); pts=np.column_stack((xx,yy))
                cand,_,_=match_candidates(index,pts,top=2,shortlist=32)
                if not cand:continue
                # Uncertainty from recognition weights against both missed
                # character boundaries and spurious fragments.
                rate=cand[0]['score']+2.8
                if j>i:rate+=.25*sum((rr[k][0]-rr[k-1][1])/max(h,1) for k in range(i+1,j+1))
                if cost[i]+rate<cost[j+1]:
                    cost[j+1]=cost[i]+rate;previous[j+1]=(i,box)
        if n and n not in previous:raise ValueError('could not segment line; use --boxes')
        grouped=[];j=n
        while j:
            i,t=previous[j];grouped.append(t);j=i
        out.extend(reversed(grouped))
    return out

def thin(binary):
    # Zhang-Suen 8-connected skeleton, topology-aware two substeps.
    x=np.pad(np.asarray(binary,bool),1).astype(np.uint8)
    for _ in range(max(x.shape)*2):
        changed=False
        for phase in (0,1):
            p=x[1:-1,1:-1]
            n=[x[:-2,1:-1],x[:-2,2:],x[1:-1,2:],x[2:,2:],x[2:,1:-1],x[2:,:-2],x[1:-1,:-2],x[:-2,:-2]]
            B=sum(n);A=sum((n[i]==0)&(n[(i+1)%8]==1) for i in range(8))
            rule=(n[0]*n[2]*n[4]==0)&(n[2]*n[4]*n[6]==0) if phase==0 else (n[0]*n[2]*n[6]==0)&(n[0]*n[4]*n[6]==0)
            remove=(p==1)&(B>=2)&(B<=6)&(A==1)&rule
            if remove.any():p[remove]=0;changed=True
        if not changed:break
    return x[1:-1,1:-1].astype(bool)

SMALL_KANA=set("ぁぃぅぇぉっゃゅょゎゕゖァィゥェォッャュョヮヵヶ")
NORMAL_KANA=set("あいうえおつやゆよわかけアイウエオツヤユヨワカケ")

def match_candidates(index,points,top=6,shortlist=100,size_ratio=None):
    norm,center,factor=coord_norm(points)
    m=raster([norm[:1]])
    m[:]=False # raster unordered graph points, never connect as arbitrary polyline
    xy=np.clip(np.rint(norm).astype(int),0,N-1);m[xy[:,1],xy[:,0]]=True
    f=feature(m);coarse=index.features@f
    k=min(shortlist,len(coarse));best=np.argpartition(-coarse,k-1)[:k]
    dm=ndi.distance_transform_edt(~m)
    score=[]
    for i in best:
        t=index.masks[i];if_empty=t.sum()==0
        if if_empty:continue
        dt=ndi.distance_transform_edt(~t)
        forward=float(dm[t].mean());back=float(dt[m].mean())
        # Absolute discrepancy plus fraction of pixels > 4.5 px apart.
        cov=(float((dm[t]>4.5).mean())+float((dt[m]>4.5).mean()))/2
        s=(forward+back)/2+3.0*cov+2.0*(1-float(coarse[i]))
        c=index.chars[i];prior=0.
        if size_ratio is not None:
            if c in SMALL_KANA:prior=1.8*float(np.clip((size_ratio-.70)/.23,0,1))
            elif c in NORMAL_KANA:prior=1.8*float(np.clip((.74-size_ratio)/.23,0,1))
        score.append((s+prior,c,float(coarse[i]),forward,back,cov,prior))
    score.sort()
    return [{'char':c,'score':round(s,5),'coarse_similarity':round(co,5),'template_to_ink':round(a,5),'ink_to_template':round(b,5),'uncovered_fraction':round(v,5),'relative_size_prior_penalty':round(pr,5)} for s,c,co,a,b,v,pr in score[:top]],center,factor

def graph(skel):
    y,x=np.nonzero(skel); p=np.column_stack((x,y)).astype(float)
    index=np.full(skel.shape,-1,np.int32);index[y,x]=np.arange(len(x))
    h,w=skel.shape;rows=[];cols=[]
    for dy,dx in ((0,1),(1,0),(1,1),(1,-1)):
        yy=y+dy;xx=x+dx;ok=(yy>=0)&(yy<h)&(xx>=0)&(xx<w)
        ii=np.flatnonzero(ok);jj=index[yy[ok],xx[ok]]
        good=jj>=0
        # Remove corner-cut diagonals when an orthogonal skeleton route exists,
        # but retain a diagonal-only path.
        if dx and dy:
            good&=~(skel[y[ii],xx[ok]]|skel[yy[ok],x[ii]])
        aa=ii[good];bb=jj[good]
        rows.extend(np.r_[aa,bb]);cols.extend(np.r_[bb,aa])
    rows,cols=np.asarray(rows,dtype=int),np.asarray(cols,dtype=int)
    length=np.linalg.norm(p[rows]-p[cols],axis=1)
    degree=np.bincount(rows,minlength=len(p))
    return p,rows,cols,length,degree

def seg_dist(p,a,b):
    v=b-a;den=max(float(v@v),1e-10)
    u=np.clip(((p-a)@v)/den,0,1);return np.linalg.norm(p-a-u[:,None]*v,axis=1)

def reconstruct_stroke(guide,p,rows,cols,edge_len,degree,used,scale):
    """Template-guided multi-anchor graph routing. Missing links remain gaps."""
    n=len(p);spacing=max(3.5/scale,2.0);g=resample(guide,spacing)
    if len(g)==0:return [],0.
    tree=cKDTree(p);k=min(5,n);dist,idx=tree.query(g,k=k)
    idx=np.asarray(idx).reshape(len(g),k);dist=np.asarray(dist).reshape(len(g),k)
    # Optimize sequence of anchor correspondences. Joint positions and repeated
    # strokes are not assumed exclusive. Per-edge reuse is softly penalized.
    unary=(dist*scale)**2*.16 + (used[idx]>0)*(degree[idx]<3)*1.3
    costs=unary[0].copy();hist=[]
    midpoint=(p[rows]+p[cols])/2
    edge_reuse=((used[rows]>0)&(used[cols]>0)&(degree[rows]<3)&(degree[cols]<3)).astype(float)
    for i in range(1,len(g)):
        a,b=g[i-1:i+1];target=float(np.linalg.norm(b-a)*scale)
        deviation=seg_dist(midpoint,a,b)*scale
        weight=edge_len*scale*(1+.06*deviation**2+1.1*edge_reuse)
        mat=sparse.csr_matrix((weight,(rows,cols)),shape=(n,n))
        distances,pred=dijkstra(mat,directed=True,indices=idx[i-1],return_predecessors=True)
        # Dijkstra uses graph evidence; an impossible connection is explicit
        # pen-up gap, not synthesized ink.
        trans=distances[:,idx[i]]
        eu=np.linalg.norm(p[idx[i-1]][:,None]-p[idx[i]][None,:],axis=2)*scale
        finite=np.isfinite(trans)
        trans=np.where(finite,trans+0.65*np.abs(eu-target),25+3*eu)
        trans+=np.where((eu<.1)&(target>2),target*1.0,0)
        cand=costs[:,None]+trans+unary[i][None,:]
        best=cand.argmin(0);costs=cand[best,np.arange(k)]
        hist.append((best,pred,finite))
    j=int(np.argmin(costs));states=[j]
    for best,_,_ in reversed(hist):j=int(best[j]);states.append(j)
    states.reverse()
    route=[[int(idx[0,states[0]])]]
    for i,(best,pred,finite) in enumerate(hist,1):
        q=int(idx[i,states[i]]);prev=int(idx[i-1,states[i-1]])
        if not finite[states[i-1],states[i]]:
            if route[-1]:route.append([q])
            else:route[-1]=[q]
            continue
        v=q;seg=[v]
        while v!=prev and len(seg)<=n:
            v=int(pred[states[i-1],v])
            if v<0:break
            seg.append(v)
        if v==prev: route[-1].extend(seg[::-1][1:])
        else:route.append([q])
    # Deduplicate the exact consecutive skeleton node only; preserve revisits.
    clean=[]
    for frag in route:
        if not frag:continue
        a=[frag[0]]+[frag[i] for i in range(1,len(frag)) if frag[i]!=frag[i-1]]
        clean.append(np.array(a,dtype=int))
    return clean,float(costs.min()/max(1,len(g)))

def stroke_points(fragments,xy,edt,offset,scale_factor,p_ref,vmax,vmin_ratio=.12,start_time=0.0,junction_tree=None):
    # Pressure monotone with smoothed observed width, speed envelope by total
    # pen-down arc fraction. Explicit gaps (pen lift) get separate timestamps.
    xyz=[xy[f] for f in fragments]
    lengths=[np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))] for p in xyz]
    total=sum(l[-1] for l in lengths);cum=0.;time=start_time
    result=[]
    for j,(p,l) in enumerate(zip(xyz,lengths)):
        if j:time+=.08
        s=(cum+l)/max(total,1e-9)
        if total<1e-9:s=np.zeros_like(l)
        v=vmax*(vmin_ratio+(1-vmin_ratio)*np.sin(np.pi*np.clip(s,0,1))**1.2)
        # EDT radius at pixel centers is a discrete measure; preserve raw
        # diameter and use median filter to damp junction width spikes.
        raw=2*edt[p[:,1].astype(int),p[:,0].astype(int)]
        # At a junction, ink from another stroke inflates distance-transform
        # radius. Interpolate from the same path outside that neighborhood;
        # retain raw radius and explicitly mark the inferred width.
        near=np.zeros(len(p),bool)
        if junction_tree is not None:
            near=junction_tree.query(p)[0] <= raw*.65
        valid=~near
        used_width=raw.copy()
        if valid.any() and near.any():
            used_width[near]=np.interp(l[near],l[valid],raw[valid])
        width=ndi.median_filter(used_width,size=min(7,max(1,(len(raw)//2)*2+1)),mode='nearest')
        pressure=np.clip(width/max(p_ref,1e-6),.02,1.)
        if len(p)>1:
            dt=np.diff(l)/np.maximum((v[:-1]+v[1:])/2,1e-6)
            times=time+np.r_[0,np.cumsum(dt)]
        else:times=np.array([time])
        time=float(times[-1]);cum+=float(l[-1])
        result.append([{'x_px':round(float(a+offset[0]),4),'y_px':round(float(b+offset[1]),4),
                        'width_px_raw':round(float(w),4),'width_px':round(float(ws),4),'junction_proximate':bool(jn),'junction_width_interpolated':bool(jn and valid.any()),
                        'pressure_est':round(float(pr),5),'speed_px_s_est':round(float(sp),4),
                        'time_s_est':round(float(t),6),'stroke_fraction':round(float(s0),6)}
                       for (a,b),w,ws,pr,sp,t,s0,jn in zip(p,raw,width,pressure,v,times,s,near)])
    return result,time

def match_glyph(mask,box,arc,index,force_char=None,top=6,allow_unknown=False,vmax=140.,vmin_ratio=.12,p_ref=None,start_time=0.,size_ratio=None):
    x0,y0,x1,y1=box
    roi=np.pad(mask[y0:y1,x0:x1],1)
    sk=thin(roi)
    if not sk.any():raise ValueError('could not skeletonize glyph')
    p,rows,cols,elen,degree=graph(sk);edt=ndi.distance_transform_edt(roi)
    candidates,center,factor=match_candidates(index,p,top=top,size_ratio=size_ratio)
    if not candidates:raise ValueError('no template candidates')
    c=force_char or candidates[0]['char']
    raw=load_templates(arc,c)
    if c not in raw:raise ValueError(f'no KanjiVG template for {c}')
    strokes=norm_strokes(raw[c])
    used=np.zeros(len(p),int);ordered=[];time=start_time
    junction_tree=cKDTree(p[degree>=3]) if (degree>=3).any() else None
    for i,template in enumerate(strokes,1):
        guide=(template-(N-1)/2)/factor+center
        fragments,route_score=reconstruct_stroke(guide,p,rows,cols,elen,degree,used,factor)
        for f in fragments:used[np.unique(f)]+=1
        pts,time=stroke_points(fragments,p,edt,(x0-1,y0-1),factor,p_ref or max(1.,np.percentile(2*edt[sk],95)),vmax,vmin_ratio,time,junction_tree)
        # Quality measured from recovered routes relative to the reference.
        matched=np.vstack([p[f] for f in fragments]) if fragments else np.empty((0,2))
        residual=float(cKDTree(matched).query(guide)[0].mean()*factor) if len(matched) else float(N)
        gstatus='review_gap' if len(fragments)>1 else ('review_geometry' if residual>4.5 else 'provisional')
        ordered.append({'stroke_index':i,'fragments':pts,'gap_count':max(0,len(fragments)-1),'route_score':round(route_score,4),'template_residual_normalized_px':round(residual,4),'status':gstatus})
        time+=.08
    margin=candidates[1]['score']-candidates[0]['score'] if len(candidates)>1 else None
    coverage=float((used>0).mean())
    unsure=(candidates[0]['score']>6.0 or (margin is not None and margin<.18) or coverage<.70 or any(s['status']!='provisional' for s in ordered))
    if force_char: unsure=coverage<.70 or any(s['status']!='provisional' for s in ordered)
    return {'bbox_px':list(box),'character':c if force_char or allow_unknown or not unsure else None,
            'best_candidate':c,'forced_text_hint':bool(force_char),'recognition_status':'review' if unsure else 'provisional',
            'recognition_margin':None if margin is None else round(margin,5),'candidates':candidates,'skeleton_coverage':round(coverage,5),
            'relative_size_ratio':None if size_ratio is None else round(size_ratio,5),'skeleton_pixel_count':len(p),'skeleton_used_pixel_count':int((used>0).sum()),'strokes':ordered},time

def render_overlay(im,results,out):
    overlay=im.copy().convert('RGBA');d=ImageDraw.Draw(overlay)
    colors=['#ec3948','#157dcd','#159d71','#a34bbb','#f19513','#17a6aa']
    for g in results:
        d.rectangle(g['bbox_px'],outline='#999999',width=1)
        for s in g['strokes']:
            c=colors[(s['stroke_index']-1)%len(colors)]
            for frag in s['fragments']:
                if not frag:continue
                coords=[(p['x_px'],p['y_px']) for p in frag]
                if len(coords)>1:d.line(coords,fill=c,width=2)
                else:d.ellipse((coords[0][0]-1,coords[0][1]-1,coords[0][0]+1,coords[0][1]+1),fill=c)
                a,b=coords[0],coords[-1]
                d.ellipse((a[0]-3,a[1]-3,a[0]+3,a[1]+3),outline=c,fill='white',width=1)
                d.text((a[0]+3,a[1]-8),str(s['stroke_index']),fill=c)
                d.rectangle((b[0]-1,b[1]-1,b[0]+1,b[1]+1),fill=c)
    overlay.convert('RGB').save(out)

def output_files(im,doc,path):
    path=Path(path);path.mkdir(parents=True,exist_ok=True)
    (path/'strokes.json').write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    fields=['glyph_index','char','stroke_index','fragment_index','point_index','x_px','y_px','width_px_raw','width_px','junction_proximate','junction_width_interpolated','pressure_est','speed_px_s_est','time_s_est','stroke_fraction']
    with (path/'strokes.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for i,g in enumerate(doc['glyphs']):
            for s in g['strokes']:
                for j,frag in enumerate(s['fragments']):
                    for l,p in enumerate(frag):w.writerow(dict(glyph_index=i,char=g['character'] or g['best_candidate'],stroke_index=s['stroke_index'],fragment_index=j,point_index=l,**p))
    render_overlay(im,doc['glyphs'],path/'overlay.png')
    # Original image coordinate system, separate pen-down polylines.
    with (path/'strokes.svg').open('w',encoding='utf-8') as f:
        f.write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{im.width}" height="{im.height}" viewBox="0 0 {im.width} {im.height}">\n')
        f.write('<desc>Estimated stroke direction/order from KanjiVG CC BY-SA 3.0; positions from input skeleton.</desc>\n')
        for i,g in enumerate(doc['glyphs']):
            for s in g['strokes']:
                for j,frag in enumerate(s['fragments']):
                    if not frag:continue
                    vals=' '.join(f"{p['x_px']},{p['y_px']}" for p in frag)
                    f.write(f'<polyline id="g{i}s{s["stroke_index"]}f{j}" points="{vals}" fill="none" stroke="black" stroke-width="1.5" stroke-linejoin="round" stroke-linecap="round"/>\n')
        f.write('</svg>\n')

def run(args):
    arc=Path(args.kanjivg);index=TemplateIndex.build(arc,args.index,args.charset)
    im,mask,t=read_mask(args.image,args.threshold,args.invert,args.min_area)
    boxes=segment(mask,args.orientation,args.gap_ratio,json.loads(Path(args.boxes).read_text()) if args.boxes else None,index)
    hint=list(re.sub(r'\s+','',args.text_hint)) if args.text_hint else None
    if hint is not None and len(hint)!=len(boxes):raise ValueError(f'text hint {len(hint)} chars vs {len(boxes)} detected boxes; specify --boxes')
    # Scale pressure globally across all glyphs, not per stroke.
    widths=[]
    for x0,y0,x1,y1 in boxes:
        b=np.pad(mask[y0:y1,x0:x1],1);sk=thin(b)
        widths.extend((2*ndi.distance_transform_edt(b)[sk]).tolist())
    pressure_ref=float(np.percentile(widths,95)) if widths else 1.
    glyphs=[];time=0.
    typical=float(np.percentile([max(b[2]-b[0],b[3]-b[1]) for b in boxes],70)) if len(boxes)>=3 else None
    for i,b in enumerate(boxes):
        g,time=match_glyph(mask,b,arc,index,hint[i] if hint else None,top=args.top,allow_unknown=args.allow_unknown,vmax=args.vmax,vmin_ratio=args.vmin_ratio,p_ref=pressure_ref,start_time=time,size_ratio=(max(b[2]-b[0],b[3]-b[1])/typical if typical else None))
        glyphs.append(g);time+=.12
    doc={'schema_version':1,'input_size_px':[im.width,im.height],'orientation':args.orientation,'threshold':t,
         'dictionary':dict(LICENSE,source_sha256_actual=index.archive_sha),'dictionary_characters_indexed':len(index.chars),
         'coordinate_system':'image pixels, origin top left, x right, y down','pressure_is_estimated':True,'speed_and_time_are_synthetic':True,
         'relative_size_reference_px':typical,'pressure_reference_width_px_p95':round(pressure_ref,4),'speed_max_px_s':args.vmax,'speed_min_ratio':args.vmin_ratio,
         'text':''.join(g['character'] or '□' for g in glyphs),'glyphs':glyphs}
    output_files(im,doc,args.out)
    print(json.dumps({'text':doc['text'],'best_candidates':''.join(g['best_candidate'] for g in glyphs),'glyphs':len(glyphs),'strokes':sum(len(g['strokes']) for g in glyphs),'review':sum(g['recognition_status']=='review' for g in glyphs),'dictionary':len(index.chars)},ensure_ascii=False))
    return doc

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='cmd',required=True)
    d=sub.add_parser('download');d.add_argument('--kanjivg',default='kanjivg.zip')
    b=sub.add_parser('index');b.add_argument('--kanjivg',default='kanjivg.zip');b.add_argument('--index',default='kanjivg_index.npz');b.add_argument('--charset')
    r=sub.add_parser('run');r.add_argument('image');r.add_argument('--kanjivg',default='kanjivg.zip');r.add_argument('--index',default='kanjivg_index.npz');r.add_argument('--out',default='result');r.add_argument('--orientation',choices=['horizontal','vertical'],default='horizontal');r.add_argument('--gap-ratio',type=float,default=.60);r.add_argument('--boxes',help='JSON ordered bounding boxes [x0,y0,x1,y1], exclusive end');r.add_argument('--charset',help='optional candidate character whitelist');r.add_argument('--text-hint',help='optional known text for recovering strokes, not automatic OCR');r.add_argument('--top',type=int,default=6);r.add_argument('--allow-unknown',action='store_true',help='emit best candidate even when review flagged');r.add_argument('--threshold',type=int);r.add_argument('--invert',action='store_true');r.add_argument('--min-area',type=int,default=3);r.add_argument('--vmax',type=float,default=140.);r.add_argument('--vmin-ratio',type=float,default=.12)
    a=p.parse_args()
    if a.cmd=='download':download(a.kanjivg);print(sha256(a.kanjivg))
    elif a.cmd=='index':i=TemplateIndex.build(a.kanjivg,a.index,a.charset);print(f'indexed {len(i.chars)} templates')
    else:
        if a.vmax<=0 or not 0<a.vmin_ratio<1 or not 0<=a.gap_ratio<=1 or a.top<2 or a.min_area<1 or (a.threshold is not None and not 0<=a.threshold<=255):p.error('invalid run parameters')
        run(a)
if __name__=='__main__':main()
