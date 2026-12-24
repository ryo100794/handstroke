#!/usr/bin/env python3
"""Test fixed Hand Stroke model on scanned paper and native-pen video frames.
No recognition score tuning, no labels used before inference, no synthetic glyph
rendering. Multi-character line test arranges real image crops; it is not a scan
of original contiguous handwriting. Real stroke order/force not known for scans.
"""
import argparse,csv,hashlib,io,json,os,re,subprocess,tempfile,time,zipfile
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
from scipy import ndimage as ndi
from handstroke.jpstroke import otsu,read_mask,segment
from handstroke.vector_match import Index
from handstroke.combined_compare import CombinedIndex
from handstroke.retrace_hypotheses import RetraceIndex,RetraceGraph,order_trajectory
from handstroke.stroke import walk_rank,dict_paths
ROMAJI="A I U E O KA KI KU KE KO SA SHI SU SE SO TA CHI TSU TE TO NA NI NU NE NO HA HI FU HE HO MA MI MU ME MO YA YU YO RA RI RU RE RO WA WO N BA DA JI PI".split()
KANA=list("あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをんばだじぴ")
MAP=dict(zip(ROMAJI,KANA))
assert len(MAP)==50
SRC={
 'paper':dict(commit='69241aed267dda1767fedc9e952f928a60c23815',url='https://github.com/inoueMashuu/hiragana-dataset',sha='de241da5277e17a3e918db90c7fb27ddbf5ca0d94baf1a3c5c571ad45ad6cb49'),
 'tablet':dict(commit='e1e24d39fc43e839948a8c7e99743b0994dedad5',url='https://github.com/kanjialive/kanji-data-media',sha='76fbc3abfb80d88498fbd23e5d19d2d027e2c47b2be1fe3ab554d62cb2fc1fee',csv_sha='7b463876a0837bfb1f754a4e1bec43617b62f92b9839bbdf060d6ad0d8dbaf65')
}
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def normalized(im):
    gray=np.asarray(im.convert('L'))
    if np.median(np.r_[gray[0],gray[-1],gray[:,0],gray[:,-1]])<128:gray=255-gray
    mask=gray<=otsu(gray)
    lbl,n=ndi.label(mask,structure=np.ones((3,3),int));sz=np.bincount(lbl.ravel());keep=sz>=3;keep[0]=False;mask=keep[lbl]
    if not mask.any() or mask.mean()>.7:raise ValueError('ink invalid')
    yy,xx=np.where(mask);box=(int(xx.min()),int(yy.min()),int(xx.max())+1,int(yy.max())+1)
    # Only crop/normalise real ink. Black-on-white retained, not rendered paths.
    g=Image.fromarray(gray).crop(box);scale=64/max(g.size)
    g=g.resize((max(1,round(g.width*scale)),max(1,round(g.height*scale))),Image.Resampling.LANCZOS)
    out=Image.new('L',(80,80),255);out.paste(g,((80-g.width)//2,(80-g.height)//2))
    return out
def classify(query,mask,archive):
    a=query.query(mask,k=50);rank=a['candidates'];ch=rank[0]['char'];w=walk_rank(a['hypotheses'],ch,archive);choice=w[0] if w else None
    return rank,w,choice,a
def video_frame(blob):
    with tempfile.TemporaryDirectory() as p:
        f=Path(p)/'clip.mp4';f.write_bytes(blob);o=Path(p)/'final.png'
        # Decode real last frame by selecting the last decoded picture, not render an SVG.
        cmd=['ffmpeg','-v','error','-y','-sseof','-0.1','-i',str(f),'-frames:v','1',str(o)]
        subprocess.run(cmd,check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
        return Image.open(o).convert('L').copy()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--paper',required=True);ap.add_argument('--kanji',required=True);ap.add_argument('--mapping',required=True);ap.add_argument('--archive',default='kanjivg.zip');ap.add_argument('--output',default='real_results.json');ap.add_argument('--work-dir',default='real_data');args=ap.parse_args()
    for p,w in [(args.paper,SRC['paper']['sha']),(args.kanji,SRC['tablet']['sha']),(args.mapping,SRC['tablet']['csv_sha'])]:assert sha(p)==w
    idx=Index.build(args.archive,'vector_index.npz');query=RetraceIndex(CombinedIndex(idx))
    base=Path(args.work_dir);base.mkdir(parents=True,exist_ok=True)
    records=[];errors=[];out=Path(args.output)
    def run(im,entry):
        try:
            im=normalized(im);path=base/(entry['id']+'.png');im.save(path)
            _,mask,_=read_mask(path);t=time.perf_counter();rank,w,c,a=classify(query,mask,args.archive)
            # Compare only character labels. Standard dictionary counts are not claimed
            # to be the real writer's stroke count in scans.
            ch=rank[0]['char'];winner=next((h for h in a['hypotheses'] if c and h['id']==c['hypothesis']),None)
            std=len(dict_paths(args.archive,entry['label']))
            ordered=None
            if winner:
                g=RetraceGraph(mask);g.input_mask=mask
                ordered=order_trajectory(g,[np.asarray(q) for q in winner['paths_px']],ch,args.archive,(-2,-2))
                if ordered.get('strokes'):
                    # All points exist on the actual thinned input, not on a reference drawing.
                    for stroke in ordered['strokes']:
                        assert len(stroke['points'])>0
                        assert all(0.02<=p['pressure_est']<=1 for p in stroke['points'])
                        assert all(0<=p['speed_px_s_est'] for p in stroke['points'])
            records.append(dict(**entry,sha256_input=hashlib.sha256(im.tobytes()).hexdigest(),top=[x['char'] for x in rank[:10]],n_hypotheses=len(a['hypotheses'])-1,reference_dictionary_strokes=std,selected_paths=c['observed_paths'] if c else None,provisional_count_match=bool(c and c['observed_paths']==std and ch==entry['label']),status=ordered.get('status') if ordered else None,ms=(time.perf_counter()-t)*1000))
            # Only openly licensed Kanji alive selected examples can be shared, never private scans.
            if entry['source']=='tablet':
                (base/(entry['id']+'.json')).write_text(json.dumps(dict(label=entry['label'],rank=rank[:10],selected=c,trajectory=ordered,paths_px=winner['paths_px'] if winner else []),ensure_ascii=False))
            print(entry['id'],entry['label'],ch,'paths',c['observed_paths'] if c else None,'ref',std,flush=True)
        except Exception as e:
            errors.append(dict(**entry,error=repr(e)));print(entry['id'],'ERROR',repr(e),flush=True)
        out.write_text(json.dumps(dict(records=records,errors=errors,sources=SRC),ensure_ascii=False))
    # Fixed BEFORE evaluation: 2 out of each 20 paper scans. Label derived from original filename.
    with zipfile.ZipFile(args.paper) as z:
        for romaji in ROMAJI:
            for j in [0,13]:
                n=f'kana{romaji}{j}.jpg';run(Image.open(io.BytesIO(z.read(n))),dict(id=f'paper_{romaji}_{j}',source='paper',label=MAP[romaji],file=n))
    # Fixed hash stratified sample from each of three stroke count groups, no labels excluded after scoring.
    with zipfile.ZipFile(args.kanji) as z:
        names=set(z.namelist());table=list(csv.DictReader(open(args.mapping)))
        by={k:[] for k in ('1_4','5_8','9plus')}
        for r in table:
            c=r['kanji'];n='kanji-animations/'+r['kname']+'_00.mp4'
            if c not in idx.lookup or n not in names:continue
            s=int(r['kstroke']);k='1_4' if s<=4 else '5_8' if s<=8 else '9plus'
            by[k].append((c,n,s))
        for k,opts in by.items():
            opts.sort(key=lambda v:hashlib.sha256(('handstroke-real-image:'+v[0]).encode()).hexdigest())
            for q,(c,n,s) in enumerate(opts[:12]):
                run(video_frame(z.read(n)),dict(id=f'tablet_{k}_{q}',source='tablet',label=c,file=n,source_stroke_count=s))
    summary={}
    for source in ['paper','tablet']:
        rr=[r for r in records if r['source']==source];ee=[r for r in errors if r['source']==source]
        summary[source]=dict(attempted=len(rr)+len(ee),n=len(rr),errors=len(ee),top1=sum(r['top'][0]==r['label'] for r in rr),top6=sum(r['label'] in r['top'][:6] for r in rr),top10=sum(r['label'] in r['top'] for r in rr),correct_character_dictionary_count=sum(r['provisional_count_match'] for r in rr),median_ms=float(np.median([r['ms'] for r in rr])) if rr else None)
    # Six known image crops assembled into one line; separately compare auto segmentation
    # and the supplied image boxes. This is not a real continuously-written sentence.
    ids=['paper_A_0','paper_I_0','paper_U_0','paper_E_0','paper_O_0','paper_KA_0']
    known=[];canvas=Image.new('L',(len(ids)*96,100),255);boxes=[]
    for i,n in enumerate(ids):
        path=base/(n+'.png')
        if not path.exists():continue
        canvas.paste(Image.open(path),(i*96+8,10));boxes.append([i*96,0,(i+1)*96,100]);known.append(next(r['label'] for r in records if r['id']==n))
    cp=base/'composite_real_crops.png';canvas.save(cp)
    _,mask,_=read_mask(cp)
    line={}
    for name,bs in [('known_boxes',boxes),('automatic',None)]:
        actual=segment(mask,boxes=bs)
        chars=[]
        for x,y,X,Y in actual:
            c,_,_,_=classify(query,mask[y:Y,x:X],args.archive);chars.append(c[0]['char'])
        line[name]=dict(n_boxes=len(actual),predictions=chars,boxes=actual,exact_line=(chars==known))
    summary['multi_crop_line']=dict(reference=known,**line)
    out.write_text(json.dumps(dict(summary=summary,records=records,errors=errors,sources=SRC,limits='Actual paper scan crop / native tablet final movie frame; no historical force, timing or actual scan stroke count; no training; multi-character row assembled from real crops'),ensure_ascii=False,indent=2))
    print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
