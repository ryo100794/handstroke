"""Bounded reference-assisted row-cut proposals. Source and order immutable."""
import numpy as np
from .flow_layout import flow_proposal,_fragment_audit
MAX_QUERIES=3500
def confidence(candidates,gate):
    if len(candidates)<2:return False
    d=float(candidates[0]['distance']);gap=float(candidates[1]['distance']-d)
    return d<=gate['max_distance'] and gap>=gate['min_margin']

def calibrate(records,target=.85):
    # Development records only. An incorrect or absent label never counts as
    # a successful acceptance. Choose highest coverage meeting precision target.
    a=[r for r in records if len(r['hybrid']['top'])>=2]
    if not a:return dict(max_distance=-1.,min_margin=1.,accepted=0,correct=0)
    d=np.array([r['hybrid']['top'][0]['distance']for r in a]);g=np.array([r['hybrid']['top'][1]['distance']-r['hybrid']['top'][0]['distance']for r in a]);ok=np.array([r['hybrid']['rank']==1 for r in a])
    best=None
    for x in np.unique(np.quantile(d,np.linspace(.2,1,17))):
        for y in np.unique(np.r_[0,np.quantile(g,np.linspace(0,.85,18))]):
            take=(d<=x)&(g>=y);n=int(take.sum());hit=int((take&ok).sum())
            if n>=20 and hit/n>=target:
                key=(n,hit,-x,y)
                if best is None or key>best[0]:best=(key,dict(max_distance=float(x),min_margin=float(y),accepted=n,correct=hit,precision=hit/n,target=target))
    return best[1] if best else dict(max_distance=-1.,min_margin=1.,accepted=0,correct=0,target=target)

def lattice(image,mask,bank,gate,mode='hybrid',exclude_prefix=None,max_queries=MAX_QUERIES):
    base=flow_proposal(image,mask,'flow','contrast')
    if base is None:return None
    q=base['owner']>0;groups={}
    for i,(x,y,X,Y)in enumerate(base['cells']):groups.setdefault((x,X),[]).append((y,Y))
    pages=[];queries=0
    for col,((x,X),cells)in enumerate(groups.items()):
        ix=next((i for i,c in enumerate(base['columns'][::-1])if x<=c<X),None)
        pitch=base['pitches'][ix] if ix is not None else None
        if not pitch or len(cells)==0:return None
        cells=sorted(cells);m=q[:,x:X];rows=m.sum(1);start,end=cells[0][0],cells[-1][1]
        nominal=[start]+[(a[1]+b[0])//2 for a,b in zip(cells,cells[1:])]+[end]
        if any(a>=b for a,b in zip(nominal,nominal[1:])):return None
        maxrow=max(1,np.quantile(rows[rows>0],.8));contacts=np.r_[0,(m[1:]&m[:-1]).sum(1),0]
        cc=(1.25*contacts+.15*np.r_[0,rows])/maxrow
        levels=[]
        for j,k in enumerate(nominal):
            if j in (0,len(nominal)-1):levels.append([int(k)]);continue
            span=max(2,min(round(.20*pitch),(nominal[j]-nominal[j-1])//3,(nominal[j+1]-nominal[j])//3))
            lo=max(nominal[j-1]+1,k-span);hi=min(nominal[j+1]-1,k+span)
            rank=sorted(range(lo,hi+1),key=lambda y:(float(cc[y])+.018*((y-k)/max(1,span))**2,abs(y-k),y))
            # Include unchanged cut and best local low-contact alternatives.
            c=[int(k)]
            for u in rank:
                if all(abs(u-v)>=2 for v in c):c.append(int(u))
                if len(c)==2:break
            levels.append(sorted(c))
        edges={}
        for j in range(1,len(levels)):
            for alevel in (j-1,j-2):
                if alevel<0:continue
                for A in levels[alevel]:
                    for B in levels[j]:
                        if B<=A:continue
                        length=B-A
                        if alevel==j-2 and not (.52*pitch<=length<=1.85*pitch):continue
                        # The original candidate may be exceptionally short or
                        # long; never silently delete it solely due to pitch.
                        if alevel==j-1 and not (.20*pitch<=length<=2.5*pitch) and not (A==nominal[alevel] and B==nominal[j]):continue
                        yy,xx=np.nonzero(m[A:B]);ink=len(xx)
                        if ink<3:continue
                        roi=m[A:B];box=[int(x+xx.min()),int(A+yy.min()),int(x+xx.max()+1),int(A+yy.max()+1)]
                        # One physical ROI, one query; no labels are supplied.
                        cand=bank.query(roi,mode,k=5,exclude_prefix=exclude_prefix);queries+=1
                        if queries>max_queries:return dict(status='review_budget',base=base,queries=queries)
                        ok=confidence(cand,gate);distance=float(cand[0]['distance']) if cand else 1.
                        # Cost uses length, blank area, foreground seam contact,
                        # small marks, and a conservative shape term. Unknown
                        # candidates cannot gain a match reward.
                        frac=length/pitch;active=np.count_nonzero(rows[A:B]);geom=float(.33+1.12*np.log(max(.22,frac))**2+.45*(1-active/length)+(cc[B]if j<len(levels)-1 else 0))
                        if ink<max(4,.035*maxrow*pitch):geom+=.8
                        # Accept reward saturates; uncertain candidates keep a
                        # small nonnegative penalty, never force an identity.
                        shape=float(np.clip((distance-gate['max_distance'])/.25,-.4,.5)) if ok else float(max(0,min(.20,(distance-gate['max_distance'])/.9)))
                        edges[(alevel,A,j,B)]=dict(cell=[x,int(A),X,int(B)],box=box,candidates=cand,accepted=bool(ok),geom=geom,shape=shape,ink=ink)
        pages.append(dict(levels=levels,edges=edges,nominal=nominal,pitch=pitch))
    return dict(status='candidate_lattice',base=base,columns=pages,queries=queries,mode=mode,gate=gate)

def solve(l,weight=.8,allow_merge=True):
    if l is None or l['status']!='candidate_lattice':return None
    r=l['base'];q=r['owner']>0;m=r['source'];owner=np.zeros_like(r['owner']);boxes=[];cells=[];labels=[];cost=0.
    for col in l['columns']:
        levels=col['levels'];ed=col['edges'];best={(0,levels[0][0]):(0.,[],0)}
        # Store deterministic predecessor and full path; at most 3 states per row.
        for j in range(1,len(levels)):
            for b in levels[j]:
                dst=(j,b);consider=[]
                for i in (j-1,j-2):
                    if i<0 or (i==j-2 and not allow_merge):continue
                    for a in levels[i]:
                        src=(i,a);e=ed.get((i,a,j,b))
                        if src not in best or e is None:continue
                        v,path,n=best[src];key=(v+e['geom']+weight*e['shape'],n+1,tuple(z['cell'][1]for z in path)+(a,))
                        consider.append((key,path+[e]))
                if consider:
                    key,path=min(consider,key=lambda z:z[0]);best[dst]=(key[0],path,key[1])
        end=(len(levels)-1,levels[-1][0]);rec=best.get(end)
        if rec is None:return None
        cost+=rec[0]
        for z in rec[1]:
            x,y,X,Y=z['cell'];cells.append(z['cell']);boxes.append(z['box']);labels.append(dict(candidates=z['candidates'],accepted=z['accepted'],status='reference_candidate_above_gate' if z['accepted'] else 'unconfirmed_or_unknown',geom=z['geom'],shape=z['shape'],pitch=col['pitch']))
            owner[y:Y,x:X][q[y:Y,x:X]]=len(boxes)
    if len(boxes)>256:return None
    assigned=owner>0;res=m&~assigned
    assert not np.any(assigned&~m) and np.array_equal(assigned|res,m)
    assert np.array_equal(assigned,r['owner']>0)
    return dict(boxes=boxes,cells=cells,labels=labels,owner=owner,source=m,assigned=assigned,residual=res,queries=l['queries'],cost=cost,weight=weight,allow_merge=allow_merge,fragments=_fragment_audit(m,owner))

def refine_long_cells(result,bank,gate,mode='hybrid',weight=.8,max_extra_queries=300):
    """Optional local two-cut competition on exceptionally long cells.
    Every occupied pixel is assigned once; the unchanged cell is a candidate.
    """
    if result is None:return None
    m=result['source'];q=result['assigned'];o=np.zeros_like(result['owner']);cells=[];boxes=[];labels=[];extra=0
    for cell,box,info in zip(result['cells'],result['boxes'],result['labels']):
        x,y,X,Y=cell;pitch=info['pitch'];col=q[:,x:X];rows=col.sum(1);maxrow=max(1,np.quantile(rows[rows>0],.8))
        cc=np.r_[0,(col[1:]&col[:-1]).sum(1),0];cc=(1.25*cc+.15*np.r_[0,rows])/maxrow
        best=(info['geom']+weight*info['shape'],[(cell,box,info)])
        if Y-y>=1.42*pitch and Y-y>=12:
            mid=(y+Y)/2;lo=max(y+4,int(mid-.20*pitch));hi=min(Y-4,int(mid+.20*pitch))
            cand=sorted(range(lo,hi+1),key=lambda k:(float(cc[k])+.02*((k-mid)/max(1,pitch))**2,abs(k-mid),k))
            cuts=[]
            for k in cand:
                if all(abs(k-z)>=3 for z in cuts):cuts.append(k)
                if len(cuts)==3:break
            for cut in cuts:
                if extra+2>max_extra_queries:break
                pair=[];val=0
                for A,B in ((y,cut),(cut,Y)):
                    yy,xx=np.nonzero(col[A:B]);ink=len(xx)
                    if ink<3:pair=[];break
                    cand=bank.query(col[A:B],mode,k=5);extra+=1;ok=confidence(cand,gate);d=float(cand[0]['distance'])if cand else 1.
                    active=np.count_nonzero(rows[A:B]);geom=float(.33+1.12*np.log(max(.22,(B-A)/pitch))**2+.45*(1-active/(B-A))+cc[B])
                    if ink<max(4,.035*maxrow*pitch):geom+=.8
                    shape=float(np.clip((d-gate['max_distance'])/.25,-.4,.5))if ok else float(max(0,min(.20,(d-gate['max_distance'])/.9)))
                    b=[int(x+xx.min()),int(A+yy.min()),int(x+xx.max()+1),int(A+yy.max()+1)]
                    ii=dict(candidates=cand,accepted=bool(ok),status='reference_candidate_above_gate'if ok else'unconfirmed_or_unknown',geom=geom,shape=shape,pitch=pitch);pair.append(([x,A,X,B],b,ii));val+=geom+weight*shape
                # Preserve the unsplit candidate when both halves are unknown.
                if len(pair)==2 and any(v[2]['accepted']for v in pair) and val+.08<best[0]:best=(val,pair)
        for c,b,z in best[1]:
            A,B,C,D=c;cells.append(c);boxes.append(b);labels.append(z);o[B:D,A:C][q[B:D,A:C]]=len(boxes)
    if len(boxes)>256:return result
    assert np.array_equal(o>0,q)
    return dict(result,cells=cells,boxes=boxes,labels=labels,owner=o,queries=result['queries']+extra,fragments=_fragment_audit(m,o),split_extra_queries=extra)

def _validate_gate(g):
    if not isinstance(g,dict):raise ValueError('invalid reference gate')
    d=float(g['max_distance']);m=float(g['min_margin'])
    if not np.isfinite(d) or not np.isfinite(m) or not -1<=d<=2 or not 0<=m<=2:raise ValueError('invalid reference gate thresholds')
    return dict(max_distance=d,min_margin=m)

def source_reference_layout_review(image,mask,bank,config,bank_sha256,orientation='vertical',polarity='dark-ink'):
    """Reference-assisted alternatives, never replaces page recognition/order."""
    from .glyph_budget import mask_evidence
    from .ruled_layout import detect
    m=np.asarray(mask,bool);common=dict(used_for_recognition=False,used_for_ordered_reconstruction=False,source_ink_pixels=int(m.sum()),coordinates='original source pixels; each cell mask uses cell box origin',historical_pen_lift_inferred=False)
    if orientation!='vertical' or polarity!='dark-ink':return dict(common,status='unsupported_orientation_or_polarity')
    if m.size>4_000_000 or max(m.shape)>4096:return dict(common,status='review_budget')
    source=mask_evidence(m)
    def abstain(reason,**more):return dict(common,status=reason,source=source,unassigned_source=source,source_partition_coverage=1.,**more)
    if config.get('reference_bank_sha256')!=bank_sha256:return abstain('calibration_bank_mismatch')
    gate=_validate_gate(config['gate']);output_gate=_validate_gate(config['page_output_gate'])
    modes={'shift_geometry':(0.,False),'shift_ref':(.8,False),'beam_ref':(.8,True),'beam_ref_strong':(1.4,True),'beam_split':(.8,True)}
    selected=config.get('selected')
    if selected not in modes:return abstain('no_selected_candidate')
    ruled=detect(m)
    if ruled['status']=='ruled_layout_candidate' and len(ruled.get('vertical_rules',[]))>=3 and len(ruled.get('row_cuts',[]))>=4:return abstain('ruled_layout_use_existing_review')
    mode=config.get('reference_mode','hybrid')
    if mode not in ('raster','geometry','hybrid'):return abstain('unsupported_reference_mode')
    l=lattice(image,m,bank,gate,mode)
    if l is None:return abstain('no_confident_flow')
    if l['status']!='candidate_lattice':return abstain(l['status'],candidate_queries=l['queries'])
    w,merge=modes[selected];z=solve(l,w,merge)
    if selected=='beam_split':z=refine_long_cells(z,bank,gate,mode,w)
    if z is None:return abstain('no_complete_candidate_partition')
    assert np.array_equal(z['assigned'].astype(int)+z['residual'].astype(int),m.astype(int))
    cs=[]
    for i,(c,b,lab)in enumerate(zip(z['cells'],z['boxes'],z['labels']),1):
        x,y,X,Y=c;above=confidence(lab['candidates'],output_gate)
        cs.append(dict(cell=c,box=b,source_ink=mask_evidence(z['owner'][y:Y,x:X]==i),candidates=lab['candidates'],shape_vote_pass=lab['accepted'],output_gate_pass=above,
                       status='reference_candidate_above_gate_unconfirmed' if above else 'unconfirmed_or_unknown'))
    assert sum(v['source_ink']['mask_ink_pixels']for v in cs)==int(z['assigned'].sum())
    return dict(common,status='reference_layout_hypothesis',source=source,assigned_source=mask_evidence(z['assigned']),unassigned_source=mask_evidence(z['residual']),source_partition_coverage=1.,
        selected=selected,reference_bank_sha256=bank_sha256,shape_gate=gate,page_output_gate=output_gate,cells=cs,boxes=z['boxes'],candidate_queries=z['queries'],fragments=z['fragments'],
        warning='Review only. Reference inventory is incomplete; even a gate-passing candidate is unconfirmed, and a cut through connected ink does not imply a pen lift. All assigned and unassigned source ink is preserved.')
