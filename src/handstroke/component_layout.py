"""Experimental component ownership and side-annotation review. No deletion."""
import numpy as np
from scipy import ndimage as ndi
from .cluster_layout import clusters,components,seed_geometry
def review(mask,mode='stripe'):
    if mode not in ('stripe','local'):raise ValueError(mode)
    m=np.asarray(mask,bool); q=clusters(m)
    if q is None:return None
    z=seed_geometry(m);l,cs,s,rules,big=z
    dt=ndi.distance_transform_edt(m)
    bigids=set(c['id'] for c in big); rid=set(rules)
    feats=[]
    for c in cs:
        a=c['id'];x,y,X,Y=c['x'],c['y'],c['X'],c['Y'];pix=l[y:Y,x:X]==a
        t=float(np.quantile(dt[y:Y,x:X][pix],.9));col=min(q['columns'],key=lambda cx:abs(c['cx']-cx));dx=(c['cx']-col)/s
        owners=q['owner'][y:Y,x:X][pix];own=np.bincount(owners,minlength=len(q['boxes'])+1)
        best=int(np.argmax(own[1:])+1);frac=own[best]/c['area']
        base=int(q['main'][y:Y,x:X][pix].sum())
        feats.append(dict(c,thickness=t,column=col,offset=dx,best=best,fraction=float(frac),base=base))
    # Robust page-relative brush width, not a font-specific pixel threshold.
    strong=[f['thickness'] for f in feats if f['id'] in bigids and abs(f['offset'])<.32]
    if len(strong)<3:return None
    ref=float(np.median(strong))
    for f in feats:
        f['small']=max(f['w'],f['h'])<=.46*s and f['area']<=.055*s*s
        f['side']=abs(f['offset'])>=.33
        f['thin']=f['thickness']<=.78*ref
        f['weak']=bool(f['small'] and f['side'] and f['thin'] and f['id'] not in rid)
    for f in feats:
        f['stripe_neighbors']=sum(g['weak'] and g['id']!=f['id'] and g['column']==f['column'] and np.sign(g['offset'])==np.sign(f['offset']) and abs(g['cx']-f['cx'])<=.15*s and abs(g['cy']-f['cy'])<=1.9*s for g in feats)
    # Explicit complementary labels; full connected components are classified
    # together. If a true stroke crosses a proposed border, flag it instead of
    # breaking/guessing a semantic association.
    cls=np.zeros(m.shape,np.uint8);owner=np.zeros(m.shape,np.int32)
    for f in feats:
        x,y,X,Y=f['x'],f['y'],f['X'],f['Y'];pix=l[y:Y,x:X]==f['id']
        if f['id'] in rid:cat=3
        elif f['weak'] and (mode=='local' or f['stripe_neighbors']>=2):cat=2
        elif f['fraction']<.92:cat=4
        elif f['base']==0:cat=4
        else:cat=1
        f['category']=cat;cls[y:Y,x:X][pix]=cat
        if cat==1:owner[y:Y,x:X][pix]=f['best']
    assert np.array_equal(cls>0,m)
    assert np.array_equal(owner>0,cls==1)
    return dict(layout=q,cls=cls,owner=owner,main=cls==1,ruby_review=cls==2,rule_review=cls==3,unresolved=cls==4,features=feats,reference_thickness=ref,mode=mode)

def source_component_review(mask,orientation='vertical'):
    """Optional evidence only. Classes are hypotheses, not observed pen order."""
    from .glyph_budget import mask_evidence
    from .slanted_layout import boundary_skeleton_audit
    m=np.asarray(mask,bool); common=dict(source_ink_pixels=int(m.sum()),used_for_recognition=False,used_for_ordered_reconstruction=False,source_coordinates=True)
    if orientation!='vertical':return dict(common,status='unsupported_orientation')
    if m.size>4_000_000 or max(m.shape)>4096:return dict(common,status='review_budget')
    from .ruled_layout import detect
    ruled=detect(m)
    # Scope: repeated ruled reading-annotation layouts only. Unruled or
    # cursive manuscripts are not established candidates for this classifier.
    if ruled['status']!='ruled_layout_candidate' or len(ruled.get('vertical_rules',[]))<3 or len(ruled.get('row_cuts',[]))<4:
        return dict(common,status='not_ruled_annotation_layout',source=mask_evidence(m),unresolved_source=mask_evidence(m),partition_coverage=1.0)
    r=review(m,'stripe')
    if r is None:return dict(common,status='no_confident_cluster')
    parts={name:mask_evidence(r['cls']==i) for name,i in [('main_candidate',1),('side_annotation_candidate',2),('rule_candidate',3),('unresolved_source',4)]}
    assert sum(p['mask_ink_pixels'] for p in parts.values())==int(m.sum())
    # A single connected component cannot be assigned to two different
    # characters; unresolved components remain in the source evidence.
    return dict(common,status='exclusive_component_hypothesis',parts=parts,
        source=mask_evidence(m),partition_coverage=1.0,reference_thickness=r['reference_thickness'],
        boxes=r['layout']['boxes'],components=[{k:(v.item() if isinstance(v,np.generic) else v) for k,v in f.items()} for f in r['features']],
        observed_graph=boundary_skeleton_audit(m,r['owner']),warning='Review only. Side annotation, rule and unresolved categories may contain true glyph ink. Source is retained; never used to overwrite recognition or ordered trajectories.')
