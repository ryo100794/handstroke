"""Single-glyph image to control-review CLI. Nothing is sent to hardware."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from .jpstroke import read_mask,bounding
from .vector_match import Index,image_vectors
from .combined_compare import CombinedIndex
from .reconstruction import reconstruct_from_label
from .brush_fit import ordered_contact_review
from .motion_control import compile_control
from .brush_physics import pack,mask_read,metrics

def run_image(image,archive,index,aspect_index,tool,*,label=None,candidate_review=False,threshold=None,polarity='auto',stiffness=3.,max_pixels=100000):
    if tool not in ('pen','brush'):raise ValueError('explicit pen or brush mode')
    if label is not None and (len(label)!=1 or candidate_review):raise ValueError('known label and candidate review are exclusive')
    im,raw,t=read_mask(image,threshold=threshold,polarity=polarity,min_area=1)
    if raw.size>max_pixels:raise ValueError('single glyph pixel review limit')
    box=bounding(raw,(0,0,raw.shape[1],raw.shape[0]));x,y,X,Y=box
    crop=raw[y:Y,x:X];archive=Path(archive)
    idx=Index.build(archive,index);vec=image_vectors(crop)
    ranked,coarse,timing=CombinedIndex(idx,aspect_index).query(vec,k=10,shortlist=128)
    candidates=[dict(char=c,score=float(s),coarse_similarity=float(f))for c,s,f in ranked]
    auto=candidates[0]['char']if candidates else None
    meta=dict(filename=Path(image).name,sha256=hashlib.sha256(Path(image).read_bytes()).hexdigest(),threshold=int(t),polarity=polarity,box_px=list(box),raw_threshold_mask=pack(raw),raw_threshold_ink=int(raw.sum()),working_ink=int(crop.sum()),unassigned_threshold_pixels=int(raw.sum()-crop.sum()))
    rec=dict(method='combined_vector_review',candidates=candidates,coarse_labels=coarse,rank_timing_ms=timing,automatic_top1=auto,classification_confirmed=False,truth_used_for_retrieval=False,known_label=label)
    char=label if label is not None else auto if candidate_review else None
    if char is None:return dict(status='recognition_review_only',source_input=meta,recognition=rec,hardware_ready=False)
    if char not in idx.lookup:return dict(status='label_not_in_dictionary',source_input=meta,recognition=rec,hardware_ready=False)
    r=reconstruct_from_label(crop,char,archive,offset=(x,y))
    c=ordered_contact_review(crop,r,origin=(x,y),mode=tool,dictionary_archive=archive)
    if not c.get('models'):return dict(status='contact_review_unresolved',source_input=meta,recognition=rec,source_reconstruction=r,contact=c,hardware_ready=False)
    q=compile_control(dict(reconstruction=r,contact=c),tool,stiffness)
    q.update(source_input=meta,recognition=rec,recognition_status='known_label_review' if label else 'unconfirmed_auto_candidate_review',status='motion_review_only',source_contact_metadata={k:v for k,v in c.items()if k not in ('models','source_ordered_geometry')})
    if not q['frames']:q['status']='motion_unresolved'
    pred=np.zeros_like(raw);pred[y:Y,x:X]=mask_read(q['predicted'])
    q['full_input_fit_metrics']=metrics(raw,pred)
    q['unassigned_source_skeleton_points']=int(r['skeleton_pixel_count']-r['skeleton_used_pixel_count'])
    q['unassigned_source_paths']=len(r['unassigned_paths'])
    return q
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('image',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--archive',type=Path,required=True);p.add_argument('--index',type=Path,required=True);p.add_argument('--aspect-index',type=Path,required=True);p.add_argument('--tool',choices=('pen','brush'),required=True)
    g=p.add_mutually_exclusive_group();g.add_argument('--label');g.add_argument('--candidate-review',action='store_true')
    p.add_argument('--threshold',type=int);p.add_argument('--polarity',choices=('auto','dark-ink','light-ink'),default='auto');p.add_argument('--stiffness',type=float,default=3.);a=p.parse_args()
    q=run_image(a.image,a.archive,a.index,a.aspect_index,a.tool,label=a.label,candidate_review=a.candidate_review,threshold=a.threshold,polarity=a.polarity,stiffness=a.stiffness)
    a.output.write_text(json.dumps(q,ensure_ascii=False,default=lambda z:z.item()if isinstance(z,np.generic)else str(z)))
    print(q['status'],q['recognition']['automatic_top1'],q.get('character'),q.get('fit_metrics'),len(q.get('frames',[])))
if __name__=='__main__':main()
