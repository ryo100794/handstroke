"""Paired comparison using pre-frozen recognition results, not oracle labels.
Tomoe ordered vectors are independently sourced and rendered for measurement.
Scans have no historical order truth; evaluate only support/coverage there.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from handstroke.jpstroke import read_mask, thin
from handstroke.reconstruction import reconstruct_from_label
from handstroke.retrace_hypotheses import sample_fraction
from benchmark_independent import parse_tdic,raster

def paths(r,offset=0):
    # Do not concatenate across gaps. No interpolated gap data in the metric.
    return [np.array([[p['x_px']+offset,p['y_px']+offset] for p in s['fragments'][0]])
            if len(s['fragments'])==1 else None for s in r['strokes']]

def measure(mask,label,archive):
    t=time.perf_counter();r=reconstruct_from_label(mask,label,archive)
    sk=thin(np.pad(mask,1))
    for s in r['strokes']:
        for frag in s['fragments']:
            for p in frag:
                assert sk[int(p['y_px'])+1,int(p['x_px'])+1]
    return r,dict(supported=r['supported_strokes'],dictionary=r['dictionary_strokes'],
                  coverage=r['skeleton_coverage'],status=r['status'],
                  gaps=sum(s['gap_count'] for s in r['strokes']),
                  missing=sum(s['status']=='review_missing' for s in r['strokes']),
                  ms=(time.perf_counter()-t)*1000)

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--archive',default='kanjivg.zip')
    a.add_argument('--tomoe',default='independent_data/all.tdic')
    a.add_argument('--ordered-report',default='reports/independent_evaluation.json')
    a.add_argument('--image-report',default='reports/real_image_evaluation.json')
    a.add_argument('--image-dir',required=True)
    a.add_argument('--output',default='reports/reconstruction_evaluation.json')
    x=a.parse_args();data=parse_tdic(x.tomoe);results=[]
    for row in json.load(open(x.ordered_report))['rows']:
        mask,truth,_=raster(data[row['char']],row['width'])
        label=row['top'][0];r,m=measure(mask,label,x.archive)
        pp=paths(r,2)
        error=None; free_error=None; per_stroke=[]
        if label!=row['char']:
            category='recognition_mismatch'
        elif len(pp)!=len(truth):
            category='dictionary_count_variant'
        elif m['missing']:
            category='missing'
        elif any(p is None or len(p)==0 for p in pp):
            category='explicit_gap'
        else:
            ar=np.array([sample_fraction(p) for p in pp]);br=np.array([sample_fraction(q) for q in truth])
            f=np.linalg.norm(ar[:,None]-br[None],axis=-1).mean(-1)/64
            rev=np.linalg.norm(ar[:,None,::-1]-br[None],axis=-1).mean(-1)/64
            error=float(np.diag(f).mean())
            i,j=linear_sum_assignment(np.minimum(f,rev))
            free_error=float(np.minimum(f,rev)[i,j].mean())
            category='complete_pass' if error<=.08 else 'complete_geometry_error'
            per_stroke=[dict(stroke=k+1,forward_error=float(f[k,k]),reverse_error=float(rev[k,k])) for k in range(len(pp))]
        results.append(dict(char=row['char'],split=row['split'],top=row['top'],old_ordered_error=row['selected_ordered_error'],new_ordered_error=error,order_free_error=free_error,category=category,per_stroke=per_stroke,
            component_choices=[dict(stroke=s['stroke_index'],**s['component_diagnostic']) for s in r['strokes'] if s['component_diagnostic'] is not None],**m))
    real=[]
    for row in json.load(open(x.image_report))['records']:
        _,mask,_=read_mask(Path(x.image_dir)/(row['id']+'.png'))
        r,m=measure(mask,row['top'][0],x.archive)
        real.append(dict(id=row['id'],source=row['source'],label=row['label'],top=row['top'],old_count_match=row['provisional_count_match'],**m))
    sums={}
    for split in ['dev','holdout']:
        rs=[r for r in results if r['split']==split]
        sums[split]=dict(n=len(rs),top1=sum(r['char']==r['top'][0] for r in rs),
            top10=sum(r['char'] in r['top'] for r in rs),
            old_ordered_008=sum(r['old_ordered_error'] is not None and r['old_ordered_error']<=.08 for r in rs),
            new_ordered_008=sum(r['new_ordered_error'] is not None and r['new_ordered_error']<=.08 for r in rs),
            new_complete_ordered_path_accuracy_count=sum(r['new_ordered_error'] is not None for r in rs),
            median_coverage=float(np.median([r['coverage'] for r in rs])),categories={c:sum(r['category']==c for r in rs) for c in sorted(set(r['category'] for r in rs))})
    for source in ['paper','tablet']:
        rs=[r for r in real if r['source']==source]
        sums[source]=dict(n=len(rs),top1=sum(r['label']==r['top'][0] for r in rs),
            top10=sum(r['label'] in r['top'] for r in rs),
            old_correct_label_and_count=sum(r['old_count_match'] for r in rs),
            new_correct_label_and_all_supported=sum(r['label']==r['top'][0] and r['missing']==0 for r in rs),
            new_correct_label_and_provisional=sum(r['label']==r['top'][0] and r['status']=='provisional' for r in rs),
            median_coverage=float(np.median([r['coverage'] for r in rs])))
    Path(x.output).write_text(json.dumps(dict(summary=sums,ordered=results,real=real,
        limitations='Frozen recognition results; reconstruction only. Rasterized Tomoe has ordered reference paths, static scans do not. Count is not accuracy.'),ensure_ascii=False,indent=2))
    print(json.dumps(sums,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
