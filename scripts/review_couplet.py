"""Opt-in tall separated light-paper panels with explicit ink ownership."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image
from handstroke.couplet_layout import layout
from handstroke.glyph_budget import mask_evidence
p=argparse.ArgumentParser(description=__doc__);p.add_argument('image',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
r=layout(np.asarray(Image.open(a.image).convert('L')))
for k in ('foreground','main','other_or_uncertain'):r[k]=mask_evidence(r[k])
r['used_for_recognition']=False;r['used_for_ordered_reconstruction']=False
a.out.write_text(json.dumps(r,ensure_ascii=False,indent=2))
