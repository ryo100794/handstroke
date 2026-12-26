# Tall photographed couplet panel layout review
Standalone, opt-in geometry-only candidate, not a general page parser.
Light tall paper panel candidates from vertical brightness support;
local threshold per panel, central-column component ownership and
row gaps. It retains a disjoint foreground/main/uncertain partition;
the original photograph is not overwritten. Output boxes are proposals
in right-to-left panel, top-to-bottom panel order. Side signatures,
seals, disconnected real marks and excluded background aren't declared
not ink. The target paper-panel threshold itself can miss faint ink;
the raw source is retained. Recognition and writing order do not use
these candidates automatically.

    PYTHONPATH=src python scripts/review_couplet.py page.png review.json

Evaluation: prior Tan Zekai14, Wang Shu10 and independently held-out Li
Ruiqing10 tall couplet glyphs; baseline full-photo generic projection
0/34 true boxes (IoU>=.5); new panel review 8/14,10/10,10/10. Paper
foreground 73,904 pixels; central candidate 69,358, other/uncertain
4,546, exact disjoint partition. Eye inspection Li shows side signatures
excluded, but real ink may be uncertain; not precise source ownership.
Li image decoded from cached official NPM presentation PNG to 16-level
grayscale, no geometric change; source official NPM item30960 CC BY4.0.
The independent true-box recognition Top1/5 old4/5 vs new long-axis
directional0/2 and rank-fusion4/5, hence recognition change is not adopted.
The optional layout is useful only to propose boxes. Older Tan dense
connected annotations remain a known failure.
