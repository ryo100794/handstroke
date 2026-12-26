# Image-supported sharp entry
An ordered guide's first centerline sample need not be actual ink apex.
The source-connected component is searched inside a tangent-coordinate
window without eroding or thinning original ink. For eligible rightward
horizontal guides, select the leading extreme (apex) and lower expansion
boundary. The observed image may suggest a down-right gesture but cannot
identify its historical motion. Reject directions outside 10–80 degrees
or insufficient support. Following the candidate apex→lower expansion
position, the virtual root moves while pressing, and transitions back
to the first unchanged ordered guide. The prior yaw profile is retained
during pulling. All root extensions are simulated, not observed points.

Run:
    PYTHONPATH=src python -m handstroke.entry_geometry fixed01.json entry.json --stroke 5 --variant apex --yaw 8
    PYTHONPATH=src python scripts/replay_entry.py entry.json glyph_01.png entry.mp4 --still gesture.png
    PYTHONPATH=src python scripts/compare_entry.py old.json entry.json strong.json glyph_01.png comparison.png --roi 6 35 18 45

apex: modest compression, geometry: stronger longer laying, inset:
physical inward offset comparison. Local contact-body fit only; no
recognition or known history. On the 立 fifth stroke, actual pixel apex
(9,39), lower expansion (13,42), guide start (14,39); old predicted
contact (12.95,37.95) missed apex by about 4.1 image pixels. Initial
fixed ROI overlap 8/30 →16/30, IoU .267→.457; first 5 guide points
.484→.718 before the small yaw follow-on. Stronger compression produces
too much ink. A same-yaw recurrence on auto geometry windows shows
5-point IoU 立5 .375→.700, 立2 .667→.667, 形1 .400→.581, 形2 .375→.697;
名2 ambiguous direction rejected. Excess predicted ink increased.
Neither historical trajectory nor force/material parameters measured.
No physical mm conversion is available from this low-resolution crop.
