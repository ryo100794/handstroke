# Length-constrained side-contact brush entry (experimental)
From the actual source-ink apex, hold the sharp hair tip with dry
friction while moving the vertical shaft toward the observed down-right
expansion and increasing Z compression. The previous model used a
heuristic contact segment proportional to compression. Here each hair
has a calculated paper-side segment and a free curved span, with the
free span tangent to the paper. The largest segment is solved with
a numerical arc-length upper bound from the hair free length. Each hair
exports its paper-side length, free arc length, total curve length,
length-bound flag, actual 3D samples and contact force proxy. No ink
comes from the above-paper span. The curve is a geometric reduced
constraint, not a finite-element beam solve; material properties and
time/load units are not calibrated.

Coherence couples side contact direction towards the common root-to-tip
bend while still using each distinct actual rotated anchor for the
above-paper free curve. Paper segment is limited by actual bend distance,
so first touching remains fine and the later diagonal contact extends
as the root moves. A small taper on individual hair segments, rather
than a large circle or overall radial splay, produces the contact mask.
Prior guide positions and yaw during pull remain unchanged.

    PYTHONPATH=src python -m handstroke.laid_brush fixed01.json deep.json --cohesion .8
    PYTHONPATH=src python scripts/replay_laid.py deep.json glyph_01.png deep.mp4 --still deep.png
    PYTHONPATH=src python scripts/compare_laid.py old.json coherent.json deep-only.json glyph_01.png compare.png

On 立 fifth stroke observed apex→lower edge distance 5 pixels, JP37
median laid outer length 2.935px; deep press now compression 4.907px and
median 4.837px maximum4.944px, outer tip movement0. All 17 computed
entry contact/transition frames of the coherent candidate respect hair
length constraints. Initial contact area 0.333px² at sharpening cap.
Fixed original local ROI: prior IoU .457 initial / .711 early five points;
deep-only .404/.580 due excess ink; coherent .500/.818, excess first
5→0 and early five 8→3, missing early five3 unchanged. This is a
single development crop, not measured correctness of the true gesture;
one must not infer a universal calibrated brush response. No actual
historical motion, material stiffness, force, or mm scale is observed.
