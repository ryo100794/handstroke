# Force-held horizontal brush pull
After sharp initial contact and deep angled pressing, the shaft root
continues the observed displacement sequence from the completed press
position, without resetting hair tips or lifting to the guide. In an
optional smooth guide-alignment alternative, root offset decays over
travel and a small lead is introduced so that the side-contact body
follows the observed track. Both preserve the original ordered guide.

The reduced normal force law is 3*max(0,Z-g_eff) per hair, where g_eff
includes a geometric shortening correction 0.4*bend^2/(2*L) evaluated
from the immediately preceding tip state. At the final press step,
record actual modeled total force; solve monotone inverse for Z on each
following pull step. Previous tips are always continued. Bristle force
and friction, torsion, length-constrained contact/free curves are
recomputed. If the approximate force projection violates free length,
a minimal constraint-induced slip is explicitly flagged. This is an
uncalibrated reduced model, not a material measurement or continuum FEM.

On the same actual 立 fifth stroke with same root path, hold versus
release: target relative force721.9773. Hold pull721.977322642511..6669,
Z4.843..5.110px, median side length3.803..4.979px, tip advances25.138px;
zero length violations or constraint-induced slips. Release force89.4..254.6,
length0.833..2.278. Same root at entry end and first pull [13,42], held
tip [9,39] unchanged. Ink overlap held 20/52 pixels, release10/39;
guide-aligned retaining force gives61/64 pixels matching observed ink,
3 excess, but underfill remains. Alignment variant uses a different
root path so it is not an isolated force-only ablation. No actual force
units or historical brush behavior verified.

    PYTHONPATH=src python -m handstroke.force_hold_brush fixed01.json hold.json
    PYTHONPATH=src python -m handstroke.force_hold_brush fixed01.json release.json --release-control
    PYTHONPATH=src python -m handstroke.force_hold_brush fixed01.json aligned.json --guide-aligned
    PYTHONPATH=src python scripts/replay_force.py aligned.json glyph_01.png output.mp4
    PYTHONPATH=src python scripts/plot_force.py hold.json release.json glyph_01.png graph.png
