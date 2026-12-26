# Directional pinned brush tip review
The user correction distinguishes a vertical shaft from stationary
compression: after the sharp outer hair tips reach the left-up start
point, the shaft moves diagonally in XY while descending in Z.
The tip may stick while the root moves. Compared with the radial-bundle
review, the undeformed target is now the tapered point, with no radial
splay. Each contacting hair uses normal compression force N=3*e
(relative units) and Coulomb/viscous elastic mode; the higher uncalibrated
normal stiffness permits static hold during initial diagonal compression.
A directional laid contact segment is bounded by the calculated bend
and compression, widening from the sharply tapered endpoint toward its
body. An optional transverse body coefficient projects the anchor along
the normal to the direction of bending; it spreads the contact body only,
not the tip. It is a reduced contact-shape proxy, not a continuum FEM.
Sixfold raster supersampling represents contact smaller than a pixel.

Usage:
```sh
PYTHONPATH=src python -m handstroke.directional_brush fixed01.json horizontal.json --stroke 5
PYTHONPATH=src python scripts/replay_directional.py horizontal.json glyph_01.png output.mp4 --still comparison.png
```
Optional `--body-spread .8 --fit-entry` compares source-only northwest
support candidate offsets. This isn't a confirmed start identity, and no
label is used in selecting the offset. The strokes and observed centerline
are unchanged. No source ink is fabricated or lost; simulated deposition
is a separate review mask, and true historic brush dynamics remain unknown.

On the prior立 fifth stroke, first contact area .111px² (tip radius .140px),
then the root translates 1.479px simultaneously with compression
.083→1.969px. Outer tip mean displacement remained exactly zero,
24/24 outer hairs sticking through the entire initial press, normalized
load 5.99→234.11. Final contact area 1.889px², optional directional body
6.111px², same pinned tip. Total single-stroke predicted black pixels
32→94 with the optional body spread. Source local NW review selected
.8 radii (other candidates .45,1.2,1.6); source support under tip must
not be confused with historical order/position truth. Real paper,
brush material calibration and stroke boundary are still unverified.
