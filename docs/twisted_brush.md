# Twist-assisted line width review
The user requests twist while pulling right to move the hair tip upward
and adjust stroke width. This standalone comparison adds yaw about the
vertical shaft (not shaft tilt) to the previous pinned-entry model. In
image coordinates +x is right, +y down; positive yaw rotates +x to -y.
Each hair anchor and undeformed tip offset are rotated by R(yaw).
A reduced torsion/bend cross-coupling adds elastic target displacement
0.8*(R-I)*(root-previous_tip), so the tip is only moved if the actual
Coulomb/viscous solve permits it; the same stick-slip law is used. The
normal compression remains the same, and the contact-body laying
direction/length and transverse anchor projection are recalculated.
This is a phenomenological low-dimensional coupling, not measured
torsional stiffness or beam FEM. Relative units and shape parameters
are uncalibrated. Without calibration static ink cannot establish true
torque or yaw.

On prior fixed-label 立 fifth stroke, identical root path, pressure,
time-step schedule and entry/exit states, the sine yaw ramp during pull
from 0 to 8 degrees and back to 0 gives mean upward hair-tip shift
-0.167 px vs zero, inverse gives +0.166 px. At maximum yaw -0.273/+0.266
px. Cumulative vertical ink width on central x18..34 columns:
3.294/3.529/3.941 pixels (0/+8/-8). Instantaneous widths virtually
unchanged (mean 3.405/3.405/3.399), hence the changed swept position is
the reason for thicker accumulated ink. Both signs widen this particular
sample, not a universal guarantee. This is one brush glyph, not a
calibrated optimization. Initial pinned sharp tip retained, zero yaw
exactly reduces to prior directional-body model. Simulated ink remains
separate from the source graph and dictionary order.

```sh
PYTHONPATH=src python -m handstroke.twisted_brush fixed01.json yaw0.json --stroke 5 --yaw 0
PYTHONPATH=src python -m handstroke.twisted_brush fixed01.json yaw8.json --stroke 5 --yaw 8
PYTHONPATH=src python -m handstroke.twisted_brush fixed01.json yawm8.json --stroke 5 --yaw -8
PYTHONPATH=src python scripts/replay_twist.py yaw0.json yaw8.json yawm8.json glyph_01.png twist.mp4 --still twist.png
```
The replay checks the accumulated predicted raster exactly for each
of the three inputs. Side-view curves are interpolation of simulated
anchor and contact endpoints, not a solved material continuum.
