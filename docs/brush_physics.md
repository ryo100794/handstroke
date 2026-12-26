# Vertical brush physical review (experimental)
The shaft axis is fixed to the paper normal. At first contact the root XY
position is fixed during vertical lowering, then compression is applied;
the diagonal root-plane motion is separate from shaft tilt. Existing
dictionary-matched guide coordinates/order are read without rewriting.
At a turning angle >=60 degrees the existing ordered path gets a candidate
light reduction of pressure, a short reposition, and diagonal re-press.
Fragment boundaries are unconfirmed; no invented centerline connection.

Model: image pixel displacements and normalized simulation time/load.
Normal force N=k_n*max(0,compression). An effective single bending mode
with tip q, root r, stiffness k, viscous coefficient c applies elastic force
k(r-q). If norm(force)<=mu_s*N the tip sticks; otherwise along r-q
the implicit overdamped slip increment is (k*|r-q|-mu_k*N)/(k+c/dt).
At zero load the tip relaxes by implicit Euler and leaves no contact.
k=kn=1, c=.16, mu_s=.45, mu_k=.28, dt=.08; no measurement/calibration or
physical SI scale. These are illustrative relative parameters. The
effective contact bundle radius expands with compression, and the contact
patch includes 45% of the shaft-to-tip bend. This is not a 3D finite
element simulation of separate hairs. The side animation is a schematic
of the simulated root and tip positions, not a solved 13-hair geometry.
The diagonal-entry amplitude is selected from three candidates via
observed source-local IoU, plus separately recorded NW/SE observed
ink evidence. It can remain zero when no improvement is seen.
No claim of actual historical motion, force or speed. Predicted ink does
not replace the observed graph or missing ink.

Run:
```sh
PYTHONPATH=src python -m handstroke.brush_physics ordered_contact.json physics.json --radius-mode compression
PYTHONPATH=src python scripts/replay_physics.py physics.json original_crop.png output.mp4
```
Requires ffmpeg/libx264, Pillow and NumPy. The renderer stamps the exact
saved physical/contact states and checks the raster prediction bytewise.
Display timing is visualization, not measured velocity. It does not
change recognised label or order. For sources without ground truth use
the normal fixed or automatic label distinction; this is model review.

Comparison on prior three matched Zhu Yunming samples: name 名 .701/.700,
stand 立 .715/.726, shape 形 .633/.658 (legacy-radius/compression-radius
physical model; previous nonphysical silhouette-fit .822/.778/.752);
new physical review does not supplant the old default. Static raster
alone cannot identify friction, stiffness, force or time independently.
