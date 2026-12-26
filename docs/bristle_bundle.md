# Tapered multi-hair brush contact review
This experimental review consumes actual ordered-contact JSON. It keeps
the dictionary-matched guide order/direction and the observed image and
does not replace the original recognition or reconstruction. A separate
command creates a simulation JSON:
```sh
PYTHONPATH=src python -m handstroke.bristle_bundle result.json bundle.json
PYTHONPATH=src python scripts/replay_bundle.py bundle.json source.png output.mp4 --static bundle.png
```
The 63 effective hairs are divided among 5 concentric sets. Outer hairs
are longest, and initial tips converge on a pointed locus; inner hair
ends terminate successively higher. Compression progressively brings
these ends into contact. For each hair, an independent Kelvin-Voigt
bending mode with k proportional to L^-3, viscosity proportional to
sqrt(k), local normal compression and static/dynamic Coulomb limits
determines stick or slip via implicit Euler. Compression also produces
a radially spreading effective contact target; the disk of each contacting
tip contributes to the predicted mask. There is no ink with zero load.
This is a reduced model, not a 3D beam FEM: the displayed individual
curves interpolate calculated anchor and endpoint coordinates; bundle
length, damping, friction and contact radii are uncalibrated normalized
hypotheses (length pixels, simulation time/load arbitrary). Exact material
properties and actual historical force/time cannot be inferred from an
image alone. No fabricated source ink is added.

Velocity profile: fixed-XY vertical lowering and compression, slow
diagonal entry, acceleration toward the middle of a long stroke,
deceleration before corners and at square stops, light unloading then
diagonal re-press, and either small diagonal end/reverse release or
tapered sweeping release based on observed end-width proxy. Actual dt
feeds the physical contact integration; speed factor changes dt but
not the same ordered positions and load schedule. The renderer displays
the actual XY displacement/dt and samples presentation time from dt.
The predicted raster is checked bytewise against the saved model.

Reference construction inspiration: Kumano brush association
https://www.kumanofude.or.jp/about-kumano-fude/how-to-make-shohitsu/
and Akashiya https://www.akashiya-fude.co.jp/narafude-koutei/.
The assumed rings and parameters are not a measured reconstruction of
any specific brush. On the saved 立 crop the old silhouette-fit IoU was
.778, first reduced model .715, proposed bundle .703; this is a physical
review for user correction, not evidence of higher silhouette accuracy.
