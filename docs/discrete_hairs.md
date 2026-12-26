# Independent discrete hair rods (experimental, unresolved bulk convergence)
The prior bundle was not a simulation of interactions between hairs.
This review represents each hair by N independent nodes, root attached
to the vertical rotating shaft, segment lengths and two-segment bending
constraints, individually integrated velocity, paper plane nonpenetration
and friction. Hair-hair collisions are capsule pairs, with closest
segment coordinates and a normal position correction. Tangential
correction is capped by coefficient times penetration (PBD Coulomb
approximation). Finite friction is not rigid-body locking. No real
material calibration, continuum mechanics or exact force measurement.

The optional compliant reference is a per-hair spring toward the earlier
length-constrained curve shape, still allowing each hair's distinct
position/velocity and collisions. The reference is not empirical truth.
Matching mode selectively resolves non-overlapping severe pairs; fixed dt
and tip packing are experimental numerical controls. Plane reaction is a
PBD position-correction proxy. A feedback controller adjusts root height
during pull but has not achieved acceptable force tracking. Residual bulk
capsule penetration and length errors are explicitly reported, as are
isolated tests of pair contact resolution. Do not use as manufacturing/
robot actuation validation.

    PYTHONPATH=src python -m handstroke.discrete_hairs hold-aligned.json finite.json --mu .4 --iterations 14 --nodes 6 --tether .12 --substeps 3 --radius-ratio .009
    PYTHONPATH=src python scripts/replay_rods.py zero.json finite.json high.json source.png compare.mp4 --still compare.png --summary motion.json

On 63×6 nodes, early 6-iteration prototype was unfit (27% max length
error, almost full capsule overlap). Refined three force-guided
simulations at friction 0/.4/10: average actual relative tangential
displacement of final contacts in pull .412/.393/.205 px, predicted
85/84/86 ink pixels. Maximum residual capsule penetration equals one
diameter .0333px in all three, maximum relative segment errors
12.0/12.9/16.0%, paper plane constraint near numerical zero. Reaction
proxy ranges are wide, target not held; solver totals count iterations,
not physical collision events. The high-friction test is only a
near-no-slip comparison; not proof of monolithic behavior or correct
brush geometry. Actual observed input, labels and guide remain unchanged.

Fixed-dt matching experiment: 63×6, disjoint worst-contact pairs, small
tip packing, partial XY reference relaxation, finite mu=.4, length
error reduced to 9.84%, but residual maximum penetration still diameter
0.0333px; 95th-percentile penetration average 0.0264px and the mean
relative reaction error 39.5%. This is unresolved. Artificial cross-section
locked control holds each layer's offsets under rigid yaw: after removing
rigid translation/rotation, RMS relative tip movement about 1.8e-14px
versus .564/.550/.331px for zero/finite/high-friction free rods. Locking
produces 39% segment error and is intentionally nonphysical. The video
labels residual overlap explicitly; no claim of bulk nonpenetration.
