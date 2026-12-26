# Packed independent bristle constraint review
Experimental standalone solver, not the default brush model.
The previous JP40 rod solver is left intact.

* 63 independent hairs, each 6 nodes; radius = 0.009 times root bundle scale. Finite taper chosen from a deterministic scan rather than placing finite hairs at a common apex. Root offsets and individual long-outer/short-inner tip heights retained. Each capsule centerline pair between different hairs is separately audited by an exhaustive endpoint/interior segment distance computation.
* A simultaneous sparse Jacobian handles segment-length equalities, paper and capsule nonpenetration inequalities. Dual projected accelerated gradient with relinearization; no root degrees of freedom. Free-air vertical translation avoids premature numerical buckling. Bend restoration, paper friction and pair sliding remain approximations. Adaptive iterations reduce residuals, but no zero-penetration guarantee or material calibration.
* Normal reaction is a position-correction multiplier proxy divided by dt^2, not Newtons. The chosen root actuation trials reuse identical prior state and elapsed time. No claim of true prescribed force, velocity or true historical motion.
* Optional guide gain uses previous individual hair curves as compliant shape priors; this is a bias and is distinct from a free rod prediction. Individual guide spacing relieves dense contact. The reference does not replace the independently computed rods, and no source stroke data or dictionary order are modified.
* Free rods preserve constraints but lose paper contact; guide is needed for this experimental solver. Paper contact and finite capsule residuals persist; opt-in comparison only. Ink deposition is modeled and cannot be used as proof of real brush motion. The original full-glyph mask is a visual backdrop; only one matched stroke is simulated, with no per-pixel truth assignment.

Run:
```bash
PYTHONPATH=src python -m handstroke.packed_rods input.json output.json --sweeps 10 --inner 60 --guide-gain .08 --guide-packing .30 --adaptive
PYTHONPATH=src python scripts/audit_packed_rods.py output.json audit.json
PYTHONPATH=src python scripts/replay_packed_rods.py old.json free.json output.json original_crop.png comparison.mp4
```
Same normalized radius 0.0166392 px (diameter 0.0332784 px) at 315 capsules. Initial exhaustive pair count 48,825, closest separation 0.0404605 px, zero overlaps. Actual 53 frames: JP40 matching max pen .0332784, length error 9.835%, pull mean relative force-proxy error 39.47%; new packed guide max pen .00163525, length error .002083%, pull error 21.06%, no zero-reaction pull frames, 94 deposited pixels vs old 62. Exact final-frame audit max pen .001385 px, max plane violation .001151 px, so not converged/physically validated. Free variant final max pen .00007616 px and length error .004579%, but 25/28 pull frames with zero modeled reaction. These are normalized model comparisons, not real motion measurements. No global or default change.

Additional bounded 2-trial actuation variant: add `--force-trials 2`. Same 53-frame stroke, same radius, initial geometry and guide. Mean absolute pull reaction error 5.139%, 26/28 frames within 10% of target (2679.19 proxy), min/max 2330.87/2949.88; all pull frames contact. 49 total candidate trials over 28 frames. Solver substep max penetration .00165324 px and length error .00448056%; exhaustive final-frame maxima .00160717 px and .00071957% with plane violation .00130565 px. Predicted 91 ink pixels. This is a better review candidate, not calibrated bristle mechanics; nonzero residual and force-proxy dependence remain.
