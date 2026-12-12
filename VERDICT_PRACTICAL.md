VERDICT: NOT_SUPPORTED

# Practical impossibility — verdict

**Date:** 2026-12-02<br>
**Protocol:** `PRACTICAL_IMPOSSIBILITY.md` (pre-registered)<br>
**Scope:** toy 2D testbed; not a general DRM claim, not mathematical impossibility.

## Result

Both groups predicted fresh points in the same small patch accurately. The original claim that these scores established recovery across the whole map was too strong. The December 12 follow-up tests that separately.

## Measured mean test R² (height; 3 seeds)

| condition | N=100 | N=300 | N=1000 | N=3000 | N=10000 |
|---|---:|---:|---:|---:|---:|
| fixed_smooth | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| fixed_rough | 0.9997 | 0.9999 | 0.9999 | 0.9999 | 0.9999 |
| rotated_smooth | 0.9999 | 0.9999 | 1.0000 | 1.0000 | 1.0000 |
| rotated_rough | 0.9987 | 0.9996 | 0.9999 | 0.9999 | 0.9999 |

## Verdict inputs

- `R_fixed` (fixed_rough, N=10,000): **0.9999**
- `R_rot` (rotated_rough, N=10,000): **0.9999**
- `Q_fixed` (first N reaching R² >= 0.90): **100**
- `Q_rot` (first N reaching R² >= 0.90): **100**
- smooth control max mean R²: **1.0000**

Rule applied: |R_fixed - R_rot| < 0.03; Q_rot <= 3 * Q_fixed; rotated_rough reaches 0.80 at N <= 3,000.

## Interpretation updated on 12 December 2026

Both training and evaluation drew uniform samples from patch A. The fixed group pooled three draws from that patch. The rotated group used one. The run used 768 random features, although the plan listed 1,024. Rotated maps and test draws also changed with the sample budget.

In the [paired follow-up](studies/transfer/README.md), a generic learner and a model given the public terrain produced very different predictions outside A. This verdict applies only to within-patch prediction.

## Evidence

- `results/practical_impossibility/sweep/summary.json`
- `results/practical_impossibility/sweep/metrics.csv`
- `results/practical_impossibility/sweep_unstable_pilot/` (numerical-instability pilot, kept)
- `results/practical_impossibility/smoke_same_region_pilot/` (pilot)
