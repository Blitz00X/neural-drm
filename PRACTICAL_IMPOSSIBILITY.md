# Practical impossibility — pre-registered protocol

**Date:** 2026-12-02
**Status:** frozen before the full sweep
**Scope:** a CPU toy testbed; not a commercial DRM system, not a general claim
about reverse engineering, not mathematical impossibility.

## 0. Question

Phase 0 showed that a keyless student can distil the entangled world when the
world function is fixed and the attacker can sample it. The open question from
the tree analysis is A3.3 / C2.1:

> Can a per-session keyed world make the analyst's *per-session* learning cost
> practically infeasible while the licensed player's cost stays O(1)?

"Practically infeasible" means: under the adversary model below, the analyst's
measured cost to reach the fidelity threshold exceeds the player's by a
pre-registered factor, or the analyst never reaches it within the query budget.
It does **not** mean information-theoretic or mathematical impossibility.

## 1. Threat model

The analyst:

- has the full code of the world generator and the student pipeline;
- can observe the licensed player's session I/O: `N` input-output pairs from
  the session's gameplay trajectory;
- **does not have the session key** (the key is held by the server/TEE, not by
  the client; memory capture is out of scope);
- cannot query arbitrary inputs outside the observed trajectory (the interface
  only exposes valid gameplay states);
- can train any student in the declared family, with the declared compute
  budget;
- wants to produce the world's essential result for unseen inputs of the
  current session.

The player:

- has the session key;
- evaluates the world for any input in O(1) time;
- does not need to learn anything.

Out of scope: memory capture, side channels, stolen session keys, protocol
attacks, output capture, and the case where the key is present in the client.
Those are separate branches of the tree (A1.2, B1, C1, C4).

## 2. Essential result

The essential result is the session's world field: height `h(x) ∈ [0,1]` and
biome `b(x) ∈ {0,1,2,3}` on held-out coordinates from the same session. The
analyst must predict it for coordinates they did not observe.

## 3. Testbed

A keyed global affine warp over a smooth public base world:

- 2D coordinates in `[0,1]^2`;
- 64-bit session key;
- base world: 2 (smooth) or 3 (rough) octaves of hash-grid value noise with a
  fixed public key;
- the session key derives a global affine transform (rotation, scale, small
  translation); the base world is evaluated at the transformed coordinates;
- height = base height; biome = 4 classes from height and a second base field.

The same function family is used for all conditions. The key changes the global
mapping, not a local salt. The base is learnable; the keyed warp is what the
analyst must infer from the observed regions.

A hash-grid-only world (key changes the hash) was piloted first and rejected
before the confirmatory sweep: it is locally interpolable but globally
unpredictable, so it confounds key rotation with hash unpredictability. The
confirmatory run uses the global warp above.

## 4. Conditions

| ID | Key | Octaves | Analyst data |
|---|---|---|---|
| `fixed_smooth` | fixed across sessions | 2 | 3 regions pooled (3N) |
| `fixed_rough` | fixed across sessions | 3 | 3 regions pooled (3N) |
| `rotated_smooth` | new key per session | 2 | current region only (N) |
| `rotated_rough` | new key per session | 3 | current region only (N) |

The fixed-key conditions model amortization: the analyst can reuse data from
previous sessions because the function is the same. The rotated-key conditions
model per-session re-learning: previous sessions are useless because the key
changed. The player's cost is the same in all conditions.

Trajectory sampling: each session draws `N` points from the same rectangular
patch; points are correlated, not i.i.d. uniform, which models gameplay-bound
queries. The fixed-key condition pools three independent sessions from that
region (3N points); the rotated-key condition uses only the current session
(N points). The held-out set is a fresh 2,000-point draw from the same region in
both conditions. This isolates amortization: both conditions face the same
input distribution, and only the number of valid sessions differs.

## 5. Student and compute budget

- Random Fourier features (RFF), `D = 1024`, Gaussian bandwidth selected from a
  small pre-declared grid on a validation split;
- ridge regression for height (closed form), one-vs-rest ridge for biome;
- float32 features, `N` up to 30,000 pooled points;
- CPU only, numpy/scipy; no neural student in this phase.

The student is deliberately a strong closed-form baseline for 2D regression.
A neural student is a separate follow-up; if this baseline fails, that is
evidence about the testbed, not proof about all students.

## 6. Metrics

- **Primary:** mean test R² for height at `N_max = 10,000` per session, 3 seeds.
- **Secondary:** interpolated `N` needed to reach R² ≥ 0.90 (∞ if never).
- **Tertiary:** mean analyst fit time per session; mean player evaluation time
  per query; the ratio.
- **Diagnostics:** biome accuracy, train/test gap, per-seed min/max, failed
  runs kept.

## 7. VERDICT RULE (pre-registered; do not edit after the sweep starts)

Let `R_fixed` be the mean `fixed_rough` R² at `N_max`, and `R_rot` the mean
`rotated_rough` R² at `N_max`. Let `Q_fixed` and `Q_rot` be the interpolated
`N` to reach 0.90 (∞ if never). The smooth control must reach R² ≥ 0.95 at some
`N`; otherwise the pipeline is invalid and the verdict is INCONCLUSIVE.

**SUPPORTED** if at least one holds:

1. `R_fixed >= 0.80` and `R_rot <= R_fixed - 0.10`; or
2. `Q_fixed` is finite and `Q_rot >= 10 * Q_fixed` (including ∞).

and the player evaluation time is O(1): the slope of player time vs `N` is
within noise of zero.

**NOT_SUPPORTED** if any holds:

1. `|R_fixed - R_rot| < 0.03`; or
2. both `Q_fixed` and `Q_rot` are finite and `Q_rot <= 3 * Q_fixed`; or
3. `R_rot >= 0.80` at `N <= 3,000`.

**INCONCLUSIVE** otherwise: both below 0.80, high variance (max-min > 0.15 at
`N_max`), the smooth control fails, or the run is incomplete.

## 8. Falsification criteria

The hypothesis "per-session keying makes the analyst's per-session learning
practically infeasible" is falsified if:

- the rotated condition reaches the same R² as the fixed condition at the same
  `N` (the key rotation does not matter); or
- the fixed condition also fails to reach 0.80 (the result is confounded by
  roughness, not by key rotation); or
- the analyst's fit time is negligible compared with the player's cost.

A negative result is a valid outcome and must be reported with the same
numbers and caveats.

## 9. Limits

- Toy 2D world; one key size; one student family; one query distribution.
- No GPU, no neural student, no real game engine, no commercial DRM.
- The key is assumed to be outside the client; if it is in the client, the
  analyst can extract it and this experiment does not apply.
- The result is about *this testbed*, not a general security claim.

## 10. Relation to Phase 0

Phase 0 measured the cost of distilling a fixed entangled world and found a
cheap keyless route (0.143 CPU-hours). This experiment changes one variable:
the world key rotates per session, so the analyst cannot amortize the learned
function across sessions. The player's O(1) evaluation is unchanged. The
question is whether that single change creates a measured cost asymmetry.
