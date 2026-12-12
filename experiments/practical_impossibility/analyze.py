"""Analyze the practical-impossibility sweep and write VERDICT_PRACTICAL.md."""

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUMMARY = ROOT / "results/practical_impossibility/sweep/summary.json"
OUT = ROOT / "VERDICT_PRACTICAL.md"

CONDITIONS = ["fixed_smooth", "fixed_rough", "rotated_smooth", "rotated_rough"]
NS = [100, 300, 1000, 3000, 10000]


def mean_r2(groups, cond, n):
    rec = groups.get(f"{cond}|{n}")
    return None if rec is None else rec.get("r2_mean")


def q_at(groups, cond, threshold=0.90):
    """Smallest ladder N whose mean R2 reaches threshold; None if never."""
    for n in NS:
        v = mean_r2(groups, cond, n)
        if v is not None and v >= threshold:
            return n
    return None


def fmt(v, digits=4):
    return "n/a" if v is None else f"{v:.{digits}f}"


def main():
    data = json.loads(SUMMARY.read_text())
    groups = data["groups"]

    r_fixed = mean_r2(groups, "fixed_rough", 10000)
    r_rot = mean_r2(groups, "rotated_rough", 10000)
    q_fixed = q_at(groups, "fixed_rough")
    q_rot = q_at(groups, "rotated_rough")
    smooth_max = max(
        v
        for n in NS
        for v in [mean_r2(groups, "fixed_smooth", n)]
        if v is not None
    )

    supported = False
    not_supported = False
    reasons = []
    if r_fixed is not None and r_rot is not None and r_fixed >= 0.80 and r_rot <= r_fixed - 0.10:
        supported = True
        reasons.append("fixed_rough >= 0.80 and rotated_rough <= fixed_rough - 0.10")
    if q_fixed is not None and (q_rot is None or q_rot >= 10 * q_fixed):
        supported = True
        reasons.append("Q_rot >= 10 * Q_fixed")
    if not supported:
        if r_fixed is not None and r_rot is not None and abs(r_fixed - r_rot) < 0.03:
            not_supported = True
            reasons.append("|R_fixed - R_rot| < 0.03")
        if q_fixed is not None and q_rot is not None and q_rot <= 3 * q_fixed:
            not_supported = True
            reasons.append("Q_rot <= 3 * Q_fixed")
        if q_rot is not None and q_rot <= 3000 and r_rot is not None and r_rot >= 0.80:
            not_supported = True
            reasons.append("rotated_rough reaches 0.80 at N <= 3,000")

    if smooth_max is None or smooth_max < 0.95:
        verdict = "INCONCLUSIVE"
        reasons = ["smooth control did not reach R2 >= 0.95"]
    elif supported:
        verdict = "SUPPORTED"
    elif not_supported:
        verdict = "NOT_SUPPORTED"
    else:
        verdict = "INCONCLUSIVE"

    lines = []
    lines.append(f"VERDICT: {verdict}")
    lines.append("")
    lines.append("# Practical impossibility — verdict")
    lines.append("")
    lines.append("**Date:** 2026-12-02<br>")
    lines.append("**Protocol:** `PRACTICAL_IMPOSSIBILITY.md` (pre-registered)<br>")
    lines.append("**Scope:** toy 2D testbed; not a general DRM claim, not mathematical impossibility.")
    lines.append("")
    lines.append("## Result")
    lines.append("")
    lines.append(
        "Both groups predicted fresh points in the same small patch accurately. "
        "The original claim that these scores established recovery across the "
        "whole map was too strong. The December 12 follow-up tests that separately."
    )
    lines.append("")
    lines.append("## Measured mean test R² (height; 3 seeds)")
    lines.append("")
    header = "| condition | " + " | ".join(f"N={n}" for n in NS) + " |"
    sep = "|---|" + "---:|" * len(NS)
    lines.append(header)
    lines.append(sep)
    for cond in CONDITIONS:
        row = [cond] + [fmt(mean_r2(groups, cond, n)) for n in NS]
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    lines.append("## Verdict inputs")
    lines.append("")
    lines.append(f"- `R_fixed` (fixed_rough, N=10,000): **{fmt(r_fixed)}**")
    lines.append(f"- `R_rot` (rotated_rough, N=10,000): **{fmt(r_rot)}**")
    lines.append(f"- `Q_fixed` (first N reaching R² >= 0.90): **{q_fixed if q_fixed is not None else 'never'}**")
    lines.append(f"- `Q_rot` (first N reaching R² >= 0.90): **{q_rot if q_rot is not None else 'never'}**")
    lines.append(f"- smooth control max mean R²: **{fmt(smooth_max)}**")
    lines.append("")
    lines.append("Rule applied: " + "; ".join(reasons) + ".")
    lines.append("")
    lines.extend([
        "## Interpretation updated on 12 December 2026", "",
        "Both training and evaluation drew uniform samples from patch A. "
        "The fixed group pooled three draws from that patch. The rotated group "
        "used one. The run used 768 random features, although the plan listed 1,024. "
        "Rotated maps and test draws also changed with the sample budget.", "",
        "In the [paired follow-up](studies/transfer/README.md), a generic learner "
        "and a model given the public terrain produced very different predictions "
        "outside A. This verdict applies only to within-patch prediction.", "",
    ])
    lines.append("## Evidence")
    lines.append("")
    lines.append(f"- `{SUMMARY.relative_to(ROOT)}`")
    lines.append("- `results/practical_impossibility/sweep/metrics.csv`")
    lines.append("- `results/practical_impossibility/sweep_unstable_pilot/` (numerical-instability pilot, kept)")
    lines.append("- `results/practical_impossibility/smoke_same_region_pilot/` (pilot)")
    lines.append("")
    OUT.write_text("\n".join(lines))
    print(f"wrote {OUT}")
    print(f"verdict={verdict} reasons={reasons}")


if __name__ == "__main__":
    main()
