"""
UCIe spec limits used as the layout's pass/fail gate (Spec rev2.0).

Feasibility is the VTF loss-crosstalk mask evaluated at the Nyquist frequency
(Table 5-11), which judges loss and crosstalk JOINTLY via a segmented line in the
loss-crosstalk plane:

  Data rate    VTF Loss        VTF Crosstalk
  4-16 GT/s    L(fN) > -3 dB   XT(fN) < 1.5*L(fN) - 21.5  AND  XT(fN) < -23 dB
  24,32 GT/s   L(fN) > -5 dB   XT(fN) < 1.5*L(fN) - 19    AND  XT(fN) < -24 dB

The crosstalk mask is flat DC->fN; the loss mask is linear DC->fN (5.7.2.1). The
eye-opening requirement (Table 5-10) is the higher-level compliance gate; the
proxy does not run a statistical eye, so eye limits are recorded for reference but
not enforced here (CONFIRM: enforce once a channel/eye simulator is available).

Physical minimums (bump pitch) come from the Advanced Package bump maps (5.7.2.2).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class MaskRow:
    """One Table 5-11 row: loss floor and the two crosstalk constraint lines."""

    loss_min_db: float       # L(fN) must be > this
    xt_slope: float          # XT(fN) < slope*L(fN) + intercept
    xt_intercept: float
    xt_cap_db: float         # XT(fN) < this (flat cap)


# UCIe rev2.0 Table 5-11 (Advanced Package, VTF method; Tx 25 ohm/0.25 pF, Rx 0.2 pF).
TABLE_5_11: dict[str, MaskRow] = {
    "low": MaskRow(loss_min_db=-3.0, xt_slope=1.5, xt_intercept=-21.5, xt_cap_db=-23.0),   # 4-16 GT/s
    "high": MaskRow(loss_min_db=-5.0, xt_slope=1.5, xt_intercept=-19.0, xt_cap_db=-24.0),  # 24,32 GT/s
}

# UCIe rev2.0 Table 5-10 eye requirements (reference only; not enforced on proxy).
EYE_REQUIREMENTS = {
    "low": {"eye_height_mv": 40.0, "eye_width_ui": 0.75},   # 4,8,12,16 GT/s
    "high": {"eye_height_mv": 40.0, "eye_width_ui": 0.65},  # 24,32 GT/s
}


def mask_row_for(data_rate_gt_s: float) -> MaskRow:
    return TABLE_5_11["high"] if data_rate_gt_s >= 24.0 else TABLE_5_11["low"]


@dataclass(frozen=True)
class UCIeLimits:
    """Spec limits applied to a proposed layout."""

    data_rate_gt_s: float = 32.0
    # Advanced Package micro-bump pitch range, UCIe rev2.0 5.7.2.2 (25-55 um).
    bump_pitch_min_um: float = 25.0
    bump_pitch_max_um: float = 55.0
    # Minimum edge-to-edge trace spacing (CONFIRM: not a single spec scalar;
    # placeholder guardrail so proposals stay manufacturable).
    trace_spacing_min_um: float = 2.0

    @property
    def mask(self) -> MaskRow:
        return mask_row_for(self.data_rate_gt_s)

    def mask_violation(self, l_fn_db: float, xt_fn_db: float) -> dict[str, float]:
        """Signed amount each Table 5-11 constraint is violated (>0 = failing)."""
        m = self.mask
        return {
            "loss": m.loss_min_db - l_fn_db,                       # need L > loss_min
            "xt_line": xt_fn_db - (m.xt_slope * l_fn_db + m.xt_intercept),
            "xt_cap": xt_fn_db - m.xt_cap_db,
        }

    def physical_violation(self, layout) -> dict[str, float]:
        """Manufacturability guardrails (>0 = failing)."""
        return {
            "bump_pitch_lo": self.bump_pitch_min_um - layout.bump_pitch,
            "bump_pitch_hi": layout.bump_pitch - self.bump_pitch_max_um,
            "spacing_min": self.trace_spacing_min_um - layout.trace_spacing,
        }

    def check(self, layout, l_fn_db: float, xt_fn_db: float) -> dict[str, float]:
        """All per-rule violations for a layout (>0 = failing)."""
        v = self.mask_violation(l_fn_db, xt_fn_db)
        v.update(self.physical_violation(layout))
        return v
