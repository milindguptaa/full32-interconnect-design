"""
UCIe Voltage Transfer Function (VTF) loss and crosstalk (Spec rev2.0, sec 5.7.1).

UCIe does NOT define loss/crosstalk as raw S-parameters. It defines them via a
Voltage Transfer Function that folds in the TX/RX terminations:

  Eq 5-1/5-2  L(f)  = 20*log10(Vr(f)/Vs(f))         (insertion loss, dB)
              L(0)  = 20*log10(Rrx/(Rtx+Rch+Rrx))    (~0 for unterminated)
  Eq 5-3      XT(f) = 10*log10( sum_{i=1..19} (Vai(f)/Vs(f))^2 )  (power sum)

with the VTF termination model Tx 25 ohm / 0.25 pF, Rx 0.2 pF.

This module is a pragmatic, clearly-flagged approximation suitable for the proxy:
we treat the surrogate's through term as Vr/Vs for loss and its coupling terms as
the aggressor Vai/Vs for crosstalk, applying a first-order Rx capacitive-loading
factor so both metrics respond to frequency consistently. The exact VTF needs the
full TX/RX circuit; swap `voltage_ratio` for a circuit-accurate version when the
real channel model is available (see CONFIRM notes).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Termination:
    """VTF termination model. UCIe rev2.0 5.7.1 (Tx 25 ohm/0.25 pF, Rx 0.2 pF)."""

    r_tx: float = 25.0       # ohm   - UCIe 5.7.1
    c_tx: float = 0.25e-12   # F     - UCIe 5.7.1
    c_rx: float = 0.2e-12    # F     - UCIe 5.7.1
    r_rx: float = 1.0e6      # ohm   - high-Z VTF method (CONFIRM exact value)


def to_hz(frequency: np.ndarray) -> np.ndarray:
    """Normalize a frequency grid to Hz (dataset may store GHz)."""
    frequency = np.asarray(frequency, dtype=float)
    if frequency.size and np.nanmax(frequency) < 1.0e6:  # looks like GHz
        return frequency * 1.0e9
    return frequency


def nyquist_hz(data_rate_gt_s: float) -> float:
    """Nyquist frequency fN = data_rate / 2 (GT/s -> Hz)."""
    return 0.5 * data_rate_gt_s * 1.0e9


def _rx_factor(freq_hz: np.ndarray, term: Termination) -> np.ndarray:
    """First-order capacitive loading at the receiver, |1/(1+jwRC)|.

    Uses the source resistance as the effective driving impedance. Approximation
    of the VTF termination effect (CONFIRM against the full circuit).
    """
    w = 2.0 * np.pi * np.asarray(freq_hz, dtype=float)
    return np.abs(1.0 / (1.0 + 1j * w * term.r_tx * term.c_rx))


def voltage_ratio(s_param: np.ndarray, freq_hz: np.ndarray, term: Termination) -> np.ndarray:
    """|V/Vs| for a given S-parameter spectrum under the termination model."""
    return np.abs(np.asarray(s_param)) * _rx_factor(freq_hz, term)


def vtf_loss_db(through_s: np.ndarray, freq_hz: np.ndarray, term: Termination) -> np.ndarray:
    """VTF loss L(f) in dB from the through (transmission) term."""
    h = voltage_ratio(through_s, freq_hz, term)
    return 20.0 * np.log10(np.maximum(h, 1e-12))


def vtf_crosstalk_db(
    aggressor_couplings: list[np.ndarray], freq_hz: np.ndarray, term: Termination
) -> np.ndarray:
    """VTF crosstalk XT(f) in dB: power sum of aggressor voltage ratios (Eq 5-3)."""
    if not aggressor_couplings:
        return np.full(np.asarray(freq_hz).shape, -300.0)
    psum = np.zeros(np.asarray(freq_hz).shape, dtype=float)
    for s in aggressor_couplings:
        psum += voltage_ratio(s, freq_hz, term) ** 2
    return 10.0 * np.log10(np.maximum(psum, 1e-30))


def value_at(freq_hz: np.ndarray, values: np.ndarray, f_target_hz: float) -> float:
    """Interpolate a per-frequency metric at a target frequency (e.g. fN)."""
    freq_hz = np.asarray(freq_hz, dtype=float)
    values = np.asarray(values, dtype=float)
    order = np.argsort(freq_hz)
    return float(np.interp(f_target_hz, freq_hz[order], values[order]))
