"""Core QWIP maths. Sensor-independent: takes arrays and wavelengths only.

Method: Dierssen et al. (2022), Front. Remote Sens. 3:869611.
  AVW   = sum(Rrs) / sum(Rrs / wavelength)            (Eq. 2, 400-700 nm, 1 nm)
  NDI   = (Rrs(665) - Rrs(492)) / (Rrs(665) + Rrs(492))   (Eq. 3)
  QWIP  = 4th-degree polynomial of AVW                (Eq. 4)
  score = NDI - QWIP(AVW)                             (Eq. 5)

The published polynomial was fit to 1 nm hyperspectral Rrs. Multispectral
input is converted to a hyperspectral-equivalent AVW first (see sensors.py).
Negative Rrs values are kept in the calculation, as in the paper.
"""

from __future__ import annotations

from typing import NamedTuple, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.interpolate import CubicSpline

from .sensors import SensorSpec, get_sensor

QWIP_COEF = np.array([-8.399885e-9, 1.715532e-5, -1.301670e-2, 4.357838e0, -5.449532e2])
WL_GRID = np.arange(400, 701, dtype=float)
NDI_BANDS: Tuple[float, float] = (492.0, 665.0)


class QWIPResult(NamedTuple):
    avw: np.ndarray    # hyperspectral-equivalent AVW (nm)
    ndi: np.ndarray    # NDI(492, 665) or the sensor's nearest bands
    qwip: np.ndarray   # QWIP score = NDI - QWIP(AVW)


def qwip_poly(avw):
    """The QWIP polynomial: expected NDI(492,665) for a given AVW (Eq. 4)."""
    return np.polyval(QWIP_COEF, avw)


def _sorted_wavelengths(rrs, wavelengths):
    rrs = np.asarray(rrs, dtype=float)
    wl = np.asarray(wavelengths, dtype=float)
    if wl.ndim != 1:
        raise ValueError("wavelengths must be 1-D")
    if rrs.shape[-1] != wl.size:
        raise ValueError(f"last axis of rrs has {rrs.shape[-1]} bands but {wl.size} wavelengths were given")
    order = np.argsort(wl)
    wl, rrs = wl[order], rrs[..., order]
    if np.any(np.diff(wl) <= 0):
        raise ValueError("wavelengths must be unique")
    return rrs, wl


def to_1nm(rrs, wavelengths, *, margin_nm: float = 5.0, edge_tol_nm: float = 5.0):
    """Cubic-spline spectra to a 1 nm grid, 400-700 nm.

    ``rrs`` has the spectral axis last. Bands outside 400-700 nm (plus a small
    margin for the spline) are ignored. Spectra containing NaN return all-NaN.
    """
    rrs, wl = _sorted_wavelengths(rrs, wavelengths)
    if wl[0] > 400 + edge_tol_nm or wl[-1] < 700 - edge_tol_nm:
        raise ValueError(
            f"bands span {wl[0]:.1f}-{wl[-1]:.1f} nm; need coverage of 400-700 nm "
            f"(within {edge_tol_nm} nm)"
        )
    keep = (wl >= 400 - margin_nm) & (wl <= 700 + margin_nm)
    wl, rrs = wl[keep], rrs[..., keep]
    if wl.size < 4:
        raise ValueError("need at least 4 bands within 400-700 nm to interpolate")

    lead = rrs.shape[:-1]
    flat = rrs.reshape(-1, wl.size)
    out = np.full((flat.shape[0], WL_GRID.size), np.nan)
    ok = np.isfinite(flat).all(axis=1)
    if ok.any():
        out[ok] = CubicSpline(wl, flat[ok], axis=1)(WL_GRID)
    return out.reshape(*lead, WL_GRID.size)


def avw_1nm(rrs_1nm):
    """AVW from spectra already on the 1 nm, 400-700 nm grid (Eq. 2)."""
    rrs_1nm = np.asarray(rrs_1nm, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return rrs_1nm.sum(axis=-1) / (rrs_1nm / WL_GRID).sum(axis=-1)


def avw_multispectral(rrs_at_bands, sensor: Union[str, SensorSpec]):
    """Hyperspectral-equivalent AVW from a multispectral sensor (ATBD Eqs. 1-2).

    ``rrs_at_bands`` must hold exactly the sensor's AVW bands, in the order of
    ``SensorSpec.bands``.
    """
    spec = get_sensor(sensor) if isinstance(sensor, str) else sensor
    if spec.is_hyperspectral:
        raise ValueError(f"{spec.name} is hyperspectral; use to_1nm + avw_1nm")
    r = np.asarray(rrs_at_bands, float)
    b = np.asarray(spec.bands, float)
    if r.shape[-1] != b.size:
        raise ValueError(f"{spec.name} needs {b.size} bands, got {r.shape[-1]}")
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = r.sum(axis=-1) / (r / b).sum(axis=-1)
    return np.polyval(spec.coef, raw)


def ndi(rrs_short, rrs_long):
    """Normalized difference index (long - short) / (long + short) (Eq. 3)."""
    a, b = np.asarray(rrs_short, float), np.asarray(rrs_long, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (b - a) / (b + a)


def _nearest_band(wl, target, tol_nm):
    j = int(np.argmin(np.abs(wl - target)))
    if abs(wl[j] - target) > tol_nm:
        raise ValueError(f"no band within {tol_nm} nm of {target} nm (nearest is {wl[j]:.1f} nm)")
    return j


def score(
    rrs,
    wavelengths: Sequence[float],
    sensor: Union[None, str, SensorSpec] = None,
    *,
    ndi_bands: Tuple[float, float] = NDI_BANDS,
    band_tol_nm: float = 10.0,
) -> QWIPResult:
    """QWIP score for spectra.

    Parameters
    ----------
    rrs : array (..., n_bands) of remote sensing reflectance, spectral axis last.
    wavelengths : band wavelengths in nm, length n_bands.
    sensor : None or a hyperspectral sensor -> spline to 1 nm, no correction.
             A multispectral sensor name/spec -> its AVW bands are selected from
             the input and the ATBD polynomial correction is applied.
    ndi_bands : target wavelengths for the NDI. The published polynomial is
             calibrated for (492, 665); other pairs need a refit.
    band_tol_nm : maximum distance between a target band and the nearest input band.
    """
    spec = get_sensor(sensor) if isinstance(sensor, str) else sensor
    rrs, wl = _sorted_wavelengths(rrs, wavelengths)

    if spec is None or spec.is_hyperspectral:
        r1 = to_1nm(rrs, wl)
        avw = avw_1nm(r1)
        i1, i2 = (int(round(b)) - 400 for b in ndi_bands)
        if not (0 <= i1 <= 300 and 0 <= i2 <= 300):
            raise ValueError("ndi_bands must lie within 400-700 nm")
        nd = ndi(r1[..., i1], r1[..., i2])
    else:
        idx = spec.select_bands(wl, band_tol_nm)
        avw = avw_multispectral(rrs[..., idx], spec)
        j1 = _nearest_band(wl, ndi_bands[0], band_tol_nm)
        j2 = _nearest_band(wl, ndi_bands[1], band_tol_nm)
        nd = ndi(rrs[..., j1], rrs[..., j2])

    return QWIPResult(avw, nd, nd - qwip_poly(avw))


def flag(qwip_score, threshold: float = 0.2):
    """True where |score| exceeds the threshold (the paper's initial screen is 0.2).

    NaN scores are not flagged (they mean "no valid spectrum", not "bad spectrum").
    """
    s = np.asarray(qwip_score, float)
    with np.errstate(invalid="ignore"):
        return np.abs(s) > threshold
