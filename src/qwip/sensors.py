"""Sensor registry.

A sensor is described by data, not code. Hyperspectral sensors (``bands=None``)
are interpolated to 1 nm and need no correction. Multispectral sensors carry
their AVW band centers and the polynomial that converts their raw AVW to a
hyperspectral-equivalent AVW.

Band centers and coefficients are transcribed from the NASA Apparent Visible
Wavelength ATBD v1.1 (Vandermeulen and Cetinic, 2024), Tables 1 and 2,
doi:10.5067/KAROCHG01RYJ. Coefficients are ordered c0..c5, highest power first,
so they can be passed straight to ``numpy.polyval``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class SensorSpec:
    name: str
    bands: Optional[Tuple[float, ...]] = None   # AVW band centers (nm); None = hyperspectral
    coef: Optional[Tuple[float, ...]] = None    # c0..c5 of the AVW conversion polynomial
    notes: str = ""

    def __post_init__(self):
        if (self.bands is None) != (self.coef is None):
            raise ValueError("bands and coef must both be given (multispectral) or both None (hyperspectral)")
        if self.coef is not None and len(self.coef) != 6:
            raise ValueError("coef must have 6 values (c0..c5)")

    @property
    def is_hyperspectral(self) -> bool:
        return self.bands is None

    def select_bands(self, wavelengths: Sequence[float], tol_nm: float = 10.0) -> np.ndarray:
        """Indices into ``wavelengths`` of this sensor's bands, in the sensor's band order."""
        if self.bands is None:
            raise ValueError(f"{self.name} is hyperspectral; it has no fixed band list")
        wl = np.asarray(wavelengths, float)
        idx, missing = [], []
        for b in self.bands:
            j = int(np.argmin(np.abs(wl - b)))
            if abs(wl[j] - b) > tol_nm:
                missing.append(b)
            idx.append(j)
        if missing:
            raise ValueError(
                f"{self.name}: no input band within {tol_nm} nm of {missing} nm "
                f"(input wavelengths: {np.round(wl, 1).tolist()})"
            )
        if len(set(idx)) != len(idx):
            raise ValueError(f"{self.name}: two sensor bands matched the same input band")
        return np.array(idx)


_REGISTRY: Dict[str, SensorSpec] = {}


def register_sensor(spec: SensorSpec, overwrite: bool = False) -> SensorSpec:
    if spec.name in _REGISTRY and not overwrite:
        raise ValueError(f"sensor '{spec.name}' already registered (use overwrite=True)")
    _REGISTRY[spec.name] = spec
    return spec


def get_sensor(name: str) -> SensorSpec:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown sensor '{name}'. Registered: {list_sensors()}") from None


def list_sensors() -> List[str]:
    return sorted(_REGISTRY)


# --- built-in sensors (NASA AVW ATBD v1.1, Tables 1 and 2) -------------------

register_sensor(SensorSpec(
    "pace_oci",
    notes="Hyperspectral: spline to 1 nm, no AVW correction (ATBD section 3.2).",
))

register_sensor(SensorSpec(
    "aqua",
    bands=(412, 443, 469, 488, 531, 547, 555, 645, 667, 678),
    coef=(5.3223151e-09, -1.3619239e-05, 1.3886726e-02,
          -7.0534823e+00, 1.7860303e+03, -1.8010144e+05),
    notes="MODIS-Aqua",
))

register_sensor(SensorSpec(
    "viirs_snpp",
    bands=(410, 443, 486, 551, 671),
    coef=(1.6399143e-09, -4.1496452e-06, 4.1742101e-03,
          -2.0901182e+00, 5.2296625e+02, -5.2094618e+04),
    notes="VIIRS on Suomi-NPP",
))

register_sensor(SensorSpec(
    "viirs_jpss1",
    bands=(411, 445, 489, 556, 667),
    coef=(3.8180817e-10, -1.1345956e-06, 1.2998933e-03,
          -7.2752517e-01, 2.0172126e+02, -2.1958504e+04),
    notes="VIIRS on JPSS-1 (NOAA-20)",
))
