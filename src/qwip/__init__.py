"""qwip: Quality Water Index Polynomial for aquatic reflectance spectra."""

from .core import (
    NDI_BANDS,
    QWIP_COEF,
    WL_GRID,
    QWIPResult,
    avw_1nm,
    avw_multispectral,
    flag,
    ndi,
    qwip_poly,
    score,
    to_1nm,
)
from .sensors import SensorSpec, get_sensor, list_sensors, register_sensor

__all__ = [
    "NDI_BANDS", "QWIP_COEF", "WL_GRID", "QWIPResult",
    "avw_1nm", "avw_multispectral", "flag", "ndi", "qwip_poly", "score", "to_1nm",
    "SensorSpec", "get_sensor", "list_sensors", "register_sensor",
]
__version__ = "0.1.0"
