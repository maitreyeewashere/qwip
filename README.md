# qwip *(working title)*

QWIP stands for **Quality Water Index Polynomial** [1], a metric developed by Dierssen et al. (2022) for quality control of aquatic remote-sensing reflectance (Rrs) spectra.

## Background

QWIP tries to answer this question for a given water spectrum:

> **Is the overall shape of the reflectance spectrum plausible for the water it describes?**

For example, waters near a river mouth (where the river meets the ocean) are rich in sediment, which increases the share of red/brown wavelengths in the spectral shape. Similarly, green reflectance comes from a higher presence of phytoplankton. Clear open-ocean water, in comparison, is primarily blue, so a strong red or green influence in its spectral shape would more likely point to an artefact than to an actual characteristic of the water.

QWIP compares two numbers computed from the same spectrum:

- **Apparent Visible Wavelength (AVW):** the weighted harmonic mean of Rrs across 400-700 nm, producing a single representative "colour" value [2].
- **Normalized Difference Index (NDI):** a normalized difference of Rrs in the blue-green and red.

Across a wide range of real water types, NDI follows a smooth curve of AVW. The **QWIP score** is how far a spectrum sits above or below that curve. Spectra far from the curve are flagged for a closer look.

## This package

`qwip` works on plain NumPy arrays plus band wavelengths. It does not read satellite files and is not tied to any one sensor.

## Installation

```bash
pip install "git+https://github.com/maitreyeewashere/qwip.git"
```

## Quickstart

### Try the example notebook first

[`examples/quickstart.ipynb`](examples/quickstart.ipynb) walks through everything below on synthetic spectra. It needs no downloads and no accounts. The toy spectra are not real water, so the notebook is for learning how the tool behaves, not for results.

**In Colab:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/maitreyeewashere/qwip/blob/main/examples/quickstart.ipynb), then choose *Runtime > Run all*.

**On your own computer:**

```bash
pip install jupyterlab matplotlib "git+https://github.com/maitreyeewashere/qwip.git"
jupyter lab
```

Open `examples/quickstart.ipynb` (clone the repository or download the file) and run all cells from the top.

The notebook covers: scoring hyperspectral spectra, plotting them against the QWIP curve, the multispectral path for MODIS Aqua, what a blue-tail artefact does to a score, the error messages you get when input is wrong, adding your own sensor, and a cell where you can change the numbers and see what happens.

### Hyperspectral sensor (e.g. PACE OCI)

Your bands should cover 400-700 nm.

```python
import qwip

# rrs: array with the spectral axis last, e.g. (lat, lon, n_bands)
# wavelengths: 1-D array of band centers in nm
r = qwip.score(rrs, wavelengths)          # or qwip.score(rrs, wavelengths, "pace_oci")

r.avw     # Apparent Visible Wavelength (nm), shape (lat, lon)
r.ndi     # NDI(492, 665)
r.qwip    # QWIP score

bad = qwip.flag(r.qwip, threshold=0.2)    # True where |score| > 0.2
```

### Multispectral sensor (e.g. MODIS Aqua, VIIRS)

`qwip` first converts the raw sensor AVW to a hyperspectral-equivalent AVW using the polynomial from the NASA AVW ATBD [3], then scores it as above.

```python
import numpy as np
import qwip

print(qwip.list_sensors())                # ['aqua', 'pace_oci', 'viirs_jpss1', 'viirs_snpp']
bands = qwip.get_sensor("aqua").bands     # (412, 443, 469, 488, 531, 547, 555, 645, 667, 678)

# one 2-D array per band (e.g. the Rrs_412 ... Rrs_678 files), stacked on the LAST axis
rrs = np.stack([rrs_412, rrs_443, rrs_469, rrs_488, rrs_531,
                rrs_547, rrs_555, rrs_645, rrs_667, rrs_678], axis=-1)

r = qwip.score(rrs, bands, "aqua")
```

Extra bands in the input are ignored, and missing bands raise an error.

## Input requirements

- Atmospherically corrected water-leaving reflectance (Rrs). The score depends on spectral shape, so an overall scale factor cancels out, but you must mask land, cloud and glint yourself.
- Spectral axis last; any number of leading dimensions.
- Negative Rrs values are kept in the calculation, as in the paper. Mask them beforehand if you prefer NASA's convention of warning on negative Rrs.
- Hyperspectral input must cover 400-700 nm (within 5 nm at each end).

## Reading the score

- **Near 0:** the spectrum's NDI is what the QWIP curve predicts for its AVW.
- In the paper's training data (1,629 spectra, mostly optically deep water), 97.5% of scores fell within ±0.1 and 99.4% within ±0.2. The paper recommends additional screening for scores beyond ±0.2.
- What the paper found behind large scores: positive scores were often associated with a rising blue tail (consistent with residual surface-reflected skylight); negative scores with some optically shallow waters and with over-corrected, depressed blue.
- QWIP measures how unusual a spectrum is relative to its training data. It cannot see every problem (for example, bad spectra with a plausible shape can pass), and unusual but real water can be flagged.

## Registered sensors

| Name | Type | AVW bands (nm) | Source |
|---|---|---|---|
| `pace_oci` | hyperspectral | all, spline to 1 nm | NASA AVW ATBD v1.1 |
| `aqua` | multispectral | 412, 443, 469, 488, 531, 547, 555, 645, 667, 678 | ATBD Tables 1-2 |
| `viirs_snpp` | multispectral | 410, 443, 486, 551, 671 | ATBD Tables 1-2 |
| `viirs_jpss1` | multispectral | 411, 445, 489, 556, 667 | ATBD Tables 1-2 |

## Status and limitations

This is early-stage research software and is still in progress.

- The QWIP polynomial was fit to 1 nm hyperspectral data using NDI(492, 665). Using other band pairs would need a refit.
- **What has been checked so far:** the hyperspectral path against NASA's own `avw` variable in PACE OCI Level-3 data, and the polynomial against the published figure. The multispectral conversions have only been checked by sampling PACE spectra at each sensor's band centers, not on real Aqua or VIIRS data.
- **Multispectral AVW carries extra uncertainty.** The ATBD reports mean absolute errors of roughly 0.6-1.3 nm. In an initial turbid-water test (one PACE sample, AVW 520-583 nm) the converted AVW was biased by about +0.6 to +2 nm for Aqua and about -4 to -5 nm for VIIRS between 520 and 560 nm. At those AVW values, one nm is worth roughly 0.015-0.018 of QWIP score, so VIIRS scores can come out several hundredths too high. The paper itself relaxed the threshold from 0.2 to 0.3 for VIIRS.
- The VIIRS-JPSS1 conversion polynomial turns over near a raw AVW of 589 nm; do not trust it beyond that.
- Scores were not validated against in-situ spectra in this package.

## References

1. Dierssen, H. M., Vandermeulen, R. A., Barnes, B. B., Castagna, A., Knaeps, E., and Vanhellemont, Q. (2022). QWIP: A Quantitative Metric for Quality Control of Aquatic Reflectance Spectral Shape Using the Apparent Visible Wavelength. *Frontiers in Remote Sensing*, 3:869611. https://doi.org/10.3389/frsen.2022.869611
2. Vandermeulen, R. A., Mannino, A., Craig, S. E., and Werdell, P. J. (2020). 150 shades of green: Using the full spectrum of remote sensing reflectance to elucidate color shifts in the ocean. *Remote Sensing of Environment*, 247, 111900. https://doi.org/10.1016/j.rse.2020.111900
3. Vandermeulen, R. A. and Cetinic, I. (2024). *Apparent Visible Wavelength*, Algorithm Theoretical Basis Document v1.1. NASA Ocean Biology Processing Group. https://doi.org/10.5067/KAROCHG01RYJ
