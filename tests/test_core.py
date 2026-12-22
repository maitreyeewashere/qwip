import numpy as np
import pytest

import qwip
from qwip import core, sensors


def synth(wl, peak=560.0, width=70.0, amp=0.01, floor=0.001):
    """Smooth water-like spectrum: one green-ish peak on a small floor."""
    wl = np.asarray(wl, float)
    return floor + amp * np.exp(-(((wl - peak) / width) ** 2))


HYPER_WL = np.arange(380.0, 721.0, 5.0)


# ---- polynomial -------------------------------------------------------------

def test_polynomial_reference_values():
    # Values read off Figure 4A of Dierssen et al. (2022)
    np.testing.assert_allclose(qwip.qwip_poly(440.0), -1.015, atol=0.005)
    np.testing.assert_allclose(qwip.qwip_poly(480.0), -0.898, atol=0.005)
    np.testing.assert_allclose(qwip.qwip_poly(560.0), 0.061, atol=0.005)
    np.testing.assert_allclose(qwip.qwip_poly(600.0), 0.662, atol=0.005)


# ---- AVW ---------------------------------------------------------------------

def test_flat_spectrum_avw_is_harmonic_mean_of_grid():
    r1 = np.full(core.WL_GRID.size, 0.005)
    expected = core.WL_GRID.size / np.sum(1.0 / core.WL_GRID)
    np.testing.assert_allclose(qwip.avw_1nm(r1), expected, rtol=1e-12)


def test_avw_tracks_spectral_peak():
    a1 = qwip.avw_1nm(qwip.to_1nm(synth(HYPER_WL, peak=480), HYPER_WL))
    a2 = qwip.avw_1nm(qwip.to_1nm(synth(HYPER_WL, peak=580), HYPER_WL))
    assert a1 < a2 and a1 < 520 and a2 > 540


# ---- hyperspectral score -----------------------------------------------------

def _score_at_spacing(step):
    wl = np.arange(380.0, 721.0, step)
    return qwip.score(synth(wl), wl)


def test_score_is_stable_across_spectral_resolution():
    ref = _score_at_spacing(1.0)
    for step in (2.5, 5.0, 10.0):
        r = _score_at_spacing(step)
        assert abs(r.avw - ref.avw) < 0.2, step
        assert abs(r.qwip - ref.qwip) < 0.01, step


def test_score_formula_matches_manual_calculation():
    r = qwip.score(synth(HYPER_WL), HYPER_WL)
    r1 = qwip.to_1nm(synth(HYPER_WL), HYPER_WL)
    nd = (r1[665 - 400] - r1[492 - 400]) / (r1[665 - 400] + r1[492 - 400])
    np.testing.assert_allclose(r.ndi, nd)
    np.testing.assert_allclose(r.qwip, nd - qwip.qwip_poly(r.avw))


def test_unsorted_wavelengths_give_same_result():
    perm = np.random.default_rng(0).permutation(HYPER_WL.size)
    a = qwip.score(synth(HYPER_WL), HYPER_WL)
    b = qwip.score(synth(HYPER_WL)[perm], HYPER_WL[perm])
    np.testing.assert_allclose(a.qwip, b.qwip)


def test_leading_shape_preserved():
    rrs = np.stack([synth(HYPER_WL, peak=p) for p in (470, 520, 560, 580, 500, 540)]).reshape(2, 3, -1)
    r = qwip.score(rrs, HYPER_WL)
    assert r.avw.shape == r.ndi.shape == r.qwip.shape == (2, 3)


def test_nan_spectrum_only_affects_its_own_pixel():
    rrs = np.stack([synth(HYPER_WL, peak=p) for p in (470, 520, 560)])
    rrs[1, 10] = np.nan
    r = qwip.score(rrs, HYPER_WL)
    assert np.isfinite(r.qwip[0]) and np.isfinite(r.qwip[2]) and np.isnan(r.qwip[1])


def test_negative_rrs_is_kept_and_does_not_crash():
    rrs = synth(HYPER_WL)
    rrs[:20] = -0.001                    # negative blue end, as with a bad atmospheric correction
    r = qwip.score(rrs, HYPER_WL)
    assert np.isfinite(r.avw) and np.isfinite(r.qwip)


def test_blue_excess_gives_positive_score():
    # The paper links elevated blue (residual skylight) to positive scores.
    clean = synth(HYPER_WL, peak=500, amp=0.006)
    skylit = clean + 0.004 * np.exp(-(HYPER_WL - 380) / 120.0)
    assert qwip.score(skylit, HYPER_WL).qwip > qwip.score(clean, HYPER_WL).qwip


# ---- input validation --------------------------------------------------------

def test_insufficient_spectral_coverage_raises():
    wl = np.arange(450.0, 701.0, 5.0)
    with pytest.raises(ValueError, match="coverage"):
        qwip.score(synth(wl), wl)


def test_band_count_mismatch_raises():
    with pytest.raises(ValueError, match="bands"):
        qwip.score(np.ones(10), HYPER_WL)


def test_ndi_band_too_far_raises_for_multispectral():
    wl = np.array([412, 443, 469, 488, 531, 547, 555, 645, 667, 678], float)
    with pytest.raises(ValueError, match="no band within"):
        qwip.score(synth(wl), wl, "aqua", ndi_bands=(492, 600), band_tol_nm=5)


# ---- multispectral -----------------------------------------------------------

def test_multispectral_matches_manual_atbd_calculation():
    spec = qwip.get_sensor("viirs_snpp")
    wl = np.array(spec.bands, float)
    rrs = synth(wl, peak=540)
    raw = rrs.sum() / (rrs / wl).sum()
    expected = np.polyval(spec.coef, raw)
    r = qwip.score(rrs, wl, "viirs_snpp")
    np.testing.assert_allclose(r.avw, expected)


def test_multispectral_selects_bands_from_a_larger_input():
    spec = qwip.get_sensor("aqua")
    extra = np.array(sorted(set(spec.bands) | {400, 748, 859}), float)
    a = qwip.score(synth(extra), extra, "aqua")
    b = qwip.score(synth(np.array(spec.bands, float)), np.array(spec.bands, float), "aqua")
    np.testing.assert_allclose(a.avw, b.avw)


def test_missing_multispectral_band_raises_clearly():
    wl = np.array([410, 443, 486, 551], float)          # VIIRS without its 671 nm band
    with pytest.raises(ValueError, match="671"):
        qwip.score(synth(wl), wl, "viirs_snpp")


def test_multispectral_equivalent_avw_is_close_to_hyperspectral_for_smooth_spectra():
    # Sanity only: the conversion should land within a few nm of the 1 nm AVW
    # for smooth spectra (ATBD reports MAE of ~0.6-1.3 nm on real spectra).
    for name in ("aqua", "viirs_snpp", "viirs_jpss1"):
        spec = qwip.get_sensor(name)
        wl = np.array(spec.bands, float)
        for peak in (500.0, 540.0, 570.0):
            hyper = qwip.avw_1nm(qwip.to_1nm(synth(HYPER_WL, peak=peak), HYPER_WL))
            ms = qwip.score(synth(wl, peak=peak), wl, name).avw
            assert abs(ms - hyper) < 15.0, (name, peak, ms, hyper)


# ---- registry ----------------------------------------------------------------

def test_builtin_sensors_registered():
    for name in ("pace_oci", "aqua", "viirs_snpp", "viirs_jpss1"):
        assert name in qwip.list_sensors()
    assert qwip.get_sensor("pace_oci").is_hyperspectral
    assert not qwip.get_sensor("aqua").is_hyperspectral


def test_unknown_sensor_and_duplicate_registration_raise():
    with pytest.raises(KeyError):
        qwip.get_sensor("nonexistent")
    with pytest.raises(ValueError):
        qwip.register_sensor(qwip.get_sensor("aqua"))


def test_register_custom_sensor_and_use_it():
    spec = qwip.SensorSpec("toy4", bands=(443, 490, 560, 665), coef=(0, 0, 0, 0, 1, 0))  # identity conversion
    qwip.register_sensor(spec, overwrite=True)
    wl = np.array(spec.bands, float)
    r = qwip.score(synth(wl), wl, "toy4")
    assert np.isfinite(r.qwip)


def test_sensor_spec_requires_bands_and_coef_together():
    with pytest.raises(ValueError):
        qwip.SensorSpec("bad", bands=(443, 490))


def test_atbd_polynomials_are_monotonic_over_the_realistic_avw_range():
    # Real water spectra have AVW of roughly 440-583 nm. The JPSS-1 polynomial
    # turns over near 589 nm (edge of its fit range), so it is not tested beyond 580.
    x = np.linspace(440, 580, 200)
    for name in ("aqua", "viirs_snpp", "viirs_jpss1"):
        y = np.polyval(qwip.get_sensor(name).coef, x)
        assert np.all(np.diff(y) > 0), name


def test_aqua_polynomial_is_close_to_identity():
    x = np.linspace(440, 600, 50)
    y = np.polyval(qwip.get_sensor("aqua").coef, x)
    assert np.max(np.abs(y - x)) < 10


# ---- flagging ----------------------------------------------------------------

def test_flag_threshold_and_nan_handling():
    s = np.array([-0.25, -0.1, 0.0, 0.15, 0.25, np.nan])
    np.testing.assert_array_equal(qwip.flag(s), [True, False, False, False, True, False])
    np.testing.assert_array_equal(qwip.flag(s, 0.3), [False] * 6)
