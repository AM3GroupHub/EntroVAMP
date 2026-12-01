"""``vacf_vdos(segment_frames=N)``: an average over non-overlapping N-frame windows.

Opt-in, so the default must stay the single-window estimator to the last bit; the
segmented estimate must be a non-overlapping Welch estimate over the ``T // N``
leading slices (power averaged, then normalized once), with the trailing remainder
dropped.
"""
import numpy as np
import pytest

from entrovamp.thermo import vacf_vdos

DT = 10.0


def _vel(T=103, N=5, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(T, N, 3))


def _masses(N=5):
    return np.linspace(1.0, 3.0, N)


def test_default_is_the_single_window_bit_for_bit():
    v, m = _vel(), _masses()
    E0, g0 = vacf_vdos(v, DT, masses=m)
    E1, g1 = vacf_vdos(v, DT, masses=m, segment_frames=None)
    assert np.array_equal(E0, E1) and np.array_equal(g0, g1)


def test_one_segment_of_the_whole_record_is_the_single_window():
    v, m = _vel(), _masses()
    E0, g0 = vacf_vdos(v, DT, masses=m)
    E1, g1 = vacf_vdos(v, DT, masses=m, segment_frames=v.shape[0])
    np.testing.assert_allclose(E1, E0, rtol=0, atol=0)
    np.testing.assert_allclose(g1, g0, rtol=1e-12, atol=1e-12)


def _welch_reference(v, m, N, window):
    """Independent non-overlapping Welch estimate, written from the definition.

    COM removed per frame; per segment the windowed rFFT power, summed over x/y/z,
    mass weighted and averaged over atoms; those UN-normalized powers averaged over
    the segments; the one-sided fold applied; the mean normalized ONCE to 3 per atom.
    """
    v = v - (v * m[None, :, None]).sum(axis=1, keepdims=True) / m.sum()
    w = np.hanning(N) if window == "hann" else np.ones(N)
    nseg = v.shape[0] // N
    p = sum(((np.abs(np.fft.rfft(v[i * N:(i + 1) * N] * w[:, None, None], axis=0)) ** 2)
             .sum(axis=2) * m).mean(axis=1) for i in range(nseg)) / nseg
    p[1:(-1 if N % 2 == 0 else None)] *= 2.0
    E = 4.135667696e-15 * np.fft.rfftfreq(N, d=DT * 1e-15)
    return E, p * (3.0 / np.trapezoid(p, E))


@pytest.mark.parametrize("window", ["hann", "none"])
@pytest.mark.parametrize("N", [3, 16, 25, 51])  # a 2-point Hann is all zeros
def test_equals_an_independent_power_average_normalized_once(N, window):
    v, m = _vel(), _masses()
    E_ref, g_ref = _welch_reference(v, m, N, window)
    E_s, g_s = vacf_vdos(v, DT, masses=m, window=window, segment_frames=N)
    np.testing.assert_allclose(E_s, E_ref, rtol=1e-14, atol=0)  # an N-frame record's axis
    np.testing.assert_allclose(g_s, g_ref, rtol=0, atol=1e-12 * np.max(np.abs(g_s)))


@pytest.mark.parametrize("N", [16, 51])
def test_is_not_the_average_of_per_segment_normalized_spectra(N):
    """Power is averaged, then normalized: segments of unequal power are NOT weighted
    alike. Scale one segment's velocities and the two recipes part company."""
    v, m = _vel(), _masses()
    v[:N] *= 3.0  # the first segment carries 9x the power of the others
    nseg = v.shape[0] // N
    norm_avg = sum(vacf_vdos(v[i * N:(i + 1) * N], DT, masses=m)[1]
                   for i in range(nseg)) / nseg
    _, g_s = vacf_vdos(v, DT, masses=m, segment_frames=N)
    assert np.max(np.abs(g_s - norm_avg)) > 1e-3 * np.max(g_s)
    _, g_ref = _welch_reference(v, m, N, "hann")
    np.testing.assert_allclose(g_s, g_ref, rtol=0, atol=1e-12 * np.max(np.abs(g_s)))


def test_area_is_three_modes_per_atom():
    v, m = _vel(T=400), _masses()
    E, g = vacf_vdos(v, DT, masses=m, segment_frames=64)
    assert abs(np.trapezoid(g, E) - 3.0) < 1e-12


def test_remainder_frames_are_dropped():
    v, m = _vel(T=96), _masses()
    extra = _vel(T=31, seed=7)  # fewer than N = 32 extra frames
    E0, g0 = vacf_vdos(v, DT, masses=m, segment_frames=32)
    E1, g1 = vacf_vdos(np.concatenate([v, extra]), DT, masses=m, segment_frames=32)
    np.testing.assert_array_equal(E0, E1)
    np.testing.assert_allclose(g1, g0, rtol=0, atol=1e-12 * np.max(np.abs(g0)))


@pytest.mark.parametrize("N", [0, 1, 104])
def test_out_of_range_segment_length_raises(N):
    with pytest.raises(ValueError, match="segment_frames"):
        vacf_vdos(_vel(T=103), DT, masses=_masses(), segment_frames=N)
