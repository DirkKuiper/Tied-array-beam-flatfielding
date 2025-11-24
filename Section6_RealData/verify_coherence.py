#!/usr/bin/env python3
"""
verify_coherence.py

End-to-end check demonstrating that a source inside the beam yields coherent,
non-random station phases whereas off-beam noise does not.  Computes:
  1. Coherent vs incoherent vs random-phase power time series.
  2. Station cross-phase histograms for on/off windows.
  3. Rayleigh R statistic vs time.
  4. Covariance eigenvalue ratios on/off.
"""

import os
import numpy as np
import matplotlib.pyplot as plt

import astropy.units as u
from astropy.time import Time
from astropy.coordinates import SkyCoord, EarthLocation
from scipy.fftpack import fftshift, fftfreq

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../common')))
from weights import compute_weights

# Constants / settings
TSAMP = 5.12e-6
ISUB = np.arange(201, 221)
NCHAN = 16
NSPEC = 128 * 8 * 6
NSPEC_OFFSET = 384 * 8 * 6
DM = 26.75
STATIONS = [
    "CS002HBA0","CS002HBA1","CS003HBA0","CS003HBA1",
    "CS004HBA0","CS004HBA1","CS005HBA0","CS005HBA1",
    "CS006HBA0","CS006HBA1","CS007HBA0","CS007HBA1",
]
LOC = EarthLocation(lon=6.86983 * u.deg, lat=52.9152 * u.deg, height=49.35 * u.m)
PCEN = SkyCoord(ra=53.247238, dec=54.791745, unit="deg", frame="icrs")
T_CENTER = Time("2025-09-19T07:56:00", format="isot", scale="utc") \
    + 0.5 * NSPEC * NCHAN * TSAMP * u.s + NSPEC_OFFSET * NCHAN * TSAMP * u.s


def build_freq_array():
    freqsub = fftshift(fftfreq(NCHAN, d=TSAMP))
    freq_coarse = 100e6 + 195312.5 * ISUB
    return np.ravel(freq_coarse[:, None] + freqsub[None, :])


def dedisperse_stations(px, freqs):
    freqs_mhz = freqs * 1e-6
    ref = freqs_mhz.max()
    delays = DM * (freqs_mhz**(-2) - ref**(-2)) / 2.41e-4
    sample_dt = TSAMP * NCHAN
    shifts = np.rint(delays / sample_dt).astype(int)

    px_dd = np.zeros_like(px)
    for ifreq, shift in enumerate(shifts):
        data = px[:, :, ifreq]
        if shift == 0:
            px_dd[:, :, ifreq] = data
        elif shift > 0:
            px_dd[:, :-shift, ifreq] = data[:, shift:]
        else:
            s = -shift
            px_dd[:, s:, ifreq] = data[:, :-s]
    return px_dd


def find_pulse_window(px, weights, freq_idx):
    bf = np.tensordot(px[:, :, freq_idx], np.conj(weights[:, freq_idx, 0]),
                      axes=(0, 0))
    power = np.abs(bf)**2
    on_idx = int(np.argmax(power))
    off_idx = max(0, on_idx - 1500)
    return on_idx, off_idx


def slice_indices(center, half, nspec):
    start = max(0, center - half)
    end = min(nspec, center + half)
    return np.arange(start, end)


def coherent_metrics(px, weights, beam_idx, time_idx, freq_slice):
    """
    Returns incoherent, coherent, and random-phase time series arrays for the given window.
    """
    if isinstance(freq_slice, int):
        freq_slice = slice(freq_slice, freq_slice + 1)
    data = px[:, time_idx, freq_slice]                      # nant × Nt × Nf
    w = np.conj(weights[:, freq_slice, beam_idx])           # nant × Nf
    nant = data.shape[0]
    rand_phases = np.exp(1j * np.random.default_rng(42).uniform(-np.pi, np.pi, nant))

    incoh = np.sum(np.abs(data)**2, axis=(0, 2))
    coh = np.abs(np.sum(data * w[:, None, :], axis=(0, 2)))**2 / nant
    rand = np.abs(np.sum(data * rand_phases[:, None, None], axis=(0, 2)))**2 / nant
    return incoh, coh, rand


def cross_phase_hist(px, weights, beam_idx, time_idx, freq_slice, outfile):
    a0, a1 = 0, 3
    if isinstance(freq_slice, int):
        freq_slice = slice(freq_slice, freq_slice + 1)
    v0 = px[a0, time_idx, freq_slice] * np.conj(weights[a0, freq_slice, beam_idx])[None, :]
    v1 = px[a1, time_idx, freq_slice] * np.conj(weights[a1, freq_slice, beam_idx])[None, :]
    phases = np.angle(v0 * np.conj(v1))
    plt.figure(figsize=(6,4))
    plt.hist(phases.ravel(), bins=40, range=(-np.pi, np.pi), density=True,
             color='skyblue', edgecolor='k')
    plt.axhline(1/(2*np.pi), color='r', ls='--', label='Uniform')
    plt.xlabel("Phase difference (rad)")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outfile)
    plt.close()


def rayleigh_stat(px, weights, beam_idx, time_idx, freq_slice, outfile):
    if isinstance(freq_slice, int):
        freq_slice = slice(freq_slice, freq_slice + 1)
    data = px[:, time_idx, freq_slice]
    w = np.conj(weights[:, freq_slice, beam_idx])
    steered = data * w[:, None, :]
    phase = steered / (np.abs(steered) + 1e-9)
    r = np.abs(np.mean(phase, axis=(0, 2)))
    t = np.arange(r.size) - r.size // 2
    plt.figure(figsize=(6,3))
    plt.plot(t, r)
    plt.axhline(1/np.sqrt(px.shape[0]), color='r', ls='--', label='Random baseline')
    plt.xlabel("Time index (scrubbed window)")
    plt.ylabel("Rayleigh R")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outfile)
    plt.close()


def covariance_eigs(px, weights, beam_idx, time_idx, freq_slice):
    if isinstance(freq_slice, int):
        freq_slice = slice(freq_slice, freq_slice + 1)
    data = px[:, time_idx, freq_slice] * np.conj(weights[:, freq_slice, beam_idx])[:, None, :]
    flat = data.reshape(data.shape[0], -1)
    cov = flat @ flat.conj().T / flat.shape[1]
    evals = np.linalg.eigvalsh(cov)
    evals = np.sort(evals)[::-1]
    ratio = evals[0] / np.sum(evals)
    return evals, ratio


def main():
    if not os.path.exists("px.npy"):
        raise FileNotFoundError("px.npy not found")
    px = np.load("px.npy")
    nant, nspec, nfreq = px.shape

    freqs = build_freq_array()
    weights = compute_weights(PCEN, PCEN[None], LOC, T_CENTER, freqs, STATIONS)

    px_dd = dedisperse_stations(px.copy(), freqs)
    on_idx, off_idx = find_pulse_window(px_dd, weights, nfreq - 1)
    on_slice = slice_indices(on_idx, 150, nspec)
    off_slice = slice_indices(off_idx, 150, nspec)
    freq_slice = slice(max(0, nfreq - 32), nfreq)

    incoh_on, coh_on, rand_on = coherent_metrics(px_dd, weights, 0, on_slice, freq_slice)
    incoh_off, coh_off, rand_off = coherent_metrics(px_dd, weights, 0, off_slice, freq_slice)

    t_on = np.arange(on_slice.size) - on_slice.size//2
    t_off = np.arange(off_slice.size) - off_slice.size//2
    plt.figure(figsize=(8,4))
    plt.plot(t_on, coh_on, label='Coherent (on)')
    plt.plot(t_on, incoh_on, label='Incoherent (on)', alpha=0.6)
    plt.plot(t_on, rand_on, label='Random (on)', alpha=0.6)
    plt.xlabel("Time offset (samples)")
    plt.ylabel("Power (arb.)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("coherence_power_on.png")
    plt.close()

    plt.figure(figsize=(8,4))
    plt.plot(t_off, coh_off, label='Coherent (off)')
    plt.plot(t_off, incoh_off, label='Incoherent (off)', alpha=0.6)
    plt.plot(t_off, rand_off, label='Random (off)', alpha=0.6)
    plt.xlabel("Time offset (samples)")
    plt.ylabel("Power (arb.)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("coherence_power_off.png")
    plt.close()

    cross_phase_hist(px_dd, weights, 0, on_slice, freq_slice, "cross_phase_on.png")
    cross_phase_hist(px_dd, weights, 0, off_slice, freq_slice, "cross_phase_off.png")
    rayleigh_stat(px_dd, weights, 0, on_slice, freq_slice, "rayleigh_on.png")
    rayleigh_stat(px_dd, weights, 0, off_slice, freq_slice, "rayleigh_off.png")

    evals_on, ratio_on = covariance_eigs(px_dd, weights, 0, on_slice, freq_slice)
    evals_off, ratio_off = covariance_eigs(px_dd, weights, 0, off_slice, freq_slice)
    print(f"Covariance eigen ratios: on={ratio_on:.3f}, off={ratio_off:.3f}")


if __name__ == "__main__":
    main()
