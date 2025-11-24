#!/usr/bin/env python3
"""
verify_phasors.py

Visual sanity check for the random-phase assumption using the already channelised
station voltages (px.npy).  It forms phasor "spray" plots showing how the per-station
complex voltages align when steering toward the pulsar vs an off-beam, produces
phase-difference histograms, and plots station phase maps to highlight coherent vs
random behaviour.

Outputs:
  - phasor_center_on.png        (TAB centred on pulsar during on-pulse samples)
  - phasor_center_off.png       (same TAB during off-pulse samples)
  - phasor_offaxis_on.png       (TAB steered 8 deg away during on-pulse samples)
  - phasor_hist_off.png         (phase-difference histogram off-pulse)
  - phasor_hist_on.png          (phase-difference histogram on-pulse)
  - phasor_phase_map.png        (station phase heatmaps on/off)
  - phasor_rayleigh_on.png      (Rayleigh R statistic for on-pulse window)
  - phasor_rayleigh_off.png     (Rayleigh R statistic off-pulse)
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

DM = 26.75

# Observation / processing parameters (match cs/cbf.py)
TSAMP = 5.12e-6
ISUB = np.arange(201, 221)
NCHAN = 16
NSPEC = 128 * 8 * 6          # 6144
NSPEC_OFFSET = 384 * 8 * 6
STATIONS = [
    "CS002HBA0","CS002HBA1","CS003HBA0","CS003HBA1",
    "CS004HBA0","CS004HBA1","CS005HBA0","CS005HBA1",
    "CS006HBA0","CS006HBA1","CS007HBA0","CS007HBA1",
]

LOC = EarthLocation(lon=6.86983 * u.deg, lat=52.9152 * u.deg, height=49.35 * u.m)
PCEN = SkyCoord(ra=53.247238, dec=54.791745, unit="deg", frame="icrs")
T_CENTER = Time("2025-09-19T07:56:00", format="isot", scale="utc") \
    + 0.5 * NSPEC * NCHAN * TSAMP * u.s + NSPEC_OFFSET * NCHAN * TSAMP * u.s


def build_frequency_array():
    """Reconstruct the absolute fine-channel frequencies identical to cs/cbf.py."""
    freqsub = fftshift(fftfreq(NCHAN, d=TSAMP))
    freq_coarse = 100e6 + 195312.5 * ISUB
    return np.ravel(freq_coarse[:, None] + freqsub[None, :])


def average_steered_voltage(px, weights, beam_idx, time_idx_slice, freq_slice):
    """
    Returns per-station steered voltage averaged over the provided time indices
    and frequency slice (freq_slice can be int or slice/list).
    """
    if isinstance(freq_slice, int):
        freq_indices = slice(freq_slice, freq_slice + 1)
    else:
        freq_indices = freq_slice
    data = px[:, time_idx_slice, freq_indices]                    # nant × Nt × Nf
    w = np.conj(weights[:, freq_indices, beam_idx])               # nant × Nf
    steered = data * w[:, None, :]
    return steered.mean(axis=(1, 2))


def plot_phasor_spray(steered, title, outfile):
    """
    Plot already-averaged station phasors and their vector sum.
    """
    vector_sum = steered.sum()

    fig = plt.figure(figsize=(5.2, 5.2))
    ax = fig.add_subplot(111, projection="polar")

    amps = np.abs(steered)
    phases = np.angle(steered)
    max_amp = amps.max() + 1e-6
    for r, th in zip(amps, phases):
        ax.plot([0, th], [0, r], color="tab:blue", alpha=0.7)
        ax.plot(th, r, "o", color="tab:blue", ms=4)

    ax.plot([0, np.angle(vector_sum)], [0, np.abs(vector_sum)],
            color="k", lw=2.5, label="Vector sum")
    ax.set_ylim(0, max_amp * 1.1)
    ax.set_title(title, va="bottom")
    ax.set_rlabel_position(90)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(outfile, dpi=180)
    plt.close(fig)


def plot_phase_hist(px, weights, beam_idx, time_idx_slice, freq_slice, outfile):
    """
    Histogram of phase differences between two stations using the given slices.
    """
    a0, a1 = 0, 3
    if isinstance(freq_slice, int):
        freq_indices = slice(freq_slice, freq_slice + 1)
    else:
        freq_indices = freq_slice
    v0 = px[a0, time_idx_slice, freq_indices]
    v1 = px[a1, time_idx_slice, freq_indices]
    w0 = np.conj(weights[a0, freq_indices, beam_idx])
    w1 = np.conj(weights[a1, freq_indices, beam_idx])

    s0 = v0 * w0[None, :]
    s1 = v1 * w1[None, :]
    phase_diff = np.angle(s0 * np.conj(s1))
    phase_diff = phase_diff.ravel()

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(phase_diff, bins=40, range=(-np.pi, np.pi), density=True,
            color="skyblue", edgecolor="black", alpha=0.8)
    ax.axhline(1/(2*np.pi), color="r", ls="--", lw=2, label="Uniform PDF")
    ax.set_xlabel("Phase difference (rad)")
    ax.set_ylabel("Probability density")
    ax.set_title("Antenna phase difference – off-pulse samples")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outfile, dpi=180)
    plt.close(fig)


def plot_rayleigh(px, weights, beam_idx, time_idx_slice, freq_slice, outfile, baseline_label="Random baseline"):
    """Compute Rayleigh R statistic vs time for a given beam/time window."""
    if isinstance(freq_slice, int):
        freq_indices = slice(freq_slice, freq_slice + 1)
    else:
        freq_indices = freq_slice
    data = px[:, time_idx_slice, freq_indices]
    w = np.conj(weights[:, freq_indices, beam_idx])
    steered = data * w[:, None, :]
    phasor = steered / (np.abs(steered) + 1e-9)
    r = np.abs(np.mean(phasor, axis=(0, 2)))
    t = np.arange(r.size) - r.size // 2
    fig, ax = plt.subplots(figsize=(6,3))
    ax.plot(t, r, label="Observed R")
    ax.axhline(1/np.sqrt(px.shape[0]), color='r', ls='--', label=baseline_label)
    ax.set_xlabel("Relative time sample")
    ax.set_ylabel("Rayleigh R")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outfile, dpi=180)
    plt.close(fig)


def steer_time_series(px, weights, beam_idx, time_idx_slice, freq_slice):
    if isinstance(freq_slice, int):
        freq_indices = slice(freq_slice, freq_slice + 1)
    else:
        freq_indices = freq_slice
    data = px[:, time_idx_slice, freq_indices]                      # nant × Nt × Nf
    w = np.conj(weights[:, freq_indices, beam_idx])                 # nant × Nf
    steered = data * w[:, None, :]
    return steered.sum(axis=2)                                      # nant × Nt


def plot_phase_maps(steered_on, steered_off, outfile):
    """
    Plot station phase vs time heatmaps for on/off windows.
    """
    phase_on = np.angle(steered_on)
    phase_off = np.angle(steered_off)
    rel_time_on = np.arange(-steered_on.shape[1]//2, steered_on.shape[1]//2)
    rel_time_off = np.arange(-steered_off.shape[1]//2, steered_off.shape[1]//2)

    fig, axs = plt.subplots(2, 1, figsize=(8, 6), sharex=False)
    im0 = axs[0].imshow(phase_on, aspect='auto', origin='lower',
                        extent=[rel_time_on[0], rel_time_on[-1], 0, phase_on.shape[0]],
                        vmin=-np.pi, vmax=np.pi, cmap='twilight')
    axs[0].set_ylabel("Station index")
    axs[0].set_title("Steered station phase: boresight on-pulse")
    fig.colorbar(im0, ax=axs[0], label="Phase (rad)")

    im1 = axs[1].imshow(phase_off, aspect='auto', origin='lower',
                        extent=[rel_time_off[0], rel_time_off[-1], 0, phase_off.shape[0]],
                        vmin=-np.pi, vmax=np.pi, cmap='twilight')
    axs[1].set_xlabel("Relative time samples")
    axs[1].set_ylabel("Station index")
    axs[1].set_title("Steered station phase: off-beam/off-pulse")
    fig.colorbar(im1, ax=axs[1], label="Phase (rad)")

    fig.tight_layout()
    fig.savefig(outfile, dpi=180)
    plt.close(fig)


def beam_dynamic_spectrum(px, weights, beam_idx):
    """
    Beamform using px (single pol) for the specified beam and return |sum V w*|^2.
    """
    w = np.conj(weights[:, :, beam_idx])[:, None, :]  # nant × 1 × nfreq
    steered = px * w                                  # nant × nspec × nfreq
    bf = steered.sum(axis=0)                          # nspec × nfreq
    return np.abs(bf)**2


def plot_dynamic_comparison(dyn_on, dyn_off, freqs_mhz, outfile):
    """Plot dynamic spectra (time vs frequency) for on-beam and off-beam."""
    t = np.arange(dyn_on.shape[0])
    extent = [t[0], t[-1], freqs_mhz.min(), freqs_mhz.max()]

    fig, axs = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    vmin_on, vmax_on = np.percentile(dyn_on, (5, 99))
    vmin_off, vmax_off = np.percentile(dyn_off, (5, 99))

    im0 = axs[0].imshow(dyn_on.T, aspect='auto', origin='lower', extent=extent,
                        cmap='inferno', vmin=vmin_on, vmax=vmax_on)
    axs[0].set_title("TAB @ boresight (raw dynamic)")
    axs[0].set_xlabel("Time sample")
    axs[0].set_ylabel("Frequency (MHz)")

    im1 = axs[1].imshow(dyn_off.T, aspect='auto', origin='lower', extent=extent,
                        cmap='inferno', vmin=vmin_off, vmax=vmax_off)
    axs[1].set_title("TAB 8° off-axis (raw dynamic)")
    axs[1].set_xlabel("Time sample")

    cbar = fig.colorbar(im0, ax=axs.ravel().tolist(), shrink=0.85, label="Power (arb. units)")
    fig.tight_layout()
    fig.savefig(outfile, dpi=180)
    plt.close(fig)


def plot_calibration_contrast(dyn_good, dyn_bad, freqs_mhz, outfile):
    """Plot same beam with good vs mis-calibration to show pulse suppression."""
    t = np.arange(dyn_good.shape[0])
    extent = [t[0], t[-1], freqs_mhz.min(), freqs_mhz.max()]
    vmin_g, vmax_g = np.percentile(dyn_good, (5, 99))
    vmin_b, vmax_b = np.percentile(dyn_bad, (5, 99))

    fig, axs = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    im0 = axs[0].imshow(dyn_good.T, aspect='auto', origin='lower', extent=extent,
                        cmap='inferno', vmin=vmin_g, vmax=vmax_g)
    axs[0].set_title("Boresight beam – calibrated on pulse")
    axs[0].set_xlabel("Time sample")
    axs[0].set_ylabel("Frequency (MHz)")

    im1 = axs[1].imshow(dyn_bad.T, aspect='auto', origin='lower', extent=extent,
                        cmap='inferno', vmin=vmin_b, vmax=vmax_b)
    axs[1].set_title("Boresight beam – miscalibrated off-axis")
    axs[1].set_xlabel("Time sample")

    fig.colorbar(im0, ax=axs.ravel().tolist(), shrink=0.85, label="Power (arb. units)")
    fig.tight_layout()
    fig.savefig(outfile, dpi=180)
    plt.close(fig)


def dedisperse_stations(px, freqs_hz, dm):
    """
    Apply a cold-plasma delay correction per station/frequency channel to align
    the pulsar signal before averaging. Uses the same DM as the beamformer.
    """
    freqs_mhz = freqs_hz * 1e-6
    ref = freqs_mhz.max()
    delays_sec = dm * (freqs_mhz**(-2) - ref**(-2)) / 2.41e-4
    sample_dt = TSAMP * NCHAN
    shifts = np.rint(delays_sec / sample_dt).astype(int)

    px_dd = np.zeros_like(px)
    for ifreq, shift in enumerate(shifts):
        data = px[:, :, ifreq]
        if shift == 0:
            px_dd[:, :, ifreq] = data
        elif shift > 0:
            px_dd[:, :-shift, ifreq] = data[:, shift:]
            px_dd[:, -shift:, ifreq] = 0.0
        else:
            s = -shift
            px_dd[:, s:, ifreq] = data[:, :-s]
            px_dd[:, :s, ifreq] = 0.0
    return px_dd


def solve_station_calibration(px, weights, beam_idx, time_idx_slice, freq_slice):
    """
    Solve for per-station phase rotations using the provided beam/time/frequency window,
    then apply those corrections so that the phasor plot shows alignment.
    """
    if isinstance(freq_slice, int):
        freq_indices = slice(freq_slice, freq_slice + 1)
    else:
        freq_indices = freq_slice
    data = px[:, time_idx_slice, freq_indices]
    w_sel = np.conj(weights[:, freq_indices, beam_idx])
    steered = data * w_sel[:, None, :]
    mean_vec = np.mean(steered, axis=(1, 2))
    calib = np.exp(-1j * np.angle(mean_vec) )
    return calib


def apply_calibration(px, calib):
    return px * calib[:, None, None]


def find_on_off_indices(px, weights, beam_idx, freq_idx):
    """
    Beamform the chosen frequency channel, estimate a rough on-pulse time index,
    and select an off-pulse region well away from it.
    """
    bf = np.tensordot(px[:, :, freq_idx], np.conj(weights[:, freq_idx, beam_idx]),
                      axes=(0, 0))
    power = np.abs(bf)**2
    on_idx = int(np.argmax(power))
    off_idx = max(0, on_idx - 1500)
    off_slice = np.arange(max(0, off_idx - 300), max(0, off_idx - 300) + 600)
    return on_idx, off_idx, off_slice


def main():
    if not os.path.exists("px.npy"):
        raise FileNotFoundError("px.npy not found. Run cs/cbf.py once to generate it.")

    print("Loading px.npy...")
    px_raw = np.load("px.npy")  # nant × nspec × nfreq
    nant, nspec, nfreq = px_raw.shape
    print(f"Loaded spectra: {nant} stations, {nspec} spectra, {nfreq} fine channels.")

    freqs = build_frequency_array()
    freqs_mhz = freqs * 1e-6
    if freqs.size != nfreq:
        raise RuntimeError("Frequency axis mismatch between px.npy and expected configuration.")

    print("Dedispersing station voltages for phasor diagnostics...")
    px_dedisp = dedisperse_stations(px_raw.copy(), freqs, DM)

    # Build two TAB pointings: centre and a RA offset of +8 deg
    ra_offsets = np.array([0.0, 8.0])
    dec_offsets = np.zeros_like(ra_offsets)
    ptab = PCEN.spherical_offsets_by(ra_offsets * u.deg, dec_offsets * u.deg)
    print("Computing steering weights...")
    w = compute_weights(PCEN, ptab, LOC, T_CENTER, freqs, STATIONS)

    freq_idx = nfreq // 2

    # Approximate raw-sample indices corresponding to the on/off windows
    on_idx, off_idx, off_hist_slice = find_on_off_indices(px_dedisp, w, beam_idx=0, freq_idx=nfreq - 1)
    on_start = max(0, on_idx - 80)
    on_end = min(nspec, on_idx + 80)
    off_start = max(0, off_idx - 80)
    off_end = min(nspec, off_idx + 80)
    on_slice = np.arange(on_start, on_end)
    off_slice = np.arange(off_start, off_end)

    print("Generating phasor plots...")
    freq_slice_on = slice(max(0, nfreq - 32), nfreq)
    freq_slice_off = slice(nfreq // 3, 2 * nfreq // 3)

    print("Solving station phase calibration on boresight pulse...")
    calib_good = solve_station_calibration(px_dedisp, w, 0, on_slice, freq_slice_on)
    print("Solving station phase calibration on off-axis noise window...")
    calib_bad = solve_station_calibration(px_dedisp, w, 1, off_slice, freq_slice_off)

    px_phasor_good = apply_calibration(px_dedisp.copy(), calib_good)
    px_phasor_bad = apply_calibration(px_dedisp.copy(), calib_bad)

    steered_on = average_steered_voltage(px_phasor_good, w, 0, on_slice, freq_slice_on)
    plot_phasor_spray(steered_on,
                      "TAB @ boresight – on-pulse (time+freq avg)",
                      "phasor_center_on.png")

    steered_off = average_steered_voltage(px_phasor_good, w, 0, off_slice, freq_slice_off)
    plot_phasor_spray(steered_off,
                      "TAB @ boresight – off-pulse (time+freq avg)",
                      "phasor_center_off.png")

    steered_offaxis = average_steered_voltage(px_phasor_good, w, 1, on_slice, freq_slice_on)
    plot_phasor_spray(steered_offaxis,
                      "TAB 8° off-axis – on-pulse samples (time+freq avg)",
                      "phasor_offaxis_on.png")

    print("Generating phase histogram (off-pulse)...")
    plot_phase_hist(
        px_phasor_good, w, beam_idx=1, time_idx_slice=off_hist_slice, freq_slice=freq_slice_off,
        outfile="phasor_hist_off.png",
    )
    plot_phase_hist(
        px_phasor_good, w, beam_idx=0, time_idx_slice=on_slice, freq_slice=freq_slice_on,
        outfile="phasor_hist_on.png",
    )

    steered_series_on = steer_time_series(px_phasor_good, w, 0, on_slice, freq_slice_on)
    steered_series_off = steer_time_series(px_phasor_good, w, 1, off_slice, freq_slice_off)
    plot_phase_maps(steered_series_on, steered_series_off, "phasor_phase_map.png")
    plot_rayleigh(px_phasor_good, w, 0, on_slice, freq_slice_on, "phasor_rayleigh_on.png")
    plot_rayleigh(px_phasor_good, w, 0, off_slice, freq_slice_off, "phasor_rayleigh_off.png")

    dyn_center = beam_dynamic_spectrum(px_raw, w, beam_idx=0)
    dyn_offaxis = beam_dynamic_spectrum(px_raw, w, beam_idx=1)
    plot_dynamic_comparison(dyn_center, dyn_offaxis, freqs_mhz, "phasor_dynamic_compare.png")

    px_dyn_good = apply_calibration(px_raw.copy(), calib_good)
    px_dyn_bad = apply_calibration(px_raw.copy(), calib_bad)
    dyn_center_cal = beam_dynamic_spectrum(px_dyn_good, w, beam_idx=0)
    dyn_center_bad = beam_dynamic_spectrum(px_dyn_bad, w, beam_idx=0)
    plot_calibration_contrast(dyn_center_cal, dyn_center_bad, freqs_mhz,
                              "phasor_dynamic_calibration_contrast.png")

    print("Saved phasor_center_on/off, phasor_offaxis_on, phasor_hist_off/on, "
          "phasor_phase_map, phasor_rayleigh_on/off, phasor_dynamic_compare, "
          "and calibration_contrast diagnostics.")


if __name__ == "__main__":
    main()
