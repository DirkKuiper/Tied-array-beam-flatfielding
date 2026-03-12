#!/usr/bin/env python3
"""
Plot true-DM Fourier spectra for the original and beam-flatfielded J0250 data.

The figure shows the full broadband spectrum at the pulsar DM and a second
panel that compares the local contrast of the first seven harmonics.
"""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from common.real_data_paths import ff_fits_path, og_fits_path

FF_FILE = ff_fits_path("L600877_SAP001_B027_ff.fits")
OG_FILE = og_fits_path("L600877_SAP001_B027.fits")
OUT_DIRS = [
    REPO_ROOT / "Figures" / "real_data",
    SCRIPT_DIR / "plots_output",
]
DM = 45.185
PERIOD = 23.53375458
DISPERSION_CONST = 1.0 / 2.41e-4
BLOCK_ROWS = 8192
FULL_X_RANGE = (1.5e-4, 1e2)
FULL_Y_RANGE = (1e-3, 1e6)
N_HARMONICS = 7
HARMONIC_SIDEBAND_HALF_WIDTH = 0.03


plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif", "serif"],
    "font.size": 12,
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
})


def oriented_data_and_axes(path):
    """Read FITS and return oriented data, sample time, and channel frequencies."""
    hdul = fits.open(path, memmap=True)
    hdr = hdul[0].header
    raw = hdul[0].data
    data = raw if raw.shape[0] > raw.shape[1] else raw.T
    dt = float(hdr.get("CDELT1", 0.0))
    if dt <= 0.0:
        raise ValueError(f"CDELT1 missing or invalid in {path}")

    f0 = float(hdr.get("CRVAL2"))
    df = float(hdr.get("CDELT2"))
    unit = str(hdr.get("CUNIT2", "MHz")).lower()
    if "hz" in unit and "mhz" not in unit:
        if f0 > 1e6:
            f0 /= 1e6
            df /= 1e6
        elif f0 > 1e3:
            f0 /= 1e3
            df /= 1e3
    if f0 > 1e4:
        f0 /= 1e3
        df /= 1e3

    freqs = f0 + np.arange(data.shape[1], dtype=np.float64) * df
    return hdul, data, dt, freqs


def zero_dm_timeseries(data):
    """Collapse the dynamic spectrum without dedispersion."""
    nsamp = data.shape[0]
    ts = np.empty(nsamp, dtype=np.float64)
    for start in range(0, nsamp, BLOCK_ROWS):
        stop = min(start + BLOCK_ROWS, nsamp)
        block = np.asarray(data[start:stop], dtype=np.float32)
        ts[start:stop] = np.nanmean(block, axis=1, dtype=np.float64)
    return ts


def dedispersed_timeseries(data, dt, freqs, dm_pc_cm3):
    """Collapse the dynamic spectrum after integer-sample dedispersion."""
    nsamp, nchan = data.shape
    fref = float(np.nanmax(freqs))
    delays = (freqs ** (-2) - fref ** (-2)) * dm_pc_cm3 * DISPERSION_CONST
    shifts = np.rint(delays / dt).astype(np.int64)
    max_shift = int(np.max(shifts))
    out_len = nsamp - max_shift
    if out_len <= 0:
        raise ValueError("Dispersion delay exceeds observation length")

    ts_sum = np.zeros(out_len, dtype=np.float64)
    ts_count = np.zeros(out_len, dtype=np.float64)
    for ichan, shift in enumerate(shifts):
        chan = np.asarray(data[shift:shift + out_len, ichan], dtype=np.float32)
        good = np.isfinite(chan)
        ts_sum[good] += chan[good]
        ts_count[good] += 1.0
    return ts_sum / np.where(ts_count == 0.0, 1.0, ts_count)


def fractional_modulation(ts):
    """Normalize a time series to fractional modulation around zero."""
    ts = np.asarray(ts, dtype=np.float64)
    mean = np.nanmean(ts)
    if not np.isfinite(mean) or mean == 0.0:
        raise ValueError("Cannot normalize time series with invalid mean")
    return ts / mean - 1.0


def fft_amplitude(ts, dt):
    """Return Fourier frequency and amplitude arrays including the DC bin."""
    z = fractional_modulation(ts)
    ft = np.fft.rfft(z)
    freq = np.fft.rfftfreq(z.size, dt)
    return freq, np.abs(ft)


def load_spectra(path):
    """Return zero-DM and true-DM Fourier spectra for one data file."""
    hdul, data, dt, freqs = oriented_data_and_axes(path)
    try:
        zdm = zero_dm_timeseries(data)
        ddm = dedispersed_timeseries(data, dt, freqs, DM)
    finally:
        hdul.close()
    return fft_amplitude(zdm, dt), fft_amplitude(ddm, dt)


def harmonic_sideband_contrasts(freq, amp, harmonic_freqs):
    """Measure peak contrast against a local sideband background at each harmonic."""
    delta_f = float(np.nanmedian(np.diff(freq)))
    contrasts = []
    for target in harmonic_freqs:
        core = np.abs(freq - target) <= 3.0 * delta_f
        side = (np.abs(freq - target) <= HARMONIC_SIDEBAND_HALF_WIDTH) & (~core)
        if not np.any(core) or not np.any(side):
            contrasts.append(np.nan)
            continue
        peak = float(np.nanmax(amp[core]))
        side_vals = amp[side]
        side_vals = side_vals[np.isfinite(side_vals) & (side_vals > 0.0)]
        if side_vals.size == 0:
            contrasts.append(np.nan)
            continue
        contrasts.append(peak / float(np.nanmedian(side_vals)))
    return np.array(contrasts, dtype=np.float64)


def add_panel_label(ax, label):
    ax.text(
        0.02,
        0.95,
        label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=11,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 1.5},
    )


def add_timescale_axis(ax):
    """Add a top axis labeled in fluctuation timescale 1/f."""
    top = ax.twiny()
    top.set_xscale("log")
    top.set_xlim(ax.get_xlim())
    tick_positions = np.array([1e-3, 1e-2, 1e-1, 1.0, 10.0], dtype=np.float64)
    tick_positions = tick_positions[
        (tick_positions >= ax.get_xlim()[0]) & (tick_positions <= ax.get_xlim()[1])
    ]
    top.set_xticks(tick_positions)
    top.set_xticklabels([f"{1.0 / tick:g}" for tick in tick_positions])
    top.set_xlabel(r"Timescale $1/f$ (s)")
    top.tick_params(axis="x", labelsize=10, pad=2)


def main():
    for out_dir in OUT_DIRS:
        out_dir.mkdir(parents=True, exist_ok=True)

    print("Reading files...")
    (_, _), (f_og_dm, a_og_dm) = load_spectra(OG_FILE)
    (_, _), (f_ff_dm, a_ff_dm) = load_spectra(FF_FILE)
    fund = 1.0 / PERIOD
    harmonic_freqs = fund * np.arange(1, N_HARMONICS + 1, dtype=np.float64)
    og_contrasts = harmonic_sideband_contrasts(f_og_dm[1:], a_og_dm[1:], harmonic_freqs)
    ff_contrasts = harmonic_sideband_contrasts(f_ff_dm[1:], a_ff_dm[1:], harmonic_freqs)

    print("Plotting...")
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(7, 6.8),
        gridspec_kw={"height_ratios": [1.15, 1.0]},
    )

    axes[0].plot(f_og_dm[1:], a_og_dm[1:], label="Original", color="tab:gray", alpha=0.8, lw=0.5)
    axes[0].plot(f_ff_dm[1:], a_ff_dm[1:], label="Flatfielded", color="tab:blue", alpha=0.8, lw=0.5)
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlim(*FULL_X_RANGE)
    axes[0].set_ylim(*FULL_Y_RANGE)
    axes[0].set_ylabel("Power")
    axes[0].legend(frameon=False, loc="upper right")
    axes[0].grid(True, which="both", ls=":", alpha=0.4)
    add_panel_label(axes[0], rf"DM = {DM:.3f} pc cm$^{{-3}}$")
    add_timescale_axis(axes[0])
    axes[0].set_xlabel("Frequency (Hz)")
    axes[0].tick_params(axis="x", which="both", labelbottom=True)

    x = np.arange(N_HARMONICS, dtype=np.float64)
    width = 0.38
    axes[1].bar(x - width / 2.0, og_contrasts, width=width, color="0.65", label="Original")
    axes[1].bar(x + width / 2.0, ff_contrasts, width=width, color="tab:blue", label="Flatfielded")
    axes[1].axhline(1.0, color="black", ls=":", lw=0.8, alpha=0.4)
    axes[1].set_xlim(-0.6, N_HARMONICS - 0.4)
    axes[1].set_ylim(1.0, max(float(np.nanmax(og_contrasts)), float(np.nanmax(ff_contrasts))) + 0.45)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"{iharm}/P" for iharm in range(1, N_HARMONICS + 1)])
    axes[1].set_xlabel("Expected harmonic")
    axes[1].set_ylabel(r"Harmonic peak / local background")
    axes[1].grid(True, axis="y", ls=":", alpha=0.35)
    axes[1].legend(frameon=False, loc="upper left")

    fig.tight_layout()
    for out_dir in OUT_DIRS:
        outfile = out_dir / "rednoise_comparison.png"
        fig.savefig(outfile, dpi=300)
        print(f"Saved {outfile}")
    plt.close(fig)


if __name__ == "__main__":
    main()
