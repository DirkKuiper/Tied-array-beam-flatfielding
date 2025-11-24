#!/usr/bin/env python3
"""
visualize_statistics.py

Visualizes the statistical distributions of Coherent (Null) vs Incoherent beams
to demonstrate the Central Limit Theorem effect.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import astropy.units as u
from astropy.time import Time
from astropy.coordinates import SkyCoord, EarthLocation
from scipy.fftpack import fftshift, fftfreq
from scipy.stats import norm, chi2

# --- Constants from flatfield_nulls.py ---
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

# 1D cut parameters
NX, NY = 501, 1
WIDTH = 20.0
RXG, RYG = np.meshgrid(np.linspace(-WIDTH, WIDTH, NX, endpoint=True),
                       np.linspace(0.0, 0.0, NY, endpoint=True))
RX = RXG.ravel()
PTAB = PCEN.spherical_offsets_by(RX * u.deg, RYG.ravel() * u.deg)


# --- Helper Functions ---

def build_freqs():
    freqsub = fftshift(fftfreq(NCHAN, d=TSAMP))
    freq_coarse = 100e6 + 195312.5 * ISUB
    return np.ravel(freq_coarse[:, None] + freqsub[None, :])

def compute_weights_local(pcen, ptab, loc, t_center, freqs, stations):
    # Minimal implementation or import if possible. 
    # Assuming weights.py is available or we can import from it.
    try:
        from weights import compute_weights
        return compute_weights(pcen, ptab, loc, t_center, freqs, stations)
    except ImportError:
        # Fallback: try adding current dir to path
        import sys
        import sys
        import os
        sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../common')))
        from weights import compute_weights
        return compute_weights(pcen, ptab, loc, t_center, freqs, stations)

def dedisperse(px, freqs_hz):
    freqs_mhz = freqs_hz * 1e-6
    ref = freqs_mhz.max()
    delays_sec = DM * (freqs_mhz**(-2) - ref**(-2)) / 2.41e-4
    sample_dt = TSAMP * NCHAN
    shifts = np.rint(delays_sec / sample_dt).astype(int)
    px_dd = np.zeros_like(px)
    for ifreq, shift in enumerate(shifts):
        if shift > 0:
            px_dd[:, :-shift, ifreq] = px[:, shift:, ifreq]
        else:
            px_dd[:, :, ifreq] = px[:, :, ifreq]
    return px_dd

def beam_response_row(weights, idx):
    wi = weights[:, :, idx]
    dot = np.tensordot(wi.conj(), weights, axes=([0,1],[0,1]))
    row = np.abs(dot)**2
    return row / (row.max() + 1e-9)

def beam_dynamic(px, weights, beam_idx, freq_slice):
    if isinstance(freq_slice, int):
        freq_slice = slice(freq_slice, freq_slice+1)
    data = px[:, :, freq_slice]
    w = np.conj(weights[:, freq_slice, beam_idx])
    beam = np.sum(data * w[:, None, :], axis=0)
    return np.abs(beam)**2

def incoherent_dynamic(px, freq_slice):
    if isinstance(freq_slice, int):
        freq_slice = slice(freq_slice, freq_slice+1)
    data = px[:, :, freq_slice]
    return np.sum(np.abs(data)**2, axis=0)

def slice_indices(center, half_width, nspec):
    start = max(0, center - half_width)
    end = min(nspec, center + half_width)
    return np.arange(start, end)

def smooth_by_downsampling(data, time_factor, freq_factor):
    nt, nf = data.shape
    nt_new = (nt // time_factor) * time_factor
    nf_new = (nf // freq_factor) * freq_factor
    data_trimmed = data[:nt_new, :nf_new]
    downsampled = data_trimmed.reshape(nt_new // time_factor, time_factor, 
                                       nf_new // freq_factor, freq_factor).mean(axis=(1, 3))
    upsampled = np.repeat(np.repeat(downsampled, time_factor, axis=0), freq_factor, axis=1)
    if upsampled.shape != data.shape:
        result = np.zeros_like(data)
        result[:nt_new, :nf_new] = upsampled
        if nt_new < nt: result[nt_new:, :nf_new] = upsampled[-1:, :]
        if nf_new < nf: result[:, nf_new:] = result[:, nf_new-1:nf_new]
        return result
    return upsampled


def main():
    if not os.path.exists("px.npy"):
        if os.path.exists("../px.npy"): os.chdir("..")
        elif not os.path.exists("px.npy"): raise FileNotFoundError("px.npy not found")
             
    print("Loading data...")
    px = np.load("px.npy")
    freqs = build_freqs()
    weights = compute_weights_local(PCEN, PTAB, LOC, T_CENTER, freqs, STATIONS)
    px_dd = dedisperse(px, freqs)

    center_idx = np.argmin(RX**2)
    resp_row = beam_response_row(weights, center_idx)
    neighbors = np.argsort(resp_row)[1:11]
    
    # Peak finding to define OFF region
    bf = np.tensordot(px_dd, np.conj(weights[:, :, center_idx]), axes=([0, 2], [0, 1]))
    power = np.abs(bf)**2
    edge_margin = 200
    if power.size > 2 * edge_margin:
        power[:edge_margin] = 0
        power[-edge_margin:] = 0
    on_idx = int(np.argmax(power))
    off_idx = max(0, on_idx - 1500)
    # Use a large OFF slice for good statistics
    off_slice = slice_indices(off_idx, 500, px_dd.shape[1])
    freq_slice = slice(max(0, freqs.size - 32), freqs.size)

    print("Calculating beams...")
    # 1. Single Null Beam (Coherent, Raw)
    dyn_null_raw = beam_dynamic(px_dd, weights, neighbors[0], freq_slice)
    
    # 2. Incoherent Beam (Raw)
    dyn_incoh = incoherent_dynamic(px_dd, freq_slice)
    
    # 3. Smoothed Null Beam (N=4)
    dyn_null_smooth4 = smooth_by_downsampling(dyn_null_raw, time_factor=4, freq_factor=1)
    
    # 4. Smoothed Null Beam (N=12) - Should match Incoherent (N=12)
    dyn_null_smooth12 = smooth_by_downsampling(dyn_null_raw, time_factor=12, freq_factor=1)
    
    # Extract OFF data
    data_null_raw = dyn_null_raw[off_slice, :].flatten()
    data_incoh = dyn_incoh[off_slice, :].flatten()
    data_null_smooth4 = dyn_null_smooth4[off_slice, :].flatten()
    data_null_smooth12 = dyn_null_smooth12[off_slice, :].flatten()
    
    # Normalize by mean
    norm_null_raw = data_null_raw / np.mean(data_null_raw)
    norm_incoh = data_incoh / np.mean(data_incoh)
    norm_null_smooth4 = data_null_smooth4 / np.mean(data_null_smooth4)
    norm_null_smooth12 = data_null_smooth12 / np.mean(data_null_smooth12)
    
    # Statistics
    print(f"Null Raw: Mean={np.mean(norm_null_raw):.2f}, Std={np.std(norm_null_raw):.2f}")
    print(f"Incoh:    Mean={np.mean(norm_incoh):.2f}, Std={np.std(norm_incoh):.2f}")
    print(f"Null S4:  Mean={np.mean(norm_null_smooth4):.2f}, Std={np.std(norm_null_smooth4):.2f}")
    print(f"Null S12: Mean={np.mean(norm_null_smooth12):.2f}, Std={np.std(norm_null_smooth12):.2f}")

    # Plotting
    print("Plotting histograms...")
    # A&A Style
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
    
    plt.figure(figsize=(8, 6))
    bins = np.linspace(0, 3, 100)
    
    plt.hist(norm_null_raw, bins=bins, density=True, histtype='step', lw=2, 
             label=f'Coherent Raw (N=1)\n$\sigma$={np.std(norm_null_raw):.2f}', color='tab:blue')
             
    plt.hist(norm_null_smooth4, bins=bins, density=True, histtype='step', lw=2, ls='--',
             label=f'Coherent Smoothed (N=4)\n$\sigma$={np.std(norm_null_smooth4):.2f}', color='tab:orange')
             
    plt.hist(norm_null_smooth12, bins=bins, density=True, histtype='step', lw=2, ls='-.',
             label=f'Coherent Smoothed (N=12)\n$\sigma$={np.std(norm_null_smooth12):.2f}', color='tab:green')
             
    plt.hist(norm_incoh, bins=bins, density=True, histtype='stepfilled', alpha=0.3, color='gray',
             label=f'Incoherent (N=12)\n$\sigma$={np.std(norm_incoh):.2f}')
    plt.hist(norm_incoh, bins=bins, density=True, histtype='step', lw=2, color='k')

    plt.xlabel("Normalized Intensity ($I / \langle I \\rangle$)")
    plt.ylabel("Probability Density")
    plt.title("Statistical Distributions: Coherent vs Incoherent")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plt.savefig("statistics_histogram.png", dpi=300)
    print("Saved statistics_histogram.png")

if __name__ == "__main__":
    main()
