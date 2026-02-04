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

import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../common')))
from weights import compute_weights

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

def dedisperse(px, freqs_hz):
    freqs_mhz = freqs_hz * 1e-6
    ref = freqs_mhz.max()
    delays_sec = DM * (freqs_mhz**(-2) - ref**(-2)) / 2.41e-4
    sample_dt = TSAMP * NCHAN
    shifts = np.rint(delays_sec / sample_dt).astype(int)
    px_dd = np.zeros_like(px)
    for ifreq, shift in enumerate(shifts):
        # Shift along axis 1 (time axis), not axis 0 (station axis)
        px_dd[:, :, ifreq] = np.roll(px[:, :, ifreq], -shift, axis=1)
    return px_dd

def beam_response_row(weights, idx):
    wi = weights[:, :, idx]
    dot = np.tensordot(wi.conj(), weights, axes=([0,1],[0,1]))
    row = np.abs(dot)**2
    return row / (row.max() + 1e-9)

def beam_dynamic(px, py, weights, beam_idx, freq_slice):
    """Compute Stokes I dynamic spectrum for a beam."""
    if isinstance(freq_slice, int):
        freq_slice = slice(freq_slice, freq_slice+1)
    data_x = px[:, :, freq_slice]
    data_y = py[:, :, freq_slice]
    w = np.conj(weights[:, freq_slice, beam_idx])
    beam_x = np.sum(data_x * w[:, None, :], axis=0)
    beam_y = np.sum(data_y * w[:, None, :], axis=0)
    # Stokes I = |B_x|² + |B_y|²
    return np.abs(beam_x)**2 + np.abs(beam_y)**2

def incoherent_dynamic(px, py, freq_slice):
    """Compute Stokes I dynamic spectrum for incoherent sum."""
    if isinstance(freq_slice, int):
        freq_slice = slice(freq_slice, freq_slice+1)
    data_x = px[:, :, freq_slice]
    data_y = py[:, :, freq_slice]
    # Stokes I = Σ(|V_x|² + |V_y|²)
    return np.sum(np.abs(data_x)**2 + np.abs(data_y)**2, axis=0)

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
    # Determine output path BEFORE any chdir
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.dirname(script_dir)  # Go up one level from Section4_Optimization
    outfile = os.path.join(output_dir, "statistics_histogram.png")
    
    if not os.path.exists("px.npy"):
        if os.path.exists("../px.npy"): os.chdir("..")
        elif not os.path.exists("px.npy"): raise FileNotFoundError("px.npy not found")
             
    print("Loading data...")
    px = np.load("px.npy")
    py = np.load("py.npy")
    freqs = build_freqs()
    weights = compute_weights(PCEN, PTAB, LOC, T_CENTER, freqs, STATIONS)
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
    # Set off-pulse region to be between pulse and RFI (roughly 7-17 ms region)
    # Pulse ~5ms, RFI ~18ms. Start 2ms after pulse peak.
    off_idx = on_idx + 60  
    # Use a large OFF slice for good statistics (300 samples = 10ms)
    off_slice = slice_indices(off_idx, 300, px_dd.shape[1])
    freq_slice = slice(max(0, freqs.size - 32), freqs.size)

    # Dedisperse both polarizations
    py_dd = dedisperse(py, freqs)
    
    print("Calculating beams...")
    # 1. Single Null Beam (Coherent, Raw) - Stokes I
    dyn_null_raw = beam_dynamic(px_dd, py_dd, weights, neighbors[0], freq_slice)
    
    # 2. Incoherent Beam (Raw) - Stokes I
    dyn_incoh = incoherent_dynamic(px_dd, py_dd, freq_slice)
    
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
        "axes.labelsize": 13,
        "axes.titlesize": 14,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 10,
    })
    
    fig, ax = plt.figure(figsize=(10, 6)), plt.gca()
    bins = np.linspace(0, 3, 80)
    x_theory = np.linspace(0, 3, 200)
    
   # 1. Raw Coherent (Blue, solid) - Wide exponential-like distribution
    ax.hist(norm_null_raw, bins=bins, density=True, histtype='step', lw=2.5, 
             label=f'Null beam (raw, $N=1$)', color='#1f77b4', zorder=3)
    
    # 2. Smoothed Coherent N=4 (Orange, dashed)
    ax.hist(norm_null_smooth4, bins=bins, density=True, histtype='step', lw=2, ls='--',
             label=f'Null beam (smoothed, $N=4$)', color='#ff7f0e', zorder=4)
    
    # 3. Smoothed Coherent N=12 (Green, dash-dot) - Should match incoherent width
    ax.hist(norm_null_smooth12, bins=bins, density=True, histtype='step', lw=2, ls='-.',
             label=f'Null beam (smoothed, $N=12$)', color='#2ca02c', zorder=5)
    
    # 4. Incoherent (Gray filled + black outline) - Narrow, stable
    ax.hist(norm_incoh, bins=bins, density=True, histtype='stepfilled', alpha=0.25, 
             color='gray', zorder=1)
    ax.hist(norm_incoh, bins=bins, density=True, histtype='step', lw=2.5, 
             color='black', label=f'Incoherent beam ($N=12$ stations)', zorder=2)
    
    # Add theoretical χ² curve for raw coherent (4 DOF for Stokes I)
    # For normalized χ²: I/<I> ~ χ²(k)/k where k is DOF
    chi2_4dof = chi2.pdf(x_theory * 4, df=4) * 4  # Scaled for normalization
    ax.plot(x_theory, chi2_4dof, 'b:', lw=1.5, alpha=0.7, 
            label='$\\chi^2$ (4 DOF) theory', zorder=6)

    # Add Gaussian fit for incoherent
    mu_incoh, std_incoh = np.mean(norm_incoh), np.std(norm_incoh)
    gaussian = norm.pdf(x_theory, mu_incoh, std_incoh)
    ax.plot(x_theory, gaussian, 'k-.', lw=1.5, alpha=0.7,
            label='Gaussian fit (incoherent)', zorder=6)
    
    ax.set_xlabel("Normalized Intensity ($I / \\langle I \\rangle$)", fontsize=13)
    ax.set_ylabel("Probability Density", fontsize=13)
    ax.legend(loc='upper right', frameon=True, fancybox=False, shadow=False)
    ax.grid(True, alpha=0.2, ls='--')
    ax.set_xlim(0, 3)
    
    # Save using the path computed at the beginning (before chdir)
    plt.savefig(outfile, dpi=300, bbox_inches='tight')
    print(f"Saved {outfile}")
    
    # Print summary statistics
    print("\n=== Summary Statistics ===")
    print(f"Null Raw:      σ/μ = {np.std(norm_null_raw)/np.mean(norm_null_raw):.3f}")
    print(f"Null Smooth 4: σ/μ = {np.std(norm_null_smooth4)/np.mean(norm_null_smooth4):.3f}")
    print(f"Null Smooth 12:σ/μ = {np.std(norm_null_smooth12)/np.mean(norm_null_smooth12):.3f}")
    print(f"Incoherent:    σ/μ = {np.std(norm_incoh)/np.mean(norm_incoh):.3f}")
    print(f"\nKey insight: N=12 smoothing reduces null beam σ/μ by {np.std(norm_null_raw)/np.std(norm_null_smooth12):.1f}×")

if __name__ == "__main__":
    main()
