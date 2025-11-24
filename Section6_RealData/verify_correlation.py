#!/usr/bin/env python3
"""
verify_correlation.py

Verifies the hypothesis that averaging more null beams than the number of antennas
yields diminishing returns due to noise correlation.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import astropy.units as u
from astropy.time import Time
from astropy.coordinates import SkyCoord, EarthLocation
from scipy.fftpack import fftshift, fftfreq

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
    try:
        from weights import compute_weights
        return compute_weights(pcen, ptab, loc, t_center, freqs, stations)
    except ImportError:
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
    # A&A Style Settings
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
    
    # Get up to 50 neighbors
    neighbors = np.argsort(resp_row)[1:401]
    print(f"Selected {len(neighbors)} null neighbors.")
    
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
    # Pre-calculate all neighbor beams (only OFF region needed for noise stats)
    beam_data = []
    for i, nb in enumerate(neighbors):
        dyn = beam_dynamic(px_dd, weights, nb, freq_slice)
        # Extract OFF region and flatten
        off_data = dyn[off_slice, :].flatten()
        # Normalize by mean to remove gain differences
        off_data /= np.mean(off_data)
        beam_data.append(off_data)
        print(f"Computed beam {i+1}/{len(neighbors)}")
        
    beam_data = np.array(beam_data) # Shape: (N_beams, N_samples)
    
    # --- Experiment 1: Noise Reduction vs N_beams ---
    print("Running Noise Reduction Experiment...")
    stds = []
    ks = np.arange(1, len(neighbors) + 1)
    
    for k in ks:
        # Average first k beams
        avg_beam = np.mean(beam_data[:k, :], axis=0)
        stds.append(np.std(avg_beam))
        
    stds = np.array(stds)
    
    # Theoretical 1/sqrt(k) curve
    theory = stds[0] / np.sqrt(ks)
    
    # Calculate Incoherent Beam for comparison
    print("Calculating Incoherent beam...")
    dyn_incoh = incoherent_dynamic(px_dd, freq_slice)
    off_data_incoh = dyn_incoh[off_slice, :].flatten()
    off_data_incoh /= np.mean(off_data_incoh)
    std_incoh = np.std(off_data_incoh)
    
    plt.figure(figsize=(8, 6))
    plt.plot(ks, stds, 'o-', label='Measured Noise ($\sigma_k$)', color='tab:blue', lw=2)
    plt.plot(ks, theory, '--', label='Theoretical Uncorrelated ($1/\sqrt{k}$)', color='gray')
    
    # Plot Incoherent Baseline
    plt.axhline(std_incoh, color='tab:green', ls='-.', lw=2, label=f'Incoherent Beam ($\sigma={std_incoh:.3f}$)')
    
    # Mark N_ant
    plt.axvline(12, color='r', ls=':', label='$N_{ant} \\approx 12$')
    
    plt.xlabel("Number of Averaged Beams ($k$)")
    plt.ylabel("Standard Deviation (Normalized)")
    plt.title("Noise Reduction vs. Number of Beams")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("beam_noise_reduction.png", dpi=300)
    print("Saved beam_noise_reduction.png")
    
    # --- Experiment 2: Correlation Matrix ---
    print("Computing Correlation Matrix...")
    # Pearson correlation coefficient matrix
    corr_matrix = np.corrcoef(beam_data)
    
    plt.figure(figsize=(8, 7))
    plt.imshow(corr_matrix, origin='upper', cmap='coolwarm', vmin=0, vmax=1)
    plt.colorbar(label="Pearson Correlation Coefficient")
    plt.title("Null Beam Correlation Matrix")
    plt.xlabel("Beam Index")
    plt.ylabel("Beam Index")
    
    # Add N_ant lines
    plt.axvline(11.5, color='k', ls='--', alpha=0.5)
    plt.axhline(11.5, color='k', ls='--', alpha=0.5)
    plt.text(0.5, 11, "$N_{ant}$ limit", color='k', fontsize=10)
    
    plt.tight_layout()
    plt.savefig("beam_correlation_matrix.png", dpi=300)
    print("Saved beam_correlation_matrix.png")

    # --- Experiment 3: Noise vs Smoothing Factor ---
    print("Running Smoothing Comparison Experiment...")
    # Use the 12-beam average as the "Standard Null Beam"
    # We need the full dynamic spectrum for smoothing, not just the OFF slice
    # So we need to reconstruct the 12-beam average dynamic spectrum
    print("Reconstructing 12-beam average...")
    null_beams_dyn = []
    for i in range(12):
        null_beams_dyn.append(beam_dynamic(px_dd, weights, neighbors[i], freq_slice))
    dyn_null_avg_12 = np.mean(null_beams_dyn, axis=0)
    
    time_factors = [1, 2, 4, 8, 16, 32, 64, 128]
    stds_null_smooth = []
    stds_incoh_smooth = []
    
    for tf in time_factors:
        # Smooth Null
        s_null = smooth_by_downsampling(dyn_null_avg_12, time_factor=tf, freq_factor=1)
        d_null = s_null[off_slice, :].flatten()
        d_null /= np.mean(d_null)
        stds_null_smooth.append(np.std(d_null))
        
        # Smooth Incoherent
        s_incoh = smooth_by_downsampling(dyn_incoh, time_factor=tf, freq_factor=1)
        d_incoh = s_incoh[off_slice, :].flatten()
        d_incoh /= np.mean(d_incoh)
        stds_incoh_smooth.append(np.std(d_incoh))
        
    plt.figure(figsize=(8, 6))
    plt.plot(time_factors, stds_null_smooth, 'o-', label='Smoothed Null (Avg 12)', color='tab:blue')
    plt.plot(time_factors, stds_incoh_smooth, 's-', label='Smoothed Incoherent', color='tab:green')
    
    plt.xscale('log', base=2)
    plt.yscale('log')
    plt.xlabel("Time Smoothing Factor")
    plt.ylabel("Standard Deviation (Normalized)")
    plt.title("Noise Reduction vs. Smoothing Factor")
    plt.legend()
    plt.grid(True, alpha=0.3, which="both")
    plt.tight_layout()
    plt.savefig("smoothing_comparison.png", dpi=300)
    print("Saved smoothing_comparison.png")

if __name__ == "__main__":
    main()
