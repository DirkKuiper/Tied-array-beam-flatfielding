#!/usr/bin/env python3
"""
map_regimes.py

Maps the parameter regimes (Number of Beams vs. Smoothing Factor) where
Null Beam Flatfielding outperforms Incoherent Beam Flatfielding.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import astropy.units as u
from astropy.time import Time
from astropy.coordinates import SkyCoord, EarthLocation
from scipy.fftpack import fftshift, fftfreq

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../common')))
from weights import compute_weights
from paths import get_data_path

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

def get_snr(timeseries, on_slice, off_slice):
    on_vals = timeseries[on_slice]
    off_vals = timeseries[off_slice]
    
    peak_val = np.max(on_vals)
    # Robust noise estimation
    off_median = np.median(off_vals)
    mad = np.median(np.abs(off_vals - off_median))
    sigma = 1.4826 * mad + 1e-9
    
    return (peak_val - off_median) / sigma

def main():
    # Output path
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.dirname(script_dir)  # Go up one level from Section4_Optimization
    outfile = os.path.join(output_dir, "flatfield_regime_map.png")

    # A&A Style Settings
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif", "serif"],
        "font.size": 14,
        "axes.labelsize": 14,
        "axes.titlesize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
    })

    # Load data using consistent path
    px_file = get_data_path("px.npy")
    py_file = get_data_path("py.npy")
    
    if not os.path.exists(px_file):
        raise FileNotFoundError(f"{px_file} not found")
        
    print(f"Loading data from {px_file}...")
    px = np.load(px_file)
    py = np.load(py_file)
    freqs = build_freqs()
    weights = compute_weights(PCEN, PTAB, LOC, T_CENTER, freqs, STATIONS)
    px_dd = dedisperse(px, freqs)
    py_dd = dedisperse(py, freqs)

    center_idx = np.argmin(RX**2)
    resp_row = beam_response_row(weights, center_idx)
    
    # Use the same narrow frequency range for peak finding and S/N as flatfield_nulls.py
    freq_slice = slice(max(0, freqs.size - 32), freqs.size)
    
    # Get up to 50 neighbors
    neighbors = np.argsort(resp_row)[1:51]
    
    # Peak finding to define ON/OFF regions (match freq_slice to avoid offset windows)
    bf = np.tensordot(px_dd[:, :, freq_slice], np.conj(weights[:, freq_slice, center_idx]), axes=([0, 2], [0, 1]))
    power = np.abs(bf)**2
    edge_margin = 200
    if power.size > 2 * edge_margin:
        power[:edge_margin] = 0
        power[-edge_margin:] = 0
    on_idx = int(np.argmax(power))
    # Set off-pulse region to be between pulse and RFI (roughly 7-17 ms region)
    # Pulse ~5ms, RFI ~18ms. Start 2ms after pulse peak.
    off_idx = on_idx + 60  
    
    # Define slices for S/N calculation
    # Narrow ON slice for peak finding
    on_slice = slice_indices(on_idx, 10, px_dd.shape[1]) 
    off_slice = slice_indices(off_idx, 300, px_dd.shape[1])

    print("Calculating beams...")
    # Target Beam
    dyn_target = beam_dynamic(px_dd, py_dd, weights, center_idx, freq_slice)
    
    # Incoherent Beam
    dyn_incoh = incoherent_dynamic(px_dd, py_dd, freq_slice)
    
    # Null Beams (Pre-calculate all 50)
    null_beams_dyn = []
    for i, nb in enumerate(neighbors):
        null_beams_dyn.append(beam_dynamic(px_dd, py_dd, weights, nb, freq_slice))
        if (i+1) % 10 == 0: print(f"Computed {i+1} null beams")
    
    # --- Grid Search Parameters ---
    n_beams_list = [1, 4, 8, 12, 16, 24, 32, 48]
    time_factors = [1, 2, 4, 8, 16, 32, 64, 128]
    freq_factor = 1 # Fixed optimal frequency smoothing
    
    results_grid = np.zeros((len(n_beams_list), len(time_factors)))
    
    print("Starting Grid Search...")
    for i, n_beams in enumerate(n_beams_list):
        # Average first n_beams
        dyn_null_avg_raw = np.mean(null_beams_dyn[:n_beams], axis=0)
        
        if n_beams == 1:
            print(f"Using null beam index: {neighbors[0]}")
        
        if n_beams == 12:
            print(f"\nN=12 Debug: Using beams {neighbors[:12]}")
        
        for j, tf in enumerate(time_factors):
            # 1. Smooth References
            dyn_null_ref = smooth_by_downsampling(dyn_null_avg_raw, time_factor=tf, freq_factor=freq_factor)
            dyn_incoh_ref = smooth_by_downsampling(dyn_incoh, time_factor=tf, freq_factor=freq_factor)
            
            # 2. Smooth Target (same factor for fairness/consistency)
            # Actually, usually we want to keep target resolution high, but for S/N comparison
            # we should treat the target consistently. Let's smooth target lightly or not at all?
            # The user's script smoothed target by (16, 2) or (4, 1).
            # Let's keep target smoothing fixed and light to measure the impact of REFERENCE noise.
            # Fixed Target Smoothing:
            TARGET_TF = 4
            TARGET_FF = 1
            dyn_target_smooth = smooth_by_downsampling(dyn_target, time_factor=TARGET_TF, freq_factor=TARGET_FF)
            
            # 3. Null Flatfield (Division)
            divisor = dyn_null_ref.copy()
            divisor[divisor < 1e-9] = 1e-9
            flat_null = dyn_target_smooth / divisor  # DIVISION!
            # NOTE: Not normalizing baseline - testing without it
            ts_null = np.mean(flat_null, axis=1)
            snr_null = get_snr(ts_null, on_slice, off_slice)
            
            # 4. Incoherent Flatfield (Subtraction)
            # Scale factor
            scale = np.mean(dyn_target_smooth[off_slice]) / (np.mean(dyn_incoh_ref[off_slice]) + 1e-9)
            flat_incoh = dyn_target_smooth - dyn_incoh_ref * scale
            ts_incoh = np.mean(flat_incoh, axis=1)
            snr_incoh = get_snr(ts_incoh, on_slice, off_slice)
            
            # 5. Ratio
            ratio = snr_null / (snr_incoh + 1e-9)
            results_grid[i, j] = ratio
            
            print(f"N={n_beams}, T={tf}: SNR_null={snr_null:.2f}, SNR_incoh={snr_incoh:.2f}, Ratio={ratio:.2f}")

    # --- Plotting ---
    plt.figure(figsize=(7.5, 5.5))
    
    # Create heatmap
    # Flip Y axis so small N is at bottom? No, usually origin='lower' puts index 0 at bottom.
    # We want N=1 at bottom, N=48 at top.
    
    plt.imshow(results_grid, origin='lower', cmap='RdBu_r', vmin=0.6, vmax=1.2, aspect='auto')
    cbar = plt.colorbar()
    cbar.set_label("S/N Ratio (Null / Incoherent)", fontsize=12)
    
    # Axis labels
    plt.xticks(np.arange(len(time_factors)), time_factors)
    plt.yticks(np.arange(len(n_beams_list)), n_beams_list)
    
    plt.xlabel("Time Smoothing Factor")
    plt.ylabel("Number of Averaged Beams")
    
    # Annotate values
    for i in range(len(n_beams_list)):
        for j in range(len(time_factors)):
            val = results_grid[i, j]
            color = 'white' if abs(val - 1.0) > 0.2 else 'black'
            plt.text(j, i, f"{val:.1f}", ha='center', va='center', color=color, fontsize=10)
            
    plt.tight_layout()
    plt.savefig(outfile, dpi=300)
    print(f"Saved {outfile}")

if __name__ == "__main__":
    main()
