#!/usr/bin/env python3
"""
demonstrate_gain_correction.py

Demonstrates why Division Flatfielding is superior to Subtraction Flatfielding
for correcting system gain fluctuations.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import astropy.units as u
from astropy.time import Time
from astropy.coordinates import SkyCoord, EarthLocation
from scipy.fftpack import fftshift, fftfreq

# --- Constants ---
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
    neighbors = np.argsort(resp_row)[1:13] # 12 neighbors
    
    # Peak finding
    bf = np.tensordot(px_dd, np.conj(weights[:, :, center_idx]), axes=([0, 2], [0, 1]))
    power = np.abs(bf)**2
    edge_margin = 200
    if power.size > 2 * edge_margin:
        power[:edge_margin] = 0
        power[-edge_margin:] = 0
    on_idx = int(np.argmax(power))
    
    # Define a window around the pulse
    window_size = 1000 # Large window to see gain drift
    start = max(0, on_idx - window_size)
    end = min(px_dd.shape[1], on_idx + window_size)
    time_slice = slice(start, end)
    freq_slice = slice(max(0, freqs.size - 32), freqs.size)
    
    print("Calculating beams...")
    # Target Beam
    dyn_target = beam_dynamic(px_dd, weights, center_idx, freq_slice)
    ts_target_raw = np.mean(dyn_target[time_slice, :], axis=1)
    
    # Null Beam (12-beam avg, smoothed)
    null_beams = [beam_dynamic(px_dd, weights, nb, freq_slice) for nb in neighbors]
    dyn_null = np.mean(null_beams, axis=0)
    dyn_null_smooth = smooth_by_downsampling(dyn_null, time_factor=64, freq_factor=4)
    ts_null_raw = np.mean(dyn_null_smooth[time_slice, :], axis=1)
    
    # --- Simulate Gain Drift ---
    # Create a sinusoidal gain drift
    t = np.linspace(0, 4*np.pi, len(ts_target_raw))
    gain_curve = 1.0 + 0.5 * np.sin(t) # Oscillates between 0.5 and 1.5
    
    # Apply gain to both Target and Null (simulating system gain change)
    ts_target_drift = ts_target_raw * gain_curve
    ts_null_drift = ts_null_raw * gain_curve
    
    # --- Apply Flatfielding ---
    
    # 1. Subtraction
    # Scale null to match target baseline
    scale_sub = np.median(ts_target_drift) / np.median(ts_null_drift)
    ts_subtracted = ts_target_drift - ts_null_drift * scale_sub
    # Normalize for plotting
    ts_subtracted /= np.median(ts_target_raw) # Normalize by original scale
    
    # 2. Division
    ts_divided = ts_target_drift / (ts_null_drift + 1e-9)
    # Normalize
    ts_divided /= np.median(ts_divided)
    
    # --- Plotting ---
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(8, 10), sharex=True)
    
    # Panel 1: Gain Curve
    ax1.plot(gain_curve, color='red', lw=2, label='Simulated System Gain')
    ax1.set_ylabel("Gain Factor")
    ax1.set_title("Simulated System Gain Drift")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Panel 2: Subtraction Result
    ax2.plot(ts_subtracted, color='tab:blue', label='Subtraction Flatfield')
    ax2.set_ylabel("Intensity (Normalized)")
    ax2.set_title("Subtraction Result (Gain NOT Corrected)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    # Annotate the wobble
    ax2.text(0.05, 0.9, "Pulse amplitude wobbles with Gain!", transform=ax2.transAxes, color='red', fontweight='bold')
    
    # Panel 3: Division Result
    ax3.plot(ts_divided, color='tab:green', label='Division Flatfield')
    ax3.set_ylabel("Intensity (Normalized)")
    ax3.set_title("Division Result (Gain Corrected)")
    ax3.set_xlabel("Time Samples")
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    # Annotate stability
    ax3.text(0.05, 0.9, "Pulse amplitude is stable!", transform=ax3.transAxes, color='green', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig("gain_correction_demo.png", dpi=300)
    print("Saved gain_correction_demo.png")

if __name__ == "__main__":
    main()
