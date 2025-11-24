#!/usr/bin/env python3
"""
visualize_signal_contamination.py

Demonstrates the "Signal Contamination" in the Incoherent Beam compared to the Null Beam.
This explains why Null Flatfielding is preferred even if the baseline noise is slightly higher.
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

def incoherent_dynamic(px, freq_slice):
    if isinstance(freq_slice, int):
        freq_slice = slice(freq_slice, freq_slice+1)
    data = px[:, :, freq_slice]
    return np.sum(np.abs(data)**2, axis=0)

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
    window_size = 300
    start = max(0, on_idx - window_size)
    end = min(px_dd.shape[1], on_idx + window_size)
    time_slice = slice(start, end)
    freq_slice = slice(max(0, freqs.size - 32), freqs.size)
    
    print("Calculating beams...")
    # Target Beam
    dyn_target = beam_dynamic(px_dd, weights, center_idx, freq_slice)
    ts_target = np.mean(dyn_target[time_slice, :], axis=1)
    
    # Incoherent Beam
    dyn_incoh = incoherent_dynamic(px_dd, freq_slice)
    ts_incoh = np.mean(dyn_incoh[time_slice, :], axis=1)
    
    # Null Beam (12-beam avg, smoothed)
    null_beams = [beam_dynamic(px_dd, weights, nb, freq_slice) for nb in neighbors]
    dyn_null = np.mean(null_beams, axis=0)
    # Smooth heavily to show the "ideal" reference
    dyn_null_smooth = smooth_by_downsampling(dyn_null, time_factor=64, freq_factor=4)
    ts_null = np.mean(dyn_null_smooth[time_slice, :], axis=1)
    
    # Normalize for comparison
    # Normalize by the baseline (median)
    ts_target_norm = ts_target / np.median(ts_target)
    ts_incoh_norm = ts_incoh / np.median(ts_incoh)
    ts_null_norm = ts_null / np.median(ts_null)
    
    # Plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8), sharex=True)
    
    # Top Panel: Target vs Incoherent
    ax1.plot(ts_target_norm, label='Target Beam', color='black', alpha=0.8)
    ax1.plot(ts_incoh_norm, label='Incoherent Beam', color='tab:green', lw=2)
    ax1.set_ylabel("Normalized Intensity")
    ax1.set_title("Signal Contamination in Incoherent Beam")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Add annotation pointing to the bump in Incoherent
    peak_loc = np.argmax(ts_incoh_norm)
    ax1.annotate('Signal Contamination!', xy=(peak_loc, ts_incoh_norm[peak_loc]), 
                 xytext=(peak_loc+50, ts_incoh_norm[peak_loc]+0.05),
                 arrowprops=dict(facecolor='red', shrink=0.05))
    
    # Bottom Panel: Target vs Null
    ax2.plot(ts_target_norm, label='Target Beam', color='black', alpha=0.8)
    ax2.plot(ts_null_norm, label='Smoothed Null Beam', color='tab:blue', lw=2)
    ax2.set_ylabel("Normalized Intensity")
    ax2.set_title("Signal Purity in Null Beam")
    ax2.set_xlabel("Time Samples")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("signal_contamination.png", dpi=300)
    print("Saved signal_contamination.png")

if __name__ == "__main__":
    main()
